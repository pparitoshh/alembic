"""Live Slurm backend for the assistant's tools: the schemas of `distillkit.tools` (the ones round 43 was trained on),
implemented with the real commands (squeue, sacct, sbatch, scancel, sinfo, scontrol) instead of the mock fixtures.
Standard library only.

Commands run locally (on a login node) or on a remote login node through `ssh HOST` (from a laptop). Actions that
change the cluster (submit_job without test_only, cancel_job) go through a `confirm(name, args)` callback first; a
refusal is returned to the model as an error. cancel_job only acts on the user's own jobs.

One tool beyond the trained schemas: `job_script` returns a job's batch script (`scontrol write batch_script`, or
`sacct --batch-script` for finished jobs), so the agent can fix and resubmit (retrigger) a job.
"""
import json
import os
import re
import shlex
import subprocess
import time

from .tools import SCHEMAS, ToolError, parse_arguments

JOB_SCRIPT_SCHEMA = {
    "name": "job_script",
    "description": "The batch script a job was submitted with (to fix and resubmit it with submit_job).",
    "parameters": {"type": "object", "properties": {"job_id": {"type": "string", "description": "Slurm job id"}},
                   "required": ["job_id"]},
}
JOB_USAGE_SCHEMA = {
    "name": "job_usage",
    "description": "Live resource usage of a running job: CPU time and memory (current and peak).",
    "parameters": {"type": "object", "properties": {"job_id": {"type": "string", "description": "Slurm job id"}},
                   "required": ["job_id"]},
}
JOB_PRIORITY_SCHEMA = {
    "name": "job_priority",
    "description": "Why a pending job is waiting and when it may start: its priority factors (age, fairshare, size, QOS; like `sprio -j`) and the user's fairshare values (`sshare`). Use it for questions about priority, fairshare or a long wait.",
    "parameters": {"type": "object", "properties": {"job_id": {"type": "string", "description": "Slurm job id"}},
                   "required": ["job_id"]},
}
ACCOUNT_INFO_SCHEMA = {
    "name": "account_info",
    "description": "The user's Slurm accounts and the QOS they may use, with each QOS's limits (max wall time, GPU and CPU limits, GPUs in use now) and the user's fairshare (like `sacctmgr show assoc` and `sshare -U`). Use it for questions about the user's account, QOS, limits or fairshare when no job id is given.",
    "parameters": {"type": "object", "properties": {}, "required": []},
}
UPDATE_JOB_SCHEMA = {
    "name": "update_job",
    "description": "Change one setting of the user's pending job, like `scontrol update JobId=<id> TimeLimit=...`: give it more or less wall time (TimeLimit, e.g. 06:00:00), move it to another partition (Partition), change its node count (NumNodes) or QOS. Use it whenever the user asks to extend, shorten, move or change a job. The user is asked to confirm before anything changes.",
    "parameters": {"type": "object", "properties": {
        "job_id": {"type": "string", "description": "Slurm job id"},
        "field": {"type": "string", "enum": ["TimeLimit", "Partition", "NumNodes", "QOS"], "description": "Field to change"},
        "value": {"type": "string", "description": "New value for the field"}},
        "required": ["job_id", "field", "value"]},
}
HOLD_JOB_SCHEMA = {
    "name": "hold_job",
    "description": "Hold the user's pending job so the scheduler does not start it, like `scontrol hold` (undo with release_job). The user is asked to confirm first.",
    "parameters": {"type": "object", "properties": {"job_id": {"type": "string", "description": "Slurm job id"}},
                   "required": ["job_id"]},
}
RELEASE_JOB_SCHEMA = {
    "name": "release_job",
    "description": "Release the user's held job so the scheduler can start it again, like `scontrol release`. Call it directly when the user asks to release a job; the user is asked to confirm first.",
    "parameters": {"type": "object", "properties": {"job_id": {"type": "string", "description": "Slurm job id"}},
                   "required": ["job_id"]},
}
REQUEUE_JOB_SCHEMA = {
    "name": "requeue_job",
    "description": "Requeue the user's job: put it back in the queue to run again with the same job id, like `scontrol requeue`. Use it when the user asks to requeue, rerun or restart a job (for example after a node failure). The user is asked to confirm first.",
    "parameters": {"type": "object", "properties": {"job_id": {"type": "string", "description": "Slurm job id"}},
                   "required": ["job_id"]},
}
RUN_READONLY_COMMAND_SCHEMA = {
    "name": "run_readonly_command",
    "description": "Run one short read-only Slurm command and return its output, for anything the other tools do not cover. Use it for the user's recent or last jobs when no job id is given: `sacct -X -S now-7days -o jobid,jobname,state,exitcode,elapsed,end`. Other examples: account and QOS limits `sacctmgr -P show assoc user=$USER format=account,qos,grptres,maxwall`; fairshare `sshare -U`; drained or down nodes `sinfo -R`; one node `scontrol show node lrdn0001`; reservations `scontrol show reservation`; the whole queue by priority `squeue --sort=-p`. Allowed: squeue, sinfo, sacct, sstat, sprio, sshare, scontrol show, sacctmgr show. Run it yourself instead of telling the user to run it.",
    "parameters": {"type": "object", "properties": {"command": {"type": "string", "description": "The read-only Slurm command to run"}},
                   "required": ["command"]},
}
RECENT_JOBS_SCHEMA = {
    "name": "recent_jobs",
    "description": "The user's most recent jobs (running, finished or failed), newest first, with state, exit code and "
                   "run time, like `sacct -X -S now-7days`. Use it when the user asks about their last, latest or "
                   "recent job or jobs without giving a job id, then look at the job it finds.",
    "parameters": {"type": "object", "properties": {"days": {"type": "integer", "description": "How many days back (default 7)"}},
                   "required": []},
}
RESERVATION_INFO_SCHEMA = {
    "name": "reservation_info",
    "description": "Show one Slurm reservation (state, start, end, nodes) or all of them, plus the jobs that run in each.",
    "parameters": {
        "type": "object",
        "properties": {"name": {"type": "string", "description": "Reservation name; omit for all reservations"}},
        "required": [],
    },
}
LIVE_SCHEMAS = SCHEMAS + [RECENT_JOBS_SCHEMA, JOB_SCRIPT_SCHEMA, JOB_USAGE_SCHEMA, JOB_PRIORITY_SCHEMA, UPDATE_JOB_SCHEMA,
                          HOLD_JOB_SCHEMA, RELEASE_JOB_SCHEMA, REQUEUE_JOB_SCHEMA, RUN_READONLY_COMMAND_SCHEMA,
                          RESERVATION_INFO_SCHEMA, ACCOUNT_INFO_SCHEMA]
# the live gpu_availability also reports the user's team limits; the trained SCHEMAS stay byte-identical
_GPU_SCHEMA = next(s for s in SCHEMAS if s["name"] == "gpu_availability")
LIVE_SCHEMAS = [_GPU_SCHEMA | {"description": _GPU_SCHEMA["description"] +
                               " It also shows your team's QOS limits."} if s["name"] == "gpu_availability" else s
                for s in LIVE_SCHEMAS]
ACTIONS = ("submit_job", "cancel_job", "update_job", "hold_job", "release_job", "requeue_job")
# change the cluster: confirmed first (submit_job only without test_only)
DOCS_HINT = "; to read documentation (man pages, options), call search_docs instead"
# ssh exits with 255 when it cannot log in; these stderr texts mean the login itself failed (expired certificate,
# no key, a closed one-time-code connection), not the network or the cluster (issue #101)
_AUTH_FAILED = re.compile(r"Permission denied|Too many authentication failures|certificate|expired|"
                          r"Authentication failed|Host key verification failed", re.I)
PERSIST = "8h"  # a shared connection outlives a working session, so one-time-code clusters ask once (issue #102)


# Slurm's answer when the account is not the user's or its budget is used up. Asked to explain it, the model led with
# "verify the account name" while the account was right and the budget was spent (Leonardo, Oct 29)
_BUDGET_ERROR = re.compile(r"invalid account|expired budget|AssocGrpBillingMinutes|AssocGrpCPUMinutesLimit", re.I)
BUDGET_HINT = ("Slurm gives this error when the account is not one of yours or when its budget (allocated hours) is "
               "used up. If the account name is one the user has used before, the budget is the likely cause: say so, "
               "and give the command that shows the remaining budget (on CINECA systems: saldo -b; elsewhere the "
               "site's budget command or sacctmgr show assoc user=$USER). Do not tell the user to change the script.")


def _sbatch_error(msg):
    """sbatch's error, with a hint when it is the account/budget error."""
    return {"error": msg, "hint": BUDGET_HINT} if _BUDGET_ERROR.search(msg) else {"error": msg}


class LoginRequired(Exception):
    """The ssh login to the cluster is not valid: the user has to log in again; the model must not retry."""


class ClientGone(Exception):
    """The browser that asked closed the connection (web page): stop answering."""


MAX_JOBS, MAX_LOG_CHARS = 50, 8000  # tool results that still fit in a 16K-token context
# sinfo's compact node states without usable GPUs: draining (drng), drained, down, reserved, ... and the suffixes
# * not responding, $ maintenance, % powering down, ! power down pending, ^ rebooting
_UNUSABLE_NODE = re.compile(r"drain|drng|down|maint|fail|resv|unk|futr|boot|pow_dn|block|npc|[*$%!^]")

_JOB_ID = re.compile(r"^[0-9]+(?:_[0-9]+)?$")
_TYPES = {"string": str, "integer": int, "boolean": bool}
# cluster default -> sbatch option (submit_job adds the ones the script does not set itself)
_SBATCH_OPTS = {"account": "--account", "partition": "--partition", "qos": "--qos", "reservation": "--reservation",
                "gres": "--gres", "time": "--time"}
_SHORT_OPTS = {"A": "account", "p": "partition", "q": "qos", "t": "time", "G": "gpus"}
# every sbatch way to ask for GPUs: any of them in the script replaces the profile's default --gres
_GPU_REQUESTS = {"gres", "gpus", "gpus-per-node", "gpus-per-task"}


def _script_opts(script):
    """The sbatch options the script sets itself in its #SBATCH lines. Like sbatch, only read lines before the
    first non-comment line. Long (--account=x, --account x) and short (-A x, -Ax) forms map to the same keys.
    All GPU requests (--gres, --gpus, -G, --gpus-per-node, --gpus-per-task) map to the key 'gres': the script's
    own GPU request replaces the profile's default --gres."""
    names = set()
    for line in script.splitlines():
        stripped = line.strip()
        if stripped and not stripped.startswith("#"):
            break
        if not stripped.upper().startswith("#SBATCH"):
            continue
        for token in stripped[7:].split():
            name = None
            if token.startswith("--"):
                name = token[2:].split("=")[0]
                if name not in _SBATCH_OPTS and name not in _GPU_REQUESTS:
                    name = None
            elif token.startswith("-") and len(token) > 1 and token[1] in _SHORT_OPTS:
                name = _SHORT_OPTS[token[1]]
            if name:
                names.add("gres" if name in _GPU_REQUESTS else name)
    return names


def _looks_like_path(script):
    """True for a one-line script that looks like a file path or URL (a common model mistake: sbatch needs the text)."""
    s = script.strip()
    return "\n" not in s and (s.startswith(("/", "~", "./", "http://", "https://"))
                              or s.endswith((".sh", ".py", ".slurm", ".sbatch")))


def openai_tools(include_script=True):
    """The tool list in OpenAI/Ollama format."""
    return [{"type": "function", "function": s} for s in (LIVE_SCHEMAS if include_script else SCHEMAS)]


class SlurmLive:
    def __init__(self, ssh=None, workdir="~/.hpc-agent/jobs", confirm=None, timeout=60, runner=None, remote_setup=None,
                 job_defaults=None):
        self.ssh, self.workdir, self.timeout = ssh, workdir, timeout
        self.remote_setup = remote_setup  # shell snippet (module load ...) to run before each remote command
        self.job_defaults = job_defaults or {}  # sbatch defaults from the cluster profile
        self.confirm = confirm or (lambda name, args: False)
        self._runner = runner  # tests: callable(cmd, stdin) -> (rc, stdout, stderr)
        self._user = None
        self._assoc_cache = None  # the user's sacctmgr associations, fetched once per instance
        self._mux = None
        self._logged_in = False
        self._parts = None

    # --- command execution ---------------------------------------------------------------------
    def run(self, argv, stdin=None):
        cmd = ["ssh", "-o", "BatchMode=yes", *self.mux_options(), self.ssh, shlex.join(argv)] if self.ssh else argv
        if self.ssh and self.remote_setup:  # per-cluster setup, e.g. ". /etc/profile.d/modules.sh && module load slurm"
            cmd[-1] = self.remote_setup + " && " + cmd[-1]
        if self._runner:
            return self._runner(cmd, stdin)
        try:
            # cluster output is UTF-8, whatever the local code page. No stdin means an empty one, never the user's
            # terminal: ssh read the next question from it (`printf 'q1\nq2\n' | clusterpilot --agent --ssh HOST`)
            p = subprocess.run(cmd, input=stdin or "", capture_output=True, text=True, encoding="utf-8",
                               errors="replace", timeout=self.timeout)
        except FileNotFoundError:
            if self.ssh:
                return 127, "", "ssh: command not found (install an OpenSSH client to reach the cluster)"
            return 127, "", f"{argv[0]}: command not found (is this a Slurm login node?)"
        except subprocess.TimeoutExpired:
            if self.ssh and not self._logged_in:  # e.g. a Match exec line that waits for a browser login
                raise LoginRequired(self.login_message(f"no answer within {self.timeout} s"))
            return 124, "", f"{argv[0]}: timed out after {self.timeout}s"
        if self.ssh and p.returncode == 255 and _AUTH_FAILED.search(p.stderr):
            raise LoginRequired(self.login_message(p.stderr.strip().splitlines()[-1].rstrip(".")))
        if self.ssh and p.returncode != 255:
            self._logged_in = True
        return p.returncode, p.stdout, p.stderr

    def login_message(self, reason):
        return (f"The ssh login to {self.ssh} is not valid any more ({reason}). Log in again in a terminal (for "
                f"example `step ssh login` for Leonardo's certificate, or `ssh {self.ssh}` and your one-time code), "
                "then ask again. ClusterPilot never asks for passwords or codes.")

    def check_login(self):
        """One cheap call before the first question: raises LoginRequired when the login is not valid, and
        ConnectionError when the login node cannot be reached at all (a wrong name, no network or VPN)."""
        rc, _, err = self.run(["true"])
        if rc != 0:
            reason = (err.strip().splitlines() or [f"exit code {rc}"])[-1]
            raise ConnectionError(f"cannot run commands on {self.ssh}: {reason}")

    def open_connection(self):
        """Open the shared ssh connection in the user's terminal, so that ssh itself asks for the password or code
        (never the model); the agent's calls then reuse it for PERSIST."""
        if self._mux is None:
            self.mux_options()
        own = ["-o", "ControlMaster=yes", "-o", "ControlPath=~/.ssh/clusterpilot-%C", "-o", f"ControlPersist={PERSIST}"]
        return subprocess.run(["ssh", *(own if self._mux else []), "-fN", self.ssh]).returncode == 0

    def mux_options(self):
        """Reuse one ssh connection for all tool calls (a new connection through a jump host can take 20 s).
        Hosts that already have a ControlPath in the user's ssh config keep their own setting."""
        if self._mux is None and os.name == "nt":  # Windows OpenSSH has no connection sharing (ControlMaster)
            self._mux = []
        if self._mux is None:
            try:
                conf = subprocess.run(["ssh", "-G", self.ssh], capture_output=True, text=True, timeout=10).stdout
            except (OSError, subprocess.TimeoutExpired):
                conf = ""
            own = re.search(r"^controlpath (?!none$)", conf, re.M | re.I)
            self._mux = [] if own or not conf else [
                "-o", "ControlMaster=auto", "-o", "ControlPath=~/.ssh/clusterpilot-%C", "-o", f"ControlPersist={PERSIST}"]
        return self._mux

    def user(self):
        if self._user is None:
            rc, out, _ = self.run(["id", "-un"])
            self._user = out.strip() if rc == 0 else ""
        return self._user

    # --- dispatch --------------------------------------------------------------------------------
    def execute(self, name, arguments):
        """Validate and run one call. Raises ToolError for invalid calls; cluster errors come back as {"error": ...}."""
        args = parse_arguments(arguments)
        schema = next((s for s in LIVE_SCHEMAS if s["name"] == name), None)
        if schema is None:
            raise ToolError(f"unknown tool {name!r}")
        props, required = schema["parameters"]["properties"], schema["parameters"]["required"]
        if missing := [p for p in required if p not in args]:
            raise ToolError(f"{name}: missing required argument(s) {missing}")
        if extra := [a for a in args if a not in props]:
            raise ToolError(f"{name}: unknown argument(s) {extra}")
        for a, v in args.items():
            t = _TYPES.get(props[a]["type"])
            if t and (not isinstance(v, t) or (t is int and isinstance(v, bool))):
                raise ToolError(f"{name}: argument {a!r} should be {props[a]['type']}")
            if "enum" in props[a] and v not in props[a]["enum"]:
                raise ToolError(f"{name}: argument {a!r} must be one of {props[a]['enum']}")
        pending = re.match(r"^([0-9]+)_\[[^\]]*\]$", args.get("job_id", ""))  # squeue shows pending array tasks so
        if pending and name in ACTIONS:
            return {"error": f"{args['job_id']} is a range of pending array tasks: use {pending.group(1)} for the "
                             f"whole array or {pending.group(1)}_<index> for one task", "action": name}
        if pending:  # read-only: report on the array
            args["job_id"] = pending.group(1)
        if "job_id" in args and not _JOB_ID.match(args["job_id"]):
            return {"error": f"invalid job id {args['job_id']!r}"}
        if name == "update_job" and (error := _bad_value(args["value"])):
            return {"error": error, "action": name}
        if name == "requeue_job" and not self._own_job(args["job_id"], finished=True):
            return {"error": f"job {args['job_id']} is not one of your jobs, or it finished too long ago for Slurm to "
                             "requeue it (then submit its script again)", "action": name}
        if name in ("cancel_job", "hold_job", "release_job", "update_job"):  # before asking: is there anything to change?
            rc, out, _ = self.run(["squeue", "--me", "-h", "-j", args["job_id"].split("_")[0], "-o", "%T"])
            if rc != 0 or not out.strip():
                state = self.job_status(args["job_id"]).get("state")
                return {"error": f"job {args['job_id']} is not one of your queued or running jobs"
                                 + (f" (state: {state})" if state else " (not found)"), "action": name}
        if name in ACTIONS and not (name == "submit_job" and args.get("test_only")):
            ok = self.confirm(name, args)  # True, or False / a reason string when not approved
            if ok is not True:
                return {"error": ok if isinstance(ok, str) and ok else "the user declined this action", "action": name}
        note = None
        if args.get("partition"):
            args["partition"], note = self.resolve_partition(args["partition"], all_ok=name == "gpu_availability")
            if args["partition"] is False:
                return {"error": note}
            if args["partition"] is None:
                del args["partition"]
        result = getattr(self, name)(**args)
        if isinstance(result, dict) and "invalid partition" in str(result.get("error", "")).lower() and self.partitions():
            result["error"] += "; partitions on this cluster: " + ", ".join(self.partitions())
        if note and isinstance(result, dict):
            result["note"] = note
        return result

    def partitions(self):
        if self._parts is None:
            rc, out, _ = self.run(["sinfo", "-h", "-o", "%R"])
            self._parts = sorted(set(out.split())) if rc == 0 else []
        return self._parts

    def resolve_partition(self, name, all_ok=False):
        """Models often guess a partition ("boost", "gpu", the cluster's name). Returns (partition, note): the exact
        name; the one partition that contains the guess; None (all partitions) if all_ok; or False with an error that
        lists the real partitions, so the model can retry."""
        parts = self.partitions()
        if not parts or name in parts:
            return name, None
        match = [p for p in parts if name.lower() in p.lower()]
        if len(match) == 1:
            return match[0], f"there is no partition {name!r}; used {match[0]!r}"
        listed = ", ".join(parts)
        if all_ok:
            return None, f"{name!r} is not a partition name, so all partitions are shown (partitions: {listed})"
        return False, f"there is no partition {name!r}; partitions on this cluster: {listed}"

    # --- tools -----------------------------------------------------------------------------------
    def job_status(self, job_id):
        fmt = "%i|%j|%T|%r|%P|%D|%M|%l|%N|%S"
        rc, out, err = self.run(["squeue", "-h", "-j", job_id, "-o", fmt])
        line = out.strip().splitlines()[0] if rc == 0 and out.strip() else ""
        if line:
            i, name, state, reason, part, nodes, elapsed, limit, nodelist, start = _fields(line, 10)
            job = {"job_id": i, "name": name, "state": state, "partition": part, "nodes": int(nodes or 0),
                   "elapsed": elapsed, "time_limit": limit}
            if state == "PENDING":
                job |= {"reason": reason, "est_start": start}
            else:
                job["node_list"] = nodelist
            return job
        acct = self._sacct(job_id)  # no longer in the queue: the accounting record
        if acct:
            return {k: acct[k] for k in ("job_id", "name", "state", "partition", "elapsed", "time_limit", "exit_code",
                                          "node_list") if k in acct}
        return {"job_id": job_id, "found": False, "error": (err.strip() or f"job {job_id} not found")}

    def list_queue(self, state=None, partition=None):
        argv = ["squeue", "--me", "-h", "-o", "%i|%j|%T|%P|%M|%l|%r"]
        if state:
            argv += ["-t", state]
        if partition:
            argv += ["-p", partition]
        rc, out, err = self.run(argv)
        if rc != 0:
            return {"error": err.strip() or "squeue failed"}
        jobs = []
        for line in out.strip().splitlines():
            i, name, st, part, elapsed, limit, reason = _fields(line, 7)
            j = {"job_id": i, "name": name, "state": st, "partition": part, "elapsed": elapsed, "time_limit": limit}
            if st == "PENDING":
                j["reason"] = reason
            jobs.append(j)
        if not jobs:
            message = f"You have no {state} jobs." if state else "You have no running or pending jobs."
            return {"jobs": jobs, "message": message}
        if len(jobs) > MAX_JOBS:  # hundreds of jobs would push the question out of the model's context
            return {"jobs": jobs[:MAX_JOBS], "total_jobs": len(jobs),
                    "note": f"only the first {MAX_JOBS} of {len(jobs)} jobs are listed; filter by state or partition"}
        return {"jobs": jobs}

    def submit_job(self, script, test_only=False):
        if not script.lstrip().startswith("#!"):
            if _looks_like_path(script):
                return {"error": "script must be the full text of the batch script, starting with #! and #SBATCH "
                                 "lines. A path or URL does not work: the server cannot read your files. "
                                 "Ask the user for the script text."}
            return {"error": "sbatch: error: This does not look like a batch script. The first line must start with "
                             "#! followed by the path to an interpreter."}
        # command-line options win over #SBATCH lines, so only add the defaults the script does not set itself
        defaults, given = dict(self.job_defaults), _script_opts(script)
        reservation = defaults.pop("reservation", None)
        if reservation is not None and "reservation" not in given:
            if str(reservation).startswith("auto:"):  # the name changes daily: use the one ACTIVE match of auto:<prefix>
                prefix = str(reservation)[5:]
                names, error = self._active_reservation(prefix)
                if not error and not names:
                    error = f"no ACTIVE reservation that starts with {prefix}; the job was not submitted"
                if not error and len(names) > 1:
                    error = (f"more than one ACTIVE reservation starts with {prefix} ({', '.join(names)}); "
                             "the job was not submitted")
                if error:  # resolve before anything is written on the cluster
                    return {"error": error}
                reservation = names[0]
            defaults["reservation"] = reservation
        opts, applied = "", []
        for key, opt in _SBATCH_OPTS.items():
            value = defaults.get(key)
            if value is None or key in given:
                continue
            opts += f" {opt}={shlex.quote(str(value))}"
            applied.append(f"{opt}={shlex.quote(str(value))}")
        path = f"{self.workdir.rstrip('/')}/job_{time.strftime('%Y%m%d_%H%M%S')}_{abs(hash(script)) % 10**6:06d}.sh"
        workdir, script_file = _quote_path(path.rsplit("/", 1)[0]), _quote_path(path)
        rc, _, err = self.run(["bash", "-c", f'mkdir -p {workdir} && cat > {script_file}'], stdin=script)
        if rc != 0:
            return {"error": f"could not write the script: {err.strip()}"}
        argv = ["bash", "-c", f"cd {workdir} && sbatch --parsable{opts} {'--test-only ' if test_only else ''}{script_file}"]
        rc, out, err = self.run(argv)
        if not test_only and self._no_answer(rc):
            return _unclear("submit_job", err)
        if test_only:  # sbatch --test-only reports on stderr
            msg = (err or out).strip()
            if rc != 0:
                return _sbatch_error(msg)
            res = {"valid": True, "message": msg, "script_file": path}
        else:
            if rc != 0:
                return _sbatch_error(err.strip() or out.strip() or "sbatch failed")
            jid = out.strip().split(";")[0]
            res = {"submitted": True, "job_id": jid, "message": f"Submitted batch job {jid}", "script_file": path}
        if applied:
            res["defaults_applied"] = applied
        return res

    def cancel_job(self, job_id):
        rc, out, _ = self.run(["squeue", "--me", "-h", "-j", job_id.split("_")[0], "-o", "%i"])
        if rc != 0 or not out.strip():
            return {"cancelled": False, "message": f"job {job_id} is not one of your queued or running jobs"}
        before = self.job_status(job_id).get("state", "unknown")
        rc, _, err = self.run(["scancel", job_id])
        if self._no_answer(rc):
            return _unclear("cancel_job", err)
        if rc != 0:
            return {"cancelled": False, "message": err.strip() or "scancel failed"}
        return {"cancelled": True, "message": f"Job {job_id} cancelled (was {before})"}

    def read_job_log(self, job_id, stream="stderr", tail_lines=20):
        if not 1 <= tail_lines <= 200:
            raise ToolError("tail_lines must be between 1 and 200")
        path = self._log_path(job_id, stream)
        if not path:
            return {"error": f"no {stream} file found for job {job_id}"}
        rc, out, err = self.run(["tail", "-n", str(tail_lines), path])
        if rc != 0:
            return {"error": err.strip() or f"{path} does not exist (yet)", "file": path}
        # a progress bar rewrites one line with carriage returns: keep what a terminal would show last
        lines = [line.rstrip("\r").rsplit("\r", 1)[-1] for line in out.removesuffix("\n").split("\n")] if out else []
        res = {"file": path, "lines": lines}
        if sum(len(line) + 1 for line in lines) > MAX_LOG_CHARS:
            text = "\n".join(lines)
            res = {"file": path, "lines": text[-MAX_LOG_CHARS:].split("\n"),
                   "truncated": f"only the last {MAX_LOG_CHARS:,} of {len(text):,} characters are shown"}
        if path == self._log_path(job_id, "stdout" if stream == "stderr" else "stderr"):
            res["note"] = "stdout and stderr go to the same file (no separate --error file)"
        return res

    def job_accounting(self, job_id):
        acct = self._sacct(job_id)
        if not acct:
            return {"job_id": job_id, "error": "no accounting record (yet)"}
        return acct

    def gpu_availability(self, partition=None):
        argv = ["sinfo", "-N", "-h", "-O", "NodeList:40,Partition:40,Gres:80,GresUsed:80,StateCompact:20"]
        if partition:
            argv += ["-p", partition]
        rc, out, err = self.run(argv)
        if rc != 0:
            return {"error": err.strip() or "sinfo failed"}
        # The model added A100 and Quadro GPUs together when asked for free A100s: give the sums per type. A node that
        # is in several partitions has its GPUs only once.
        parts, seen, by_type, counted = {}, set(), {}, set()
        for line in out.splitlines():
            f = line.split()
            if len(f) < 5 or (f[0], f[1]) in seen:
                continue
            seen.add((f[0], f[1]))
            total, gtype = _gpus(f[2])
            if not total:
                continue
            used = _gpus(f[3])[0]
            p = parts.setdefault(f[1].rstrip("*"), {"partition": f[1].rstrip("*"), "gpu_type": gtype, "gpus_total": 0,
                                                    "gpus_free": 0, "idle_nodes": 0})
            p["gpus_total"] += total
            usable = not _UNUSABLE_NODE.search(f[4])
            if usable:
                p["gpus_free"] += max(0, total - used)
                p["idle_nodes"] += f[4].startswith("idle")
            if f[0] not in counted:
                counted.add(f[0])
                in_use = _gpus_by_type(f[3])
                for kind, n in _gpus_by_type(f[2]).items():
                    by_type[kind] = by_type.get(kind, 0) + (max(0, n - in_use.get(kind, 0)) if usable else 0)
        if partition and not parts:
            return {"error": f"no GPU nodes in partition {partition} (or the partition does not exist)"}
        res = {"partitions": list(parts.values()), "free_gpus_by_type": by_type}
        self._add_your_limits(res)
        return res

    def partition_info(self, partition=None):
        argv = ["scontrol", "show", "partition", "-o"] + ([partition] if partition else [])
        rc, out, err = self.run(argv)
        if rc != 0:
            return {"error": err.strip() or "scontrol failed"}
        res = []
        for line in out.strip().splitlines():
            kv = dict(re.findall(r"(\w+)=(\S+)", line))
            name = kv.get("PartitionName")
            rc2, nodes, _ = self.run(["sinfo", "-h", "-p", name, "-o", "%c|%m|%G"])
            cpus = mem = gres = None
            if rc2 == 0 and nodes.strip():
                c, m, g = nodes.strip().splitlines()[0].split("|")
                cpus, mem, gres = int(c.rstrip("+") or 0), f"{int(m.rstrip('+') or 0) // 1024}G", g
            gpus, gtype = _gpus(gres or "")
            res.append({"partition": name, "max_time": kv.get("MaxTime"), "nodes": int(kv.get("TotalNodes", 0)),
                        "max_nodes_per_job": kv.get("MaxNodes"), "qos": kv.get("QoS"), "gpus_per_node": gpus,
                        "gpu_type": gtype, "cpus_per_node": cpus, "mem_per_node": mem})
        if partition:
            return res[0] if res else {"error": f"invalid partition {partition!r}"}
        return {"partitions": res}

    def reservation_info(self, name=None):
        rc, out, err = self.run(["scontrol", "show", "reservation"])
        if rc != 0:
            return {"error": err.strip() or out.strip() or "scontrol show reservation failed"}
        found = [f for f in _parse_reservations(out) if not name or f.get("ReservationName") == name]
        if name and not found:
            return {"error": f"Reservation {name} not found"}
        return {"reservations": [{"name": f["ReservationName"], "state": f.get("State"), "start": f.get("StartTime"),
                                  "end": f.get("EndTime"), "partition": f.get("PartitionName"),
                                  "node_count": int(f["NodeCnt"]) if f.get("NodeCnt", "").isdigit() else 0,
                                  "accounts": f.get("Accounts"),
                                  "jobs": self._reservation_jobs(f["ReservationName"])} for f in found]}

    def job_script(self, job_id):
        rc, out, err = self.run(["scontrol", "write", "batch_script", job_id, "-"])
        if rc == 0 and out.strip():
            return {"job_id": job_id, "script": out}
        rc, out, err2 = self.run(["sacct", "-n", "-j", job_id, "--batch-script"])
        if rc == 0 and out.strip().startswith(("#!", "Batch Script")):
            return {"job_id": job_id, "script": re.sub(r"^Batch Script for \S+\n-+\n", "", out)}
        if rc == 0 and out.strip() == "NONE":  # the job exists, but this cluster does not keep finished jobs' scripts
            return {"job_id": job_id, "error": f"job {job_id} has finished and this cluster does not keep the batch "
                    "scripts of finished jobs (Slurm AccountingStoreFlags without job_script); a script is "
                    "available only while its job is queued or running"}
        if rc == 0 and not out.strip():
            return {"job_id": job_id, "error": f"no job {job_id} found"}
        return {"error": (err2.strip() or err.strip() or f"no batch script stored for job {job_id}")}

    def recent_jobs(self, days=7):
        fields = ["JobID", "JobName", "State", "ExitCode", "Elapsed", "End", "Partition"]
        days = max(1, min(days, 60))
        rc, out, err = self.run(["sacct", "-X", "-n", "-P", "-S", f"now-{days}days",
                                 f"--format={','.join(fields)}"])
        if rc != 0:
            return {"error": err.strip() or "sacct failed"}
        rows = [dict(zip(fields, _fields(l, len(fields)))) for l in out.strip().splitlines() if l.strip()]
        # newest first: running jobs (End 'Unknown') on top, then by end time
        rows.sort(key=lambda r: ("9999" if not r["End"][:1].isdigit() else r["End"]), reverse=True)
        jobs = [{"job_id": r["JobID"], "name": r["JobName"], "state": _state(r["State"]), "exit_code": r["ExitCode"],
                 "elapsed": r["Elapsed"], "end": r["End"], "partition": r["Partition"]} for r in rows[:10]]
        return {"jobs": jobs, "days": days} if jobs else {"jobs": [], "note": f"no jobs in the last {days} days"}

    # --- own-jobs guard (same as cancel_job) -------------------------------------------------------
    def _own_job(self, job_id, finished=False):
        """True if the job is one of the user's queued or running jobs, or with finished=True also one that ended a
        few minutes ago (Slurm still holds it for MinJobAge, and can requeue it)."""
        rc, out, _ = self.run(["squeue", "--me", "-h", "-j", job_id.split("_")[0], *(["-t", "all"] if finished else []),
                               "-o", "%i"])
        return rc == 0 and bool(out.strip())

    def _no_answer(self, rc):
        """True when a command got no answer (timeout, or the ssh connection broke): it may still have run."""
        return rc == 124 or bool(self.ssh and rc == 255)

    def job_usage(self, job_id):
        fields = ["JobID", "AveCPU", "MaxRSS", "AveRSS", "MaxVMSize"]
        # --allsteps: a job that runs its programs without srun has only a batch step, which plain `sstat -j` skips
        # (checked on Curiosity: `sstat -j` empty, `sstat --allsteps -j` shows the batch step)
        rc, out, _ = self.run(["sstat", "--allsteps", "-j", job_id, f"--format={','.join(fields)}", "-P", "-n"])
        rows = [dict(zip(fields, l.split("|"))) for l in out.strip().splitlines() if l.strip()] if rc == 0 else []
        rows = [r for r in rows if not r["JobID"].endswith(".extern")]  # the extern step has no useful numbers
        for r in rows:  # '5918748772K' was read as 5.9 GB (it is 5.6 TB): give memory with its unit, like job_accounting
            for k in ("MaxRSS", "AveRSS", "MaxVMSize"):
                if r.get(k):
                    r[k] = _mem_text(_mem_gb(r[k]))
        if not rows:
            return {"error": f"no live usage for job {job_id}: it is not running (sstat only covers running jobs). "
                             "For finished jobs use job_accounting."}
        return {"job_id": job_id, "steps": rows}

    def account_info(self):
        """Accounts, usable QOS with limits, and fairshare in one call: asked "what is my fairshare and which QOS can I
        use?", the model ran only `sshare` and then invented QOS limits (QA sweeps on curiosity, Oct 28)."""
        rc, out, err = self.run(["sacctmgr", "-nP", "show", "assoc", f"user={self.user()}", "format=account,partition,qos"])
        if rc != 0:
            return {"error": err.strip() or "sacctmgr failed"}
        accounts = sorted({line.split("|")[0].strip() for line in out.strip().splitlines() if line.strip()} - {""})
        _, assoc = self._assoc()
        allowed, all_parts, qoses = assoc if isinstance(assoc, tuple) else (set(), True, [])
        res = {"accounts": accounts, "partitions": "all" if all_parts else sorted(allowed),
               "qos": [self._qos_limit(q) for q in qoses]}
        rc, out, err = self.run(["sshare", "-U"])
        res["fairshare"] = out.strip() if rc == 0 else {"error": err.strip() or "sshare failed"}
        return res

    def job_priority(self, job_id):
        rc, out, err = self.run(["sprio", "-j", job_id, "-l"])
        if rc != 0:
            return {"error": err.strip() or "sprio failed"}
        res = {"job_id": job_id, "priority": out.strip(), "sprio_exit_code": rc}
        if not any(l.split() and l.split()[0].isdigit() for l in out.strip().splitlines()):
            res["note"] = f"job {job_id} is not pending (sprio only ranks waiting jobs)"
        rc, out, err = self.run(["sshare", "-U", "-l"])
        res |= {"shares": out.strip(), "sshare_exit_code": rc}
        if rc != 0:
            res["shares_error"] = err.strip() or "sshare failed"
        return res

    def update_job(self, job_id, field, value):
        if error := _bad_value(value):
            return {"error": error}
        if not self._own_job(job_id):
            return {"updated": False, "message": f"job {job_id} is not one of your queued or running jobs"}
        rc, out, err = self.run(["scontrol", "update", f"JobId={job_id}", f"{field}={value}"])
        if self._no_answer(rc):
            return _unclear("update_job", err)
        if rc != 0:
            return {"updated": False, "message": err.strip() or "scontrol update failed"}
        return {"updated": True, "job_id": job_id, "field": field, "value": value}

    def hold_job(self, job_id):
        return self._scontrol_act("hold", job_id)

    def release_job(self, job_id):
        return self._scontrol_act("release", job_id)

    def requeue_job(self, job_id):
        return self._scontrol_act("requeue", job_id)

    def _scontrol_act(self, action, job_id):
        if not self._own_job(job_id, finished=action == "requeue"):
            return {action: False, "message": f"job {job_id} is not one of your queued or running jobs"}
        rc, _, err = self.run(["scontrol", action, job_id])
        if self._no_answer(rc):
            return _unclear(f"{action}_job", err)
        past = {"hold": "held", "release": "released", "requeue": "requeued"}[action]
        if rc != 0:
            return {action: False, "message": err.strip() or f"scontrol {action} failed"}
        return {action: True, "job_id": job_id, "message": f"Job {job_id} {past}"}

    READONLY_OK = {"squeue", "sinfo", "sacct", "sstat", "sprio", "sshare"}
    _SHELL_METACHARS = re.compile(r"[|;&><$`()\n]")
    # Options that may come before `show`: flags, or options with their value attached. One that takes the next word
    # as its value would hide the real command: in `scontrol -M show update JobId=1 ...`, "show" is a cluster name.
    _BEFORE_SHOW = re.compile(r"-[adFhilnopPQrsv]+|-M.+|--[a-z]+=.*|--(?:all|details|future|local|oneliner|quiet|noheader|"
                              r"parsable2?|readonly|associations|json|yaml|federation|sibling|verbose)")

    def run_readonly_command(self, command):
        if re.search(r"\$\{?USER\b", command) and self.user():  # the only variable allowed: the user's own name
            command = re.sub(r"\$\{USER\}|\$USER\b", self.user(), command)
        # The model adds `| tail -5` or `| grep FAILED` and looped on the refusal (live test, Oct 28). Nothing runs in a
        # shell: only the command before the first pipe runs; head, tail, grep and wc -l are applied here in Python.
        stages = _pipeline(command)
        if stages is None:
            return {"error": "refused: cannot parse the command (unbalanced quotes)"}
        command, filters = stages[0], stages[1:]
        if self._SHELL_METACHARS.search(command):
            return {"error": "refused: shell metacharacters ( | ; & > < $ ` ( ) newline ) are not allowed" + DOCS_HINT}
        try:
            argv = shlex.split(command)
        except ValueError as e:
            return {"error": f"refused: cannot parse the command ({e})"}
        if argv[:1] in (["scontrol"], ["sacctmgr"]):  # `sacctmgr -P show ...`: options may come first
            first = next((i for i, a in enumerate(argv) if i and not a.startswith("-")), 0)
            ok = argv[first] == "show" and all(self._BEFORE_SHOW.fullmatch(a) for a in argv[1:first])
        elif argv and argv[0] in self.READONLY_OK:
            ok = True
        else:
            ok = False
        if not ok:
            return {"error": "refused: only read-only commands are allowed "
                             "(squeue, sinfo, sacct, sstat, sprio, sshare, scontrol show, sacctmgr show)" + DOCS_HINT}
        rc, out, err = self.run(argv)
        out, note = _apply_filters(out, filters)
        if len(out) > 8000:
            out = out[:8000] + "[truncated]"
        return {"command": command, "exit_code": rc, "stdout": out, "stderr": err, **({"note": note} if note else {})}

    # --- helpers ---------------------------------------------------------------------------------
    def _add_your_limits(self, res):
        """Extend a gpu_availability result with the user's association and QOS limits. The limits part never
        fails the tool: problems land in the result as {'error': ...} instead."""
        try:
            rc, assoc = self._assoc()
            if rc != 0:
                res["your_limits"] = {"error": assoc}
                return
            allowed, all_parts, qoses = assoc
            for p in res["partitions"]:
                p["allowed_for_you"] = all_parts or p["partition"] in allowed
            limits = [self._qos_limit(q) for q in qoses]
            res["your_limits"] = limits[0] if len(limits) == 1 else limits
        except Exception as e:  # never fail the tool because of the limits part
            res["your_limits"] = {"error": str(e)}

    def _assoc(self):
        """(rc, parsed) `sacctmgr show assoc` of the user, cached per instance: the partitions the user may use
        (empty field = all), and the QOS names. On failure the second slot is the error text."""
        if self._assoc_cache is None:
            rc, out, err = self.run(["sacctmgr", "-nP", "show", "assoc", f"user={self.user()}",
                                     "format=account,partition,qos"])
            if rc != 0:
                self._assoc_cache = (rc, err.strip() or "sacctmgr failed")
            else:
                allowed, all_parts, qoses = set(), False, []
                for line in out.strip().splitlines():
                    f = line.split("|")
                    part = f[1].strip() if len(f) > 1 else ""
                    if part:
                        allowed.add(part)
                    else:  # empty partition field: the association is not limited to partitions
                        all_parts = True
                    for q in (f[2] if len(f) > 2 else "").split(","):
                        if q.strip() and q.strip() not in qoses:
                            qoses.append(q.strip())
                self._assoc_cache = (0, (allowed, all_parts, qoses))
        return self._assoc_cache

    def _qos_limit(self, qos):
        """The limits of one QOS plus the GPUs its jobs use now: team_gpus_in_use counts the RUNNING jobs of all
        users in the QOS and your_gpus_in_use only the current user's (each null when it cannot be parsed)."""
        limit = {"qos": qos, "gpu_limit": None, "cpu_limit": None, "max_wall": None, "team_gpus_in_use": None,
                 "your_gpus_in_use": None, "gpus_free_in_team_limit": None}
        rc, out, err = self.run(["sacctmgr", "-nP", "show", "qos", qos, "format=name,grptres,maxtresperuser,maxwall"])
        if rc != 0:
            limit["error"] = err.strip() or "sacctmgr failed"
            return limit
        row = (out.strip().splitlines() or [""])[0].split("|")
        row += [""] * (4 - len(row))
        grp, per_user = _tres(row[1]), _tres(row[2])
        limit |= {"cpu_limit": grp.get("cpu"), "max_wall": row[3].strip() or None}
        if per_user.get("gpu") is not None:
            limit["max_gpu_per_user"] = per_user["gpu"]
        if grp.get("gpu") is None:
            limit["note"] = "no group GPU limit in this QOS"
        else:
            limit["gpu_limit"] = grp["gpu"]
        used = self._gpus_in_use(qos)
        limit["team_gpus_in_use"] = used
        user = self.user()
        yours = self._gpus_in_use(qos, user=user) if user else None
        limit["your_gpus_in_use"] = yours
        free = grp.get("gpu") - used if grp.get("gpu") is not None and used is not None else None
        qos_free, capped = free, False
        if per_user.get("gpu") is not None and yours is not None:  # the per-user cap binds the user alone
            yours_free = per_user["gpu"] - yours
            capped = free is not None and yours_free < free
            free = yours_free if free is None else min(free, yours_free)
        if free is not None:  # one cap missing: the other one alone decides
            limit["gpus_free_in_team_limit"] = max(0, free)
        if limit["gpu_limit"] is not None and limit["gpus_free_in_team_limit"] is not None:
            free = limit["gpus_free_in_team_limit"]
            # the QOS limit is shared by all users of the QOS (on Leonardo's boost_qos_dbg that is every project, not
            # only the user's team); with the per-user cap smaller, the note said "32 of 512 team GPUs are free" while
            # 305 of 512 were in use (Oct 29)
            if free == 0 and not capped:
                note = (f"The users of QOS {qos} use all {limit['gpu_limit']} of its GPUs now "
                        f"({'unknown' if yours is None else yours} of them are yours). Slurm still accepts a new GPU "
                        "job, but it waits PENDING (reason QOSGrpGRES or QOSGrpGpuLimit) until GPUs of the QOS are "
                        "free. sbatch --test-only does not check this limit.")
            elif capped:
                note = (f"{qos_free} of the {limit['gpu_limit']} GPUs of QOS {qos} are free now (the limit is shared by "
                        f"all users of the QOS). You may use at most {per_user['gpu']} GPUs at a time and use {yours} "
                        f"now, so you can start {free} more.")
            else:
                note = (f"{free} of the {limit['gpu_limit']} GPUs of QOS {qos} are free now. The limit is shared by all "
                        "users of the QOS.")
            limit["note"] = f"{limit['note']} {note}" if "note" in limit else note
        return limit

    def _gpus_in_use(self, qos, user=None):
        """GPUs in use by the RUNNING jobs of one QOS (pending jobs hold no GPUs yet), of all its users or only of
        user: counted from the allocated TRES (tres-alloc, the only source that covers jobs submitted with --gpus=N
        or --gpus-per-task, whose per-node gres %b shows N/A), falling back per job with no gpu TRES entry to the
        per-node gres (%b) times the node count (%D); null when they cannot be parsed."""
        cmd = ["squeue", "-h", "-q", qos, "-t", "RUNNING"]
        if user:
            cmd += ["-u", user]
        # tres-alloc has no %-token, so -o cannot print it: one -O row per job, the pipe is a suffix field
        rc, out, _ = self.run(cmd + ["-O", "tres-alloc:|,gres:|,numnodes:|"])
        if rc != 0:
            return None
        total = 0
        for line in out.strip().splitlines():
            tres_alloc, gres, nodes = (line.split("|") + ["", ""])[:3]
            gpu = _tres_gpu(tres_alloc)
            if gpu is not None:  # the allocated TRES of the job, e.g. cpu=8,gres/gpu=2
                total += gpu
                continue
            try:  # fallback: the per-node gres (%b, e.g. gpu:a100:2) times the node count
                total += _tres(gres).get("gpu", 0) * int(nodes.strip())
            except ValueError:
                return None
        return total

    def _active_reservation(self, prefix):
        """The names of the ACTIVE reservations whose name starts with prefix, or an error string in the second slot."""
        rc, out, err = self.run(["scontrol", "show", "reservation"])
        if rc != 0:
            return [], f"scontrol show reservation failed: {(err or out).strip() or 'scontrol failed'}"
        return [f["ReservationName"] for f in _parse_reservations(out)
                if f.get("State") == "ACTIVE" and f.get("ReservationName", "").startswith(prefix)], None

    def _reservation_jobs(self, name):
        """The queued or running jobs that hold resources in one reservation."""
        rc, out, _ = self.run(["squeue", "-R", name, "-h", "-o", "%i|%j|%u|%T|%M"])
        if rc != 0:
            return []
        return [{"job_id": i, "name": jname, "user": user, "state": state, "time": elapsed}
                for i, jname, user, state, elapsed in (_fields(l, 5) for l in out.strip().splitlines())]

    def _sacct(self, job_id):
        fields = "JobID,JobName,State,ExitCode,Partition,Elapsed,Timelimit,NodeList,MaxRSS,TotalCPU,AllocCPUS,AllocTRES,NTasks"
        rc, out, _ = self.run(["sacct", "-n", "-P", "-j", job_id, f"--format={fields}"])
        if rc != 0 or not out.strip():
            return None
        names = fields.split(",")
        rows = [dict(zip(names, _fields(l, len(names)))) for l in out.strip().splitlines()]
        main = next((r for r in rows if r["JobID"] == job_id), rows[0])
        # MaxRSS is the largest single task of a step. Like seff, count it for every task of the step: 8 tasks of 10 GB
        # in a 100 GB job looked like 10% used, and the advice was to ask for far less memory.
        steps = [(_mem_gb(r["MaxRSS"]), int(r["NTasks"]) if r["NTasks"].isdigit() else 1) for r in rows if r["MaxRSS"]]
        rss = [m for m, _ in steps]
        used, tasks = max(((m * n, n) for m, n in steps), default=(0, 1))
        acct = {"job_id": main["JobID"], "name": main["JobName"], "state": _state(main["State"]),
                "exit_code": main["ExitCode"], "partition": main["Partition"], "elapsed": main["Elapsed"],
                "time_limit": main["Timelimit"], "node_list": main["NodeList"]}
        if rss:
            acct["max_rss"] = _mem_text(max(rss))
        mem = re.search(r"\bmem=([\d.]+[KMGT]?)", main["AllocTRES"])
        if mem:  # requested vs used, like seff: a job that asked for 120G and used 4G should ask for less
            acct["memory_requested"] = _mem_text(_mem_gb(mem.group(1)))
            if rss and _mem_gb(mem.group(1)):
                acct["memory_efficiency"] = f"{100 * used / _mem_gb(mem.group(1)):.0f}%"
                if tasks > 1:
                    acct["memory_note"] = (f"max_rss is the largest single task; memory_efficiency counts it for all {tasks} "
                                           "tasks of the step (an upper estimate, like seff)")
        el, cpu, n = _secs(main["Elapsed"]), _secs(main["TotalCPU"]), int(main["AllocCPUS"] or 0)
        if el and n:
            acct["cpu_efficiency"] = f"{100 * cpu / (el * n):.0f}%"
        if el and _secs(main["Timelimit"]):
            acct["time_limit_used"] = f"{100 * el / _secs(main['Timelimit']):.0f}%"
        g = re.search(r"gres/gpu(?::[^=,]+)?=(\d+)", main["AllocTRES"])
        acct["gpus"] = int(g.group(1)) if g else 0
        if acct["gpus"]:
            acct["gpu_utilization"] = "not recorded by Slurm accounting on this cluster"
        return acct

    def _log_path(self, job_id, stream):
        key = "StdErr" if stream == "stderr" else "StdOut"
        rc, out, _ = self.run(["scontrol", "show", "job", job_id])
        if rc == 0 and (m := re.search(rf"\b{key}=(\S.*?)(?=\s+\w+=|\s*$)", out, re.M)):  # a path may hold spaces
            return m.group(1)
        # Finished jobs: sacct keeps the unexpanded --output/--error patterns. An empty StdErr means stderr went to
        # the StdOut file (no --error line); both empty means Slurm's default name in the working directory.
        fields = ["StdOut", "StdErr", "WorkDir", "JobName", "User", "JobIDRaw"]
        rc, out, _ = self.run(["sacct", "-n", "-P", "-X", "-j", job_id, f"--format={','.join(fields)}"])
        if rc == 0 and out.strip():
            row = dict(zip(fields, out.strip().splitlines()[0].split("|") + [""] * len(fields)))
            path = row[key] or row["StdOut"]
            if not path:
                return f"{row['WorkDir']}/slurm-{job_id}.out" if row["WorkDir"] else None
            path = _expand(path, job_id, row)
            return path if path.startswith("/") or not row["WorkDir"] else f"{row['WorkDir']}/{path}"
        return None


def _expand(pattern, job_id, row):
    """Slurm filename patterns (sbatch --output): %j job id, %A/%a array job id/index, %x job name, %u user, %% %."""
    array, _, index = job_id.partition("_")
    values = {"j": row.get("JobIDRaw") or array, "A": array, "a": index, "x": row.get("JobName", ""),
              "u": row.get("User", ""), "%": "%"}
    return re.sub(r"%(?:\d+)?([jAaxu%])", lambda m: values[m.group(1)], pattern)


def _parse_reservations(out):
    """'scontrol show reservation' text -> one {KEY: VALUE} dict per reservation (records split by blank lines)."""
    out = out.strip()
    if not out or "no reservations in the system" in out.lower():
        return []
    found = [dict(f.split("=", 1) for f in record.split() if "=" in f) for record in out.split("\n\n")]
    return [f for f in found if "ReservationName" in f]


def _pipeline(command):
    """Split a command line at the pipes that are outside quotes: ['sacct ...', 'grep -E A|B', ...], or None."""
    stages, cur, quote = [], "", None
    for ch in command:
        if quote:
            quote = None if ch == quote else quote
        elif ch in "'\"":
            quote = ch
        elif ch == "|":
            stages.append(cur.strip())
            cur = ""
            continue
        cur += ch
    return None if quote else stages + [cur.strip()]


def _apply_filters(out, filters):
    """head/tail [-n] N, grep [-i] [-v] [-E] PATTERN and wc -l on command output, in Python (no shell); other
    stages are skipped and named in the returned note."""
    lines, skipped = out.splitlines(), []
    for f in filters:
        try:
            argv = shlex.split(f)
        except ValueError:
            skipped.append(f)
            continue
        cmd, opts = (argv[0] if argv else ""), argv[1:]
        nums = [int(x.lstrip("-")) for x in opts if x.lstrip("-").isdigit()]
        if cmd in ("head", "tail") and all(x in ("-n",) or x.lstrip("-").isdigit() for x in opts):
            n = nums[-1] if nums else 10
            lines = lines[:n] if cmd == "head" else lines[len(lines) - min(n, len(lines)):]
        elif cmd in ("grep", "egrep") and _GREP_OPTS.fullmatch(" ".join(opts[:-1])) and not opts[-1].startswith("-"):
            letters = "".join(opts[:-1])  # options may be joined: -iE, -vi
            flags = re.I if "i" in letters else 0
            pattern = re.escape(opts[-1]) if "F" in letters else opts[-1].replace("\\|", "|")
            try:
                rx = re.compile(pattern, flags)
            except re.error:
                rx = re.compile(re.escape(pattern), flags)
            keep = "v" not in letters
            lines = [l for l in lines if bool(rx.search(l)) == keep]
        elif cmd == "wc" and opts == ["-l"]:
            lines = [str(len(lines))]
        else:
            skipped.append(f)
    note = (f"only head, tail, grep and wc -l are applied after a pipe; skipped: {' | '.join(skipped)}"
            if skipped else None)
    return "\n".join(lines) + ("\n" if lines else ""), note


_GREP_OPTS = re.compile(r"(?:-[ivEFGe]+(?: |$))*")  # the options applied here; others (-c, -A 3) are named in the note


def _fields(line, n, name=1):
    """The n '|'-separated fields of one squeue or sacct row. Slurm does not escape a '|' inside a job name (field
    number `name`), so surplus pieces are joined back into the name."""
    f = line.split("|")
    if (extra := len(f) - n) > 0:
        f[name:name + extra + 1] = ["|".join(f[name:name + extra + 1])]
    return f + [""] * (n - len(f))


def _state(text):
    """'CANCELLED by 1234' -> 'CANCELLED'."""
    return (text.split() or ["UNKNOWN"])[0]


def _bad_value(value):
    """An error text when a new job setting holds whitespace or shell characters, else None."""
    if re.search(r"[\s|;&><$`()\\]", value) or value.startswith("-"):
        return f"invalid value {value!r} (no whitespace or shell characters allowed)"
    return None


def _quote_path(path):
    """A path quoted for the shell; a leading ~/ stays outside the quotes so that the shell still expands it."""
    return "~/" + shlex.quote(path[2:]) if path.startswith("~/") else shlex.quote(path)


def _unclear(name, err):
    """The result of an action whose command never answered: it is not known whether it happened."""
    return {"error": f"no answer from the cluster ({err.strip() or 'connection lost'}): {name} may or may not have "
                     "happened. Check with list_queue or recent_jobs before trying it again.",
            "unclear": True, "action": name}


# gpu:4, gpu:a100:4(S:0-1), gpu:(null):2(IDX:0-1): Slurm writes "(null)" for GPUs in use that have no type
_GPU_COUNT = re.compile(r"gpu(?::(?:\(null\)|([A-Za-z0-9_.-]+)))?:(\d+)")


def _gpus_by_type(gres):
    """'gpu:a100:4(S:0-1),gpu:mig:2' -> {'a100': 4, 'mig': 2}; GPUs without a type count as 'gpu'."""
    found = {}
    for m in _GPU_COUNT.finditer(gres or ""):
        found[m.group(1) or "gpu"] = found.get(m.group(1) or "gpu", 0) + int(m.group(2))
    return found


def _gpus(gres):
    """'gpu:a100:4(S:0-1),...' -> (4, 'a100'); used GRES like 'gpu:a100:2(IDX:0-1)' -> (2, 'a100')."""
    total, gtype = 0, None
    for m in _GPU_COUNT.finditer(gres or ""):
        total += int(m.group(2))
        gtype = gtype or m.group(1)
    return total, gtype


def _tres(text):
    """TRES string 'cpu=256,gres/gpu=8' -> {'cpu': 256, 'gpu': 8}; also reads the 'gres/gpu:a100=2' (model) and
    'gpu:2' (colon count) shapes. Missing names are absent from the dict."""
    vals = {}
    for m in re.finditer(r"((?:gres/)?[a-z]+)(?::[A-Za-z0-9_.-]+)?[:=](\d+)", text or ""):
        key = "gpu" if m.group(1).endswith("gpu") else m.group(1)
        vals[key] = vals.get(key, 0) + int(m.group(2))
    return vals


def _tres_gpu(text):
    """The GPU count of a TRES string, or None without a gpu entry: the untyped gres/gpu=N entry counts alone (a
    cluster with typed GPU TRES also lists gres/gpu:a100=N, which is the same GPUs a second time), and the typed
    entries' sum only fills in when no untyped entry exists."""
    untyped, typed = None, 0
    for m in re.finditer(r"gres/gpu(?::([A-Za-z0-9_.-]+))?=(\d+)", text or ""):
        if m.group(1):
            typed += int(m.group(2))
        else:
            untyped = (untyped or 0) + int(m.group(2))
    return untyped if untyped is not None else (typed or None)


def _secs(t):
    """Slurm durations: [D-]HH:MM:SS, MM:SS(.mmm) -> seconds; 0 for words such as UNLIMITED or Partition_Limit."""
    if not re.fullmatch(r"(?:\d+-)?\d+(?::\d+){0,2}(?:\.\d+)?", t or ""):
        return 0
    days, _, rest = t.rpartition("-")
    parts = [float(p) for p in rest.split(":")]
    while len(parts) < 3:
        parts.insert(0, 0)
    return int(days or 0) * 86400 + parts[0] * 3600 + parts[1] * 60 + parts[2]


def _mem_gb(v):
    m = re.match(r"([\d.]+)([KMGT]?)", v or "")
    if not m:
        return 0.0
    return float(m.group(1)) * {"": 1 / 2**30, "K": 1 / 2**20, "M": 1 / 1024, "G": 1, "T": 1024}[m.group(2)]


def _mem_text(gb):
    """Memory for the model to read: '135.9 GB', or '5.51 TB' from 1024 GB on. The model read '5644.6G' as 5.6 GB
    (a QA sweep on curiosity, Oct 28), so large values get the larger unit and every value names its unit."""
    return f"{gb / 1024:.2f} TB" if gb >= 1024 else f"{gb:.1f} GB"


def describe(name, args):
    """One line for the confirmation prompt."""
    if name == "cancel_job":
        return f"cancel job {args.get('job_id')} (scancel)"
    if name == "submit_job":
        head = [l for l in args.get("script", "").splitlines() if l.startswith("#SBATCH")][:6]
        return "submit this job:\n  " + "\n  ".join(head or ["(no #SBATCH lines)"])
    if name == "update_job":
        return f"set {args.get('field')}={args.get('value')} on job {args.get('job_id')} (scontrol update)"
    if name == "hold_job":
        return f"hold job {args.get('job_id')} so the scheduler does not start it (scontrol hold)"
    if name == "release_job":
        return f"release held job {args.get('job_id')} back to the scheduler (scontrol release)"
    if name == "requeue_job":
        return f"put job {args.get('job_id')} back in the queue to run again (scontrol requeue)"
    return f"{name} {json.dumps(args)}"
