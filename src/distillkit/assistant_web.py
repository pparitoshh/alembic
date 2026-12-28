"""`hpc-assistant --web`: a local upload-and-chat page for the assistant. Standard library only.

Serves one page on 127.0.0.1 (documents never leave the machine). The user drops manuals (PDF, Markdown, text, HTML;
scanned PDFs are OCRed when tesseract is installed) and asks questions; answers stream in with their sources. The
same Assistant does the work as on the command line, so retrieval and prompts are identical to the evaluated setup.

    hpc-assistant --web              # http://127.0.0.1:8765
    hpc-assistant --web --port 9000
"""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import select
import shutil
import socket
import threading
import time
import traceback
import uuid

from distillkit.slurm_live import ClientGone

ALLOWED = {'.pdf', '.md', '.markdown', '.txt', '.text', '.html', '.htm', '.rst'}
MAX_UPLOAD = 200 * 1024 * 1024


def safe_name(name):
    """A plain file name for an upload: no directories, only safe characters, an allowed extension."""
    name = Path(name.replace('\\', '/')).name
    name = re.sub(r'[^A-Za-z0-9._ -]', '_', name).strip(' .') or 'document'
    if Path(name).suffix.lower() not in ALLOWED:
        raise ValueError(f'unsupported file type: {Path(name).suffix or "none"} (use PDF, Markdown, text or HTML)')
    return name


def save_upload(bot, name, data):
    """Store an uploaded manual under the index directory and index it; returns (file name, excerpts)."""
    name = safe_name(name)
    folder = bot.user_db.parent / 'uploads'
    incoming = folder / f'.incoming-{uuid.uuid4().hex}'  # an earlier upload with this name stays until this one works
    incoming.mkdir(parents=True)
    try:
        path = incoming / name
        path.write_bytes(data)
        n = bot.add(path)
        if not n:  # nothing to search: say so instead of listing an empty document
            raise ValueError(f'no text found in {name} (for a scanned PDF install tesseract and poppler)')
        os.replace(path, folder / name)
    finally:
        shutil.rmtree(incoming, ignore_errors=True)
    return name, n


def user_documents(bot):
    """[(file, excerpts)] already in the user index."""
    if not bot.user_db.exists():
        return []
    import sqlite3
    db = sqlite3.connect('file:' + str(bot.user_db) + '?mode=ro', uri=True)
    rows = db.execute('SELECT file, COUNT(*) FROM chunks GROUP BY file ORDER BY file').fetchall()
    db.close()
    return rows


class _Stream:
    """File-like object that sends what Assistant.ask writes as HTTP chunks. Raises ClientGone when the browser has
    closed the connection (not OSError, which the assistant explains as a failed model server)."""

    def __init__(self, wfile, connection=None):
        self.wfile, self.connection = wfile, connection

    def write(self, text):
        if text:
            data = text.encode()
            try:
                self.wfile.write(f'{len(data):x}\r\n'.encode() + data + b'\r\n')
            except OSError as e:
                raise ClientGone from e

    def flush(self):
        try:
            self.wfile.flush()
        except OSError as e:
            raise ClientGone from e

    def closed(self):
        """True when the browser closed the page: the socket is readable and empty."""
        if self.connection is None:
            return False
        try:
            return bool(select.select([self.connection], [], [], 0)[0]) and not self.connection.recv(1, socket.MSG_PEEK)
        except (OSError, ValueError):
            return True


LOOPBACK = {'127.0.0.1', 'localhost', '[::1]'}


def same_site(host, origin, own_hosts=LOOPBACK):
    """True for requests from this page or from a program without a browser. Any website the user visits can send
    requests to 127.0.0.1: without this check it could ask questions (with --yes also run job actions), and after
    pointing its own name at 127.0.0.1 (DNS rebinding) read the answers and the approval ids."""
    if host is not None and re.sub(r':\d+$', '', host).lower() not in own_hosts:
        return False
    return origin is None or (host is not None and origin.lower() == 'http://' + host.lower())


def make_handler(bot, approve_in_page=False, own_hosts=LOOPBACK):
    lock = threading.Lock()  # one conversation, one question at a time
    pending = {}  # agent actions waiting for the Approve/Deny buttons: id -> [threading.Event, approved]
    stream = [None]  # the answer being streamed, where approval requests are written

    def confirm(name, args):
        """Agent mode in the browser: show the action with Approve/Deny buttons and wait for the click."""
        from distillkit.slurm_live import describe
        cid = uuid.uuid4().hex
        item = pending[cid] = [threading.Event(), False]
        try:
            stream[0].write(f'\n[[approve {cid} {json.dumps(describe(name, args))}]]\n')
            stream[0].flush()
            deadline = time.monotonic() + APPROVAL_WAIT
            while not item[0].wait(1):
                if stream[0].closed():  # nobody is left to click: free the conversation for the next page
                    raise ClientGone
                if time.monotonic() > deadline:
                    break
            return True if item[1] else 'the user did not approve this action'
        finally:
            del pending[cid]

    if approve_in_page and bot.slurm is not None:
        bot.slurm.confirm = confirm

    class Handler(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'

        def log_message(self, *args):
            pass

        unread = False  # a request was refused before its body was read

        def _send(self, code, body, ctype='application/json'):
            data = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(code)
            self.send_header('Content-Type', ctype)
            self.send_header('Content-Length', str(len(data)))
            self.send_header('X-Frame-Options', 'DENY')  # no other site may show the Approve button in a frame
            if self.close_connection:
                self.send_header('Connection', 'close')
            self.end_headers()
            self.wfile.write(data)
            if self.unread:
                self._drain()

        def _drain(self):
            """Throw away what the browser is still sending, for at most 2 seconds. Closing at once would reset the
            connection, and the browser would report a network error instead of the message just sent."""
            try:
                self.wfile.flush()
                self.connection.shutdown(socket.SHUT_WR)
                self.connection.settimeout(0.5)
                deadline = time.monotonic() + 2
                while time.monotonic() < deadline and self.connection.recv(1 << 20):
                    pass
            except OSError:
                pass

        def _body(self, limit):
            length = self.headers.get('Content-Length') or '0'
            if not length.isdigit() or int(length) > limit:
                self.close_connection = self.unread = True  # the body must not be taken for the next request
                raise ValueError(f'too large (limit {limit >> 20} MB)' if length.isdigit() else 'invalid Content-Length')
            return self.rfile.read(int(length))

        def _json(self, limit):
            req = json.loads(self._body(limit) or b'{}')
            if not isinstance(req, dict):
                raise ValueError('a JSON object is expected')
            return req

        def _refused(self):
            if same_site(self.headers.get('Host'), self.headers.get('Origin'), own_hosts):
                return False
            self.close_connection = self.unread = True
            self._send(403, {'error': 'this page only answers requests from itself'})
            return True

        def do_GET(self):
            if self._refused():
                return
            if self.path == '/':
                self._send(200, PAGE.encode(), 'text/html; charset=utf-8')
            elif self.path == '/api/docs':
                self._send(200, {'documents': [{'file': f, 'excerpts': n} for f, n in user_documents(bot)],
                                 'builtin': bot.builtin, 'model': bot.model})
            else:
                self._send(404, {'error': 'not found'})

        def do_POST(self):
            self.close_connection = getattr(self, 'close_connection', False)
            if self._refused():
                return
            streaming = False
            try:
                if self.path == '/api/upload':
                    from urllib.parse import unquote
                    data = self._body(MAX_UPLOAD)
                    with lock:
                        name, n = save_upload(bot, unquote(self.headers.get('X-Filename', 'document')), data)
                    self._send(200, {'file': name, 'excerpts': n})
                elif self.path == '/api/approve':  # no lock: the question that asked is holding it
                    req = self._json(1 << 20)
                    item = pending.get(req.get('id'))
                    if item is None:
                        self._send(404, {'error': 'no such pending action'})
                        return
                    item[1] = req.get('approve') is True
                    item[0].set()
                    self._send(200, {'ok': True})
                elif self.path == '/api/reset':
                    with lock:
                        bot.reset()
                    self._send(200, {'ok': True})
                elif self.path == '/api/ask':
                    question = str(self._json(1 << 20).get('question') or '').strip()
                    if not question:
                        self._send(400, {'error': 'empty question'})
                        return
                    self.send_response(200)
                    self.send_header('Content-Type', 'text/plain; charset=utf-8')
                    self.send_header('Transfer-Encoding', 'chunked')
                    self.end_headers()
                    streaming = True
                    out = _Stream(self.wfile, getattr(self, 'connection', None))
                    with lock:
                        stream[0] = out
                        bot.safe_ask(question, out)
                    self.wfile.write(b'0\r\n\r\n')
                else:
                    self._send(404, {'error': 'not found'})
            except (ClientGone, ConnectionError):  # the page was closed or reloaded
                self.close_connection = True
            except Exception as e:  # without an answer the page would wait forever
                if not isinstance(e, ValueError):
                    traceback.print_exc()
                if streaming:
                    out.write(f'\n[hpc-assistant] error: {type(e).__name__}: {e}\n')
                    self.wfile.write(b'0\r\n\r\n')
                else:
                    self._send(400 if isinstance(e, ValueError) else 500, {'error': str(e) or type(e).__name__})

    return Handler


APPROVAL_WAIT = 600  # seconds an action waits for a click before it counts as not approved


def serve(bot, host='127.0.0.1', port=8765, approve_in_page=False):
    try:
        server = ThreadingHTTPServer((host, port), make_handler(bot, approve_in_page, LOOPBACK | {host.lower()}))
    except OSError as e:  # most often another program (or an earlier clusterpilot --web) already uses the port
        raise SystemExit(f'[hpc-assistant] cannot open the web page on port {port} ({e.strerror}): '
                         f'stop the other program, or choose another port with --port')
    print(f'[hpc-assistant] web page on http://{host}:{port} (Ctrl+C to stop)')
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


PAGE = r'''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>ClusterPilot</title>
<style>
:root { --bg: #f7f7f5; --panel: #ffffff; --text: #1d1d1b; --muted: #6b6b66; --line: #e3e2dc; --accent: #2457c5;
        --accent-soft: #e8eefb; --code: #f1f0ec; --user: #eef1f6; --on-accent: #ffffff; }
@media (prefers-color-scheme: dark) {
  :root { --bg: #161615; --panel: #1f1f1d; --text: #ecebe6; --muted: #9b9a93; --line: #34332f; --accent: #7aa2ff;
          --accent-soft: #23304d; --code: #2a2a27; --user: #262a32; --on-accent: #0f1626; }
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--bg); color: var(--text); font: 15px/1.55 system-ui, -apple-system, "Segoe UI", sans-serif; }
.app { max-width: 920px; margin: 0 auto; padding: 20px 16px 120px; }
header { display: flex; flex-wrap: wrap; align-items: baseline; justify-content: space-between; gap: 4px 12px; margin-bottom: 16px; }
h1 { font-size: 20px; margin: 0; letter-spacing: -0.01em; white-space: nowrap; }
.meta { color: var(--muted); font-size: 13px; }
.docs { background: var(--panel); border: 1px solid var(--line); border-radius: 12px; padding: 14px; margin-bottom: 18px; }
.drop { border: 1.5px dashed var(--line); border-radius: 10px; padding: 16px; text-align: center; color: var(--muted);
        cursor: pointer; transition: border-color .15s, background .15s; }
.drop.over { border-color: var(--accent); background: var(--accent-soft); color: var(--text); }
.drop strong { color: var(--text); }
.files { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 10px; }
.chip { font-size: 12.5px; background: var(--code); border-radius: 999px; padding: 3px 10px; }
.chip.busy { color: var(--muted); }
.chip.err { background: #fde8e8; color: #9b1c1c; }
.chat { display: flex; flex-direction: column; gap: 14px; }
.msg { padding: 12px 14px; border-radius: 12px; overflow-wrap: anywhere; }
.msg.user { background: var(--user); align-self: flex-end; max-width: 85%; white-space: pre-wrap; }
.msg.bot { background: var(--panel); border: 1px solid var(--line); }
.msg.bot pre { background: var(--code); padding: 10px 12px; border-radius: 8px; overflow-x: auto; font-size: 13px; }
.msg.bot code { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 13px; }
.msg.bot :not(pre) > code { background: var(--code); padding: 1px 5px; border-radius: 4px; }
.msg.bot h3, .msg.bot h4 { margin: 12px 0 6px; font-size: 15px; }
.msg.bot p { margin: 6px 0; }
.msg.bot ul { margin: 6px 0; padding-left: 20px; }
.msg.bot blockquote { margin: 8px 0; padding: 6px 12px; border-left: 3px solid var(--accent); background: var(--accent-soft); border-radius: 0 8px 8px 0; }
.sources { margin-top: 10px; padding-top: 8px; border-top: 1px solid var(--line); font-size: 12.5px; color: var(--muted); }
.sources a { color: var(--accent); text-decoration: none; }
.tool { font: 12.5px ui-monospace, SFMono-Regular, Menlo, monospace; color: var(--muted); margin: 4px 0; }
.approve { border: 1px solid var(--accent); background: var(--accent-soft); border-radius: 10px; padding: 10px 12px; margin: 8px 0; }
.approve pre { margin: 6px 0; background: transparent; padding: 0; white-space: pre-wrap; }
.approve button { padding: 6px 14px; margin-right: 6px; }
.empty { color: var(--muted); text-align: center; padding: 30px 10px; }
form { position: fixed; left: 0; right: 0; bottom: 0; background: linear-gradient(transparent, var(--bg) 30%); padding: 20px 16px 16px; }
.bar { max-width: 920px; margin: 0 auto; display: flex; gap: 8px; align-items: flex-end; }
.bar button { height: 48px; }  /* the buttons keep their size while the question box grows */
textarea { flex: 1; resize: none; min-height: 48px; max-height: 45vh; overflow-y: auto; padding: 12px 14px; border-radius: 12px;
           border: 1px solid var(--line); background: var(--panel); color: var(--text); font: inherit; }
textarea:focus { outline: 2px solid var(--accent); outline-offset: -1px; }
button { border: 0; border-radius: 12px; padding: 0 18px; font: inherit; font-weight: 600; cursor: pointer;
         background: var(--accent); color: var(--on-accent); }
button.ghost { background: transparent; color: var(--muted); border: 1px solid var(--line); font-weight: 500; }
button:disabled { opacity: .5; cursor: default; }
</style>
</head>
<body>
<div class="app">
  <header>
    <h1>ClusterPilot</h1>
    <span class="meta" id="meta">Runs locally</span>
  </header>
  <section class="docs">
    <div class="drop" id="drop" tabindex="0" role="button" aria-label="Add documents">
      <strong>Drop your cluster docs here</strong> or click to choose · PDF (scans too), Markdown, HTML, text
      <input type="file" id="file" multiple accept=".pdf,.md,.markdown,.txt,.text,.html,.htm,.rst" hidden>
    </div>
    <div class="files" id="files"></div>
  </section>
  <div class="chat" id="chat"><div class="empty" id="empty">Ask about Slurm, GPUs, modules, storage or your own cluster's documents.</div></div>
</div>
<form id="form">
  <div class="bar">
    <button type="button" class="ghost" id="reset" title="Start a new conversation">New</button>
    <textarea id="q" rows="1" placeholder="e.g. How do I request 2 GPUs for 4 hours?"></textarea>
    <button id="send">Ask</button>
  </div>
</form>
<script>
const $ = id => document.getElementById(id);
const excerpts = n => n + (n === 1 ? ' excerpt' : ' excerpts');
const esc = s => s.replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
function inline(s) {
  return esc(s).replace(/`([^`]+)`/g, '<code>$1</code>').replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>')
               .replace(/(^|[^*\w])\*([^*\s][^*]*?)\*(?!\w)/g, '$1<em>$2</em>');
}
function render(md) {
  const out = []; let list = false;
  const parts = md.split(/```[^\n]*\n?/);
  parts.forEach((part, i) => {
    if (i % 2) { out.push('<pre><code>' + esc(part.replace(/\n$/, '')) + '</code></pre>'); return; }
    for (const line of part.split('\n')) {
      const ap = line.match(/^\[\[approve (\w+) (.*)\]\]$/), tool = line.match(/^\[(\w+ \{.*\}|searched: .*)\]$/);
      if (ap) { try { out.push(approval(ap[1], JSON.parse(ap[2]))); continue; } catch { /* not the app's own line */ } }
      if (tool) { out.push('<div class="tool">⚙ ' + esc(tool[1]) + '</div>'); continue; }
      const h = line.match(/^#{1,4}\s+(.*)/), li = line.match(/^\s*[-*]\s+(.*)/), q = line.match(/^\s*>\s?(.*)/);
      if (li) { if (!list) { out.push('<ul>'); list = true; } out.push('<li>' + inline(li[1]) + '</li>'); continue; }
      if (list) { out.push('</ul>'); list = false; }
      if (h) out.push('<h4>' + inline(h[1]) + '</h4>');
      else if (q) out.push('<blockquote>' + inline(q[1]) + '</blockquote>');
      else if (/^\s*-{3,}\s*$/.test(line)) continue;
      else if (line.trim()) out.push('<p>' + inline(line) + '</p>');
    }
    if (list) { out.push('</ul>'); list = false; }
  });
  return out.join('');
}
const decided = {};  // approval id -> true/false once clicked
function approval(id, text) {
  const state = id in decided ? `<strong>${decided[id] ? 'Approved' : 'Denied'}</strong>`
    : `<button type="button" data-approve="${id}" data-ok="1">Approve</button><button type="button" class="ghost" data-approve="${id}" data-ok="0">Deny</button>`;
  return `<div class="approve">The assistant wants to <pre>${esc(text)}</pre>${state}</div>`;
}
$('chat').addEventListener('click', async e => {
  const b = e.target.closest('button[data-approve]'); if (!b) return;
  const id = b.dataset.approve, ok = b.dataset.ok === '1';
  decided[id] = ok; b.parentElement.innerHTML = `The assistant wants to <pre>${esc(b.parentElement.querySelector('pre').textContent)}</pre><strong>${ok ? 'Approved' : 'Denied'}</strong>`;
  const sent = await fetch('/api/approve', {method: 'POST', body: JSON.stringify({id, approve: ok})}).then(r => r.ok, () => false);
  if (!sent) bubble('bot', '<p>This request is no longer open, so the click had no effect. Check your queue before you ask again.</p>');
});
function bubble(cls, html) {
  $('empty')?.remove();
  const d = document.createElement('div'); d.className = 'msg ' + cls; d.innerHTML = html;
  $('chat').appendChild(d); d.scrollIntoView({block: 'end'}); return d;
}
function showAnswer(el, text) {
  const i = text.indexOf('\n\nSources:\n');
  let body = i < 0 ? text : text.slice(0, i), src = i < 0 ? '' : text.slice(i + 11);
  let html = render(body);
  if (src.trim()) {
    const items = src.trim().split('\n').map(l => l.replace(/^- /, '')).map(l => {
      const k = l.endsWith(')') ? l.lastIndexOf(' (') : -1;  // "url (title)"; file names may contain spaces
      const url = k < 0 ? l : l.slice(0, k), title = k < 0 ? url : l.slice(k + 2, -1);
      return /^https?:/.test(url) ? `<a href="${esc(url)}" target="_blank" rel="noopener">${esc(title)}</a>`
                                  : esc(url.replace('#page=', ', page '));  // own files: the name is the title
    });
    html += '<div class="sources">Sources: ' + items.join(' · ') + '</div>';
  }
  el.innerHTML = html;
}
async function ask(q) {
  bubble('user', esc(q));
  const el = bubble('bot', '<span class="meta">Searching the docs and thinking…</span>');
  $('send').disabled = true;
  try {
    const r = await fetch('/api/ask', {method: 'POST', body: JSON.stringify({question: q})});
    if (!r.ok) throw new Error((await r.json()).error);
    const reader = r.body.getReader(), dec = new TextDecoder(); let text = '';
    for (;;) { const {value, done} = await reader.read(); if (done) break; text += dec.decode(value, {stream: true}); showAnswer(el, text); }
  } catch (e) {  // keep the part of the answer that arrived
    const p = document.createElement('p'); p.textContent = `The answer stopped: ${e.message}. Is clusterpilot still running?`;
    if (el.querySelector('.meta')) el.innerHTML = ''; el.appendChild(p);
  }
  $('send').disabled = false; $('q').focus();
}
const chips = {};  // one chip per indexed document
function indexed(chip, file, n) {
  if (chips[file] && chips[file] !== chip) chips[file].remove();
  chips[file] = chip; chip.className = 'chip'; chip.textContent = `${file} · ${excerpts(n)}`;
}
async function upload(file) {
  const chip = document.createElement('span'); chip.className = 'chip busy'; chip.textContent = file.name + ' · indexing…';
  $('files').appendChild(chip);
  try {
    const r = await fetch('/api/upload', {method: 'POST', headers: {'X-Filename': encodeURIComponent(file.name)}, body: file});
    const j = await r.json();
    if (!r.ok) throw new Error(j.error);
    indexed(chip, j.file, j.excerpts);
  } catch (e) { chip.className = 'chip err'; chip.textContent = `${file.name}: ${e.message}`; }
}
async function loadDocs() {
  const j = await (await fetch('/api/docs')).json();
  $('meta').textContent = `Runs locally · model ${j.model}` + (j.builtin ? ' · built-in HPC docs on' : ' · no built-in docs index');
  for (const d of j.documents) { const c = document.createElement('span'); $('files').appendChild(c); indexed(c, d.file, d.excerpts); }
}
$('drop').onclick = () => $('file').click();
$('drop').onkeydown = e => { if (e.key === 'Enter' || e.key === ' ') $('file').click(); };
$('file').onchange = async e => { for (const f of e.target.files) await upload(f); e.target.value = ''; };
['dragenter', 'dragover'].forEach(t => $('drop').addEventListener(t, e => { e.preventDefault(); $('drop').classList.add('over'); }));
['dragleave', 'drop'].forEach(t => $('drop').addEventListener(t, e => { e.preventDefault(); $('drop').classList.remove('over'); }));
$('drop').addEventListener('drop', async e => { for (const f of e.dataTransfer.files) await upload(f); });
$('form').onsubmit = e => {  // Enter while an answer is streaming must not queue another question
  e.preventDefault(); const q = $('q').value.trim(); if (q && !$('send').disabled) { $('q').value = ''; grow(); ask(q); } };
// the question box grows with what is typed or pasted (up to 45% of the window, then it scrolls): with one fixed
// row, a pasted job script showed only its first line (demo recording, Oct 29)
const grow = () => { const q = $('q'); q.style.height = 'auto'; q.style.height = q.scrollHeight + 2 + 'px'; };
$('q').addEventListener('input', grow);
$('q').onkeydown = e => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); $('form').requestSubmit(); } };
$('reset').onclick = async () => { await fetch('/api/reset', {method: 'POST'}); $('chat').innerHTML = '<div class="empty" id="empty">New conversation.</div>'; };
loadDocs();
</script>
</body>
</html>
'''
