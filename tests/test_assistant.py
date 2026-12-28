"""hpc-assistant: built-in retrieval must give the student the exact prompts it was evaluated with."""
import importlib.util
import io
import json
import re
import socket
import sqlite3

import pytest
import subprocess
from io import StringIO
from pathlib import Path

from distillkit import assistant

ROOT = Path(__file__).resolve().parents[1]


def _index(path, rows, site_col):
    db = sqlite3.connect(path)
    db.execute(f'CREATE TABLE chunks (id INTEGER PRIMARY KEY, url TEXT, {site_col} TEXT, title TEXT, text TEXT, retrieved_at TEXT)')
    db.execute("CREATE VIRTUAL TABLE search USING fts5(title, text, content='chunks', content_rowid='id')")
    for i, (url, site, text) in enumerate(rows, 1):
        db.execute(f'INSERT INTO chunks (id, url, {site_col}, title, text, retrieved_at) VALUES (?,?,?,?,?,?)',
                   (i, url, site, 'T', text, '2026-10-13'))
        db.execute('INSERT INTO search (rowid, title, text) VALUES (?,?,?)', (i, 'T', text))
    db.commit()
    db.close()


def _indexes(tmp_path):
    _index(tmp_path / 'documents.sqlite', [
        ('https://docs.lumi/gpu', 'LUMI', 'Request GPUs on LUMI with --gpus-per-node in the standard-g partition.'),
        ('https://slurm/sbatch', 'Slurm', 'sbatch submits a batch script; use --time to set the wall clock limit.'),
        ('https://cineca/leo', 'CINECA', 'Leonardo booster partition boost_usr_prod has four A100 GPUs per node.')], 'site')
    _index(tmp_path / 'factory_docs.sqlite', [
        ('https://jsc/juwels', 'JUPITER AI Factory', 'On JUWELS Booster request GPUs with --gres=gpu:4 per node.')],
        'factories')
    return tmp_path


def test_retrieval_matches_eval_retriever(tmp_path):
    spec = importlib.util.spec_from_file_location('rag65_retrieve', ROOT / 'research/rag65/retrieve.py')
    ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref)
    idx = _indexes(tmp_path)
    p, f = idx / 'documents.sqlite', idx / 'factory_docs.sqlite'
    for q in ['How do I request GPUs on LUMI?', 'Set a time limit with sbatch', 'GPUs per node on Leonardo booster?',
              'How many GPUs per node on JUWELS?', 'the and for']:
        assert assistant.retrieve(q, p, f) == ref.retrieve(q, p, f)
        assert assistant.with_context(q, assistant.retrieve(q, p, f)) == ref.with_context(q, ref.retrieve(q, p, f))
    assert assistant.FACTORY_SITES == ref.FACTORY_SITES and assistant.STOP == ref.STOP


def test_improved_retriever_matches_eval_retriever(tmp_path, monkeypatch):
    monkeypatch.setenv('RAG_VARIANT', 'b')
    spec = importlib.util.spec_from_file_location('rag65_retrieve_b', ROOT / 'research/rag65/retrieve.py')
    ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref)
    idx = _indexes(tmp_path)
    p, f = idx / 'documents.sqlite', idx / 'factory_docs.sqlite'
    for q in ['How do I request GPUs on LUMI?', 'Set a time limit with sbatch', 'GPUs per node on Leonardo booster?',
              'How many GPUs per node on JUWELS?', 'How do I cancel a pending array job?', 'the and for']:
        assert assistant.retrieve(q, p, f, variant='b') == ref.retrieve(q, p, f)
    for name in ['VARIANT_K', 'VARIANT_GENERIC', 'VARIANT_BUDGET', 'VARIANT_DUP', 'COMMANDS', 'INTENT']:
        assert getattr(assistant, name) == getattr(ref, name), name


def test_relevance_header_matches_eval_variant_e(tmp_path, monkeypatch):
    monkeypatch.setenv('RAG_VARIANT', 'e')
    spec = importlib.util.spec_from_file_location('rag65_retrieve_e', ROOT / 'research/rag65/retrieve.py')
    ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref)
    idx = _indexes(tmp_path)
    p, f = idx / 'documents.sqlite', idx / 'factory_docs.sqlite'
    for q in ['How do I request GPUs on LUMI?', 'How do I cancel a pending array job?', 'the and for']:
        docs = assistant.retrieve(q, p, f, variant='e')
        assert docs == assistant.retrieve(q, p, f, variant='b') == ref.retrieve(q, p, f)
        assert assistant.with_context(q, docs, relevance=True) == ref.with_context(q, ref.retrieve(q, p, f))


def _general_index(idx):
    _index(idx / 'general_docs.sqlite', [
        ('https://docs.nvidia/nsight', 'NVIDIA', 'Profile a CUDA kernel with Nsight Compute: ncu --set full ./app.'),
        ('https://openmp/offload', 'OpenMP', 'OpenMP target offload moves loops to the GPU with omp target teams.')], 'site')


def test_general_retrievers_match_eval_retriever(tmp_path, monkeypatch):
    idx = _indexes(tmp_path)
    _general_index(idx)
    p, f = idx / 'documents.sqlite', idx / 'factory_docs.sqlite'
    qs = ['How do I profile a CUDA kernel with Nsight?', 'How do I cancel a pending Slurm array job?',
          'GPU offload with OpenMP on LUMI?', 'How do I request GPUs on LUMI?', 'the and for']
    for v in ['c', 'd', 'f']:
        monkeypatch.setenv('RAG_VARIANT', v)
        spec = importlib.util.spec_from_file_location('rag65_retrieve_' + v, ROOT / 'research/rag65/retrieve.py')
        ref = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ref)
        for q in qs:
            assert assistant.retrieve(q, p, f, variant=v) == ref.retrieve(q, p, f), (v, q)
    assert assistant.VARIANT_GENERAL == ref.VARIANT_GENERAL
    # d adds general excerpts only to questions that do not name Slurm, a Slurm command or LUMI/CINECA
    assert any('nvidia' in d['url'] for d in assistant.retrieve(qs[0], p, f, variant='d'))
    assert not any(d['url'].startswith(('https://docs.nvidia', 'https://openmp'))
                   for d in assistant.retrieve(qs[2], p, f, variant='d'))


def test_retriever_d_uses_general_index_and_falls_back_without_it(tmp_path):
    idx = _indexes(tmp_path)
    q = 'How do I profile a CUDA kernel with Nsight?'
    assert assistant.Assistant(idx, retriever='d').retriever == 'b'  # no general index yet
    _general_index(idx)
    bot = assistant.Assistant(idx, retriever='d')
    assert bot.retriever == 'd' and bot.search(q) == assistant.retrieve(q, idx / 'documents.sqlite',
                                                                         idx / 'factory_docs.sqlite', variant='d')


def test_retriever_f_is_the_default_with_a_general_index_and_falls_back_to_e(tmp_path):
    idx = _indexes(tmp_path)
    p, f = idx / 'documents.sqlite', idx / 'factory_docs.sqlite'
    q = 'How do I profile a CUDA kernel with Nsight?'
    assert assistant.Assistant(idx, retriever='f').retriever == 'e'  # no general index yet
    assert assistant.Assistant(idx).retriever == 'e'
    _general_index(idx)
    bot = assistant.Assistant(idx)
    assert bot.retriever == 'f' and bot.search(q) == assistant.retrieve(q, p, f, variant='d')
    assert bot.prompt(q)[0] == assistant.with_context(q, bot.search(q), relevance=True)
    assert assistant.Assistant(idx, retriever='e').retriever == 'e'  # an explicit choice is kept
    assert assistant.Assistant(idx, retriever='b').retriever == 'b'


def test_improved_retriever_is_default_and_asks_ollama_for_16k_context(tmp_path, monkeypatch):
    idx = _indexes(tmp_path)
    p, f = idx / 'documents.sqlite', idx / 'factory_docs.sqlite'
    q = 'How do I request GPUs on LUMI?'
    bot = assistant.Assistant(idx)
    assert bot.retriever == 'e' and bot.search(q) == assistant.retrieve(q, p, f, variant='b')
    assert bot.prompt(q)[0].startswith(q + assistant.RELEVANCE_HEADER)
    assert assistant.Assistant(idx, retriever='b').prompt(q)[0] == assistant.with_context(q, bot.search(q))
    sent = []

    class Resp:  # stands in for urlopen's response: one Ollama chat chunk
        def __enter__(self):
            return iter([json.dumps({'message': {'content': 'ok'}}).encode()])

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(assistant.urllib.request, 'urlopen', lambda req, timeout: sent.append(json.loads(req.data)) or Resp())
    assistant.Assistant(idx).ask(q, StringIO())
    assistant.Assistant(idx, retriever='classic').ask(q, StringIO())
    assert sent[0]['options'] == {'temperature': 0, 'num_ctx': 16384} and sent[1]['options'] == {'temperature': 0}


def test_system_prompt_matches_training_config():
    cfg = json.loads((ROOT / 'configs/rag65v4_seed42.json').read_text())
    assert assistant.SYSTEM_PROMPT == cfg['student']['system_prompt']


def test_missing_index_answers_closed_book(tmp_path):
    bot = assistant.Assistant(tmp_path / 'none')
    assert not bot.builtin
    assert bot.prompt('How do I request GPUs on LUMI?') == ('How do I request GPUs on LUMI?', [])


def test_ask_streams_answer_with_sources(tmp_path, monkeypatch):
    seen = {}

    def fake_stream(self, messages):  # the conftest blocks sockets, so the model server is stubbed
        seen['messages'] = [dict(m) for m in messages]  # as sent (the conversation keeps only the question)
        yield from ['Use ', '--gpus-per-node.']

    monkeypatch.setattr(assistant.Assistant, '_stream', fake_stream)
    bot = assistant.Assistant(_indexes(tmp_path), retriever='classic')
    out = StringIO()
    answer, sources = bot.ask('How do I request GPUs on LUMI?', out)
    assert answer == 'Use --gpus-per-node.' and sources == ['https://docs.lumi/gpu']
    assert seen['messages'][0] == {'role': 'system', 'content': assistant.SYSTEM_PROMPT}
    assert '<quoted_source>' in seen['messages'][1]['content'] and 'standard-g' in seen['messages'][1]['content']
    assert 'Sources:\n- https://docs.lumi/gpu' in out.getvalue()
    assert bot.history[1] == {'role': 'user', 'content': 'How do I request GPUs on LUMI?'}


def test_user_manual_is_indexed_searched_first_and_replaced_on_readd(tmp_path):
    idx = _indexes(tmp_path)
    manual = tmp_path / 'mycluster.md'
    manual.write_text('# MyCluster\n\nSubmit GPU jobs to the partition gpu-long with --gres=gpu:a100:2 and a '
                      'maximum wall time of 48 hours on MyCluster.\n\nUnrelated paragraph about the cafeteria menu, '
                      'which lists soups and salads every weekday for staff.')
    bot = assistant.Assistant(idx)
    assert bot.add(manual) == 1  # short paragraphs pack into one excerpt
    docs = bot.search('Which partition for GPU jobs on MyCluster, and how do I set the time with sbatch?')
    assert docs[0]['url'] == 'mycluster.md' and docs[0]['site'] == 'Your documents'
    assert len(docs) == 2 and docs[1]['url'] == 'https://slurm/sbatch'  # built-in fills the rest
    manual.write_text('MyCluster moved GPU jobs to the partition gpu-new; use --gres=gpu:h100:1 from now on please.')
    assert bot.add(manual) == 1
    texts = [d['text'] for d in bot.search('partition GPU MyCluster')]
    assert any('gpu-new' in t for t in texts) and not any('gpu-long' in t for t in texts)


def test_html_manual_drops_markup_and_scripts(tmp_path):
    page = tmp_path / 'guide.html'
    page.write_text('<html><script>var x = "secret";</script><body><h1>Guide</h1><p>' + 'Use sbatch to submit jobs. ' * 5 +
                    '</p></body></html>')
    [(loc, text)] = assistant.read_document(page)
    assert loc == 'guide.html' and 'sbatch' in text and 'secret' not in text and '<p>' not in text


def test_model_can_call_search_docs_tool_and_chat_keeps_history(tmp_path, monkeypatch):
    calls = []

    def fake_stream(self, messages):
        calls.append([dict(m) for m in messages])
        if len(calls) == 1:
            yield {'tool_calls': [{'name': 'search_docs', 'arguments': '{"query": "JUWELS GPUs per node"}'}]}
        else:
            yield 'Four GPUs per node.'

    monkeypatch.setattr(assistant.Assistant, '_stream', fake_stream)
    bot = assistant.Assistant(_indexes(tmp_path))
    out = StringIO()
    answer, sources = bot.ask('And what about the other system I mentioned?', out)
    assert answer == 'Four GPUs per node.'
    assert calls[1][-1]['role'] == 'tool' and 'gres=gpu:4' in calls[1][-1]['content']
    assert 'https://jsc/juwels' in sources and '[searched: JUWELS GPUs per node]' in out.getvalue()
    bot.ask('Thanks, and on LUMI?', StringIO())
    roles = [m['role'] for m in calls[-1]]
    assert roles[:2] == ['system', 'user'] and roles.count('user') == 2  # earlier turn kept in the chat


def test_generic_question_falls_back_to_any_site(tmp_path):
    bot = assistant.Assistant(_indexes(tmp_path), retriever='classic')
    # Routed to the generic Slurm docs, which have nothing on Leonardo's booster: the fallback finds it anyway.
    docs = bot.search('What does the booster partition boost_usr_prod offer?')
    assert docs and docs[0]['url'] == 'https://cineca/leo'
    # A routed search that already fills k slots is left exactly as in training and evaluation.
    p, f = tmp_path / 'documents.sqlite', tmp_path / 'factory_docs.sqlite'
    q = 'Set a time limit with sbatch'
    assert bot.search(q, k=1) == assistant.retrieve(q, p, f, 1)


def test_setup_explains_missing_ollama(tmp_path, monkeypatch):
    monkeypatch.setattr(assistant.shutil, 'which', lambda name: None)
    try:
        assistant.setup(tmp_path)
    except SystemExit as e:
        assert 'ollama.com' in str(e)
    else:
        raise AssertionError('setup must stop when Ollama is missing')


def test_scanned_pdf_page_without_ocr_tools_is_skipped(tmp_path, monkeypatch):
    monkeypatch.setattr(assistant.shutil, 'which', lambda name: None)
    assert assistant._ocr_page(tmp_path / 'scan.pdf', 1) == ''


def test_web_upload_names_are_safe_and_indexed(tmp_path):
    from distillkit import assistant_web as web
    assert web.safe_name('../../etc/passwd.md') == 'passwd.md'
    assert web.safe_name('C:\\Users\\me\\Cluster Guide (v2).pdf') == 'Cluster Guide _v2_.pdf'
    for bad in ['script.sh', 'archive.tar.gz', 'noext']:
        try:
            web.safe_name(bad)
        except ValueError:
            continue
        raise AssertionError(f'{bad} must be rejected')
    bot = assistant.Assistant(_indexes(tmp_path))
    text = ('# MyCluster\n\nSubmit GPU jobs to the partition gpu-long with --gres=gpu:a100:2 and a maximum wall time of '
            '48 hours on MyCluster.').encode()
    name, n = web.save_upload(bot, '../guide.md', text)
    assert name == 'guide.md' and n == 1 and (tmp_path / 'uploads' / 'guide.md').read_bytes() == text
    assert web.user_documents(bot) == [('guide.md', 1)]
    assert bot.search('GPU partition on MyCluster')[0]['url'] == 'guide.md'


def test_web_failed_question_leaves_history_clean(tmp_path, monkeypatch):
    from distillkit import assistant_web as web

    def down(self, messages):
        raise OSError('connection refused')
        yield  # pragma: no cover

    monkeypatch.setattr(assistant.Assistant, '_stream', down)
    bot = assistant.Assistant(_indexes(tmp_path))
    handler = web.make_handler(bot)

    class Fake(handler):
        def __init__(self, body):
            from io import BytesIO
            self.path, self.rfile, self.wfile = '/api/ask', BytesIO(body), BytesIO()
            self.headers = {'Content-Length': str(len(body))}
            self.request_version, self.requestline, self.command = 'HTTP/1.1', 'POST /api/ask HTTP/1.1', 'POST'

    req = Fake(b'{"question": "How do I request GPUs on LUMI?"}')
    req.do_POST()
    assert b'cannot reach the model server' in req.wfile.getvalue() and b'start Ollama' in req.wfile.getvalue()
    assert [m['role'] for m in bot.history] == ['system']


def test_setup_installs_then_updates_only_for_a_new_release(tmp_path, monkeypatch):
    monkeypatch.setattr(assistant.shutil, 'which', lambda name: '/usr/bin/ollama')
    models, created, fetched = [''], [], []

    def run(cmd, **kw):
        if cmd[:2] == ['ollama', 'create']:
            created.append((cmd[2], (kw['cwd'] / assistant.GGUF_FILE).read_text()))
            models[0] = cmd[2] + ':latest  abc  2.5 GB  now\n'
        return subprocess.CompletedProcess(cmd, 0, 'NAME ID SIZE MODIFIED\n' + models[0], '')

    def download(url, dest):
        if dest.suffix != '.sqlite':  # the docs index is fetched once, on the first setup
            fetched.append(dest.name)
        else:
            assert url == assistant.HF_INDEX + dest.name
        dest.write_text(release[0])
    release = ['g1:m1']
    monkeypatch.setattr(assistant.subprocess, 'run', run)
    monkeypatch.setattr(assistant, '_download', download)
    monkeypatch.setattr(assistant, '_release_id', lambda gguf=None: release[0])
    monkeypatch.setattr(assistant, '_file_ids', lambda url: {})  # index side: offline
    assistant.setup(tmp_path, 'cp')
    assert created == [('cp', 'g1:m1')] and sorted(fetched) == sorted([assistant.GGUF_FILE, 'Modelfile'])
    assistant.setup(tmp_path, 'cp')  # nothing new: nothing downloaded or created
    assert len(created) == 1 and len(fetched) == 2
    release[0] = 'g2:m2'
    assistant.setup(tmp_path, 'cp')  # a new release replaces the cached files and the Ollama model
    assert created[-1] == ('cp', 'g2:m2') and len(fetched) == 4
    release[0] = 'g2:m3'  # only the Modelfile changed: the GGUF is not downloaded again
    assistant.setup(tmp_path, 'cp')
    assert len(created) == 3 and fetched[-1] == 'Modelfile' and len(fetched) == 5
    monkeypatch.setattr(assistant, '_release_id', lambda gguf=None: None)
    assistant.setup(tmp_path, 'cp')  # offline: the installed model stays
    assert len(created) == 3


def test_notes_are_added_to_the_index_once_and_retrieved(tmp_path):
    spec = importlib.util.spec_from_file_location('add_notes', Path(__file__).resolve().parent.parent / 'scripts/add_notes_to_index.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    index = _indexes(tmp_path)
    notes = Path(__file__).resolve().parent.parent / 'data/clusterpilot_notes'
    for _ in range(2):  # running it again replaces the notes instead of adding copies
        assert mod.add_notes(index / 'documents.sqlite', notes) == len(list(notes.glob('*.md'))) >= 18
    docs = assistant.retrieve('requeue a job with a checkpoint before the time limit', index / 'documents.sqlite',
                              index / 'factory_docs.sqlite', variant='e')
    assert docs[0]['url'].endswith('notes/requeue_checkpoint.md') and 'B:USR1' in docs[0]['text']
    for question, note in [
            ('My MPI program hangs when the messages get large', 'mpi_deadlock'),
            ('every MPI process prints rank 0 of 1', 'mpi_startup_errors'),
            ('segfault when I pass a device pointer to MPI_Send', 'gpu_aware_mpi'),
            ('CUDA out of memory after some steps', 'out_of_memory'),
            ('GPU utilisation is only 20 percent, why', 'low_gpu_utilisation'),
            ('OpenMP threads all run on the same core', 'openmp_mpi_pinning')]:
        docs = assistant.retrieve(question, index / 'documents.sqlite', index / 'factory_docs.sqlite', variant='e')
        assert any(d['url'].endswith(f'notes/{note}.md') for d in docs), question


def test_notes_are_short_and_leave_out_the_held_out_test_sources():
    for f in (Path(__file__).resolve().parent.parent / 'data/clusterpilot_notes').glob('*.md'):
        text = f.read_text(encoding='utf-8')
        assert text.startswith('# ') and len(text) < 3500, f.name
        assert not re.search(r'open-mpi\.org|open-mpi/ompi|cuda-samples|scicomp\.aalto|aaltoscicomp', text, re.I), f.name


def test_a_looping_answer_is_stopped(tmp_path, monkeypatch):
    bot = assistant.Assistant(tmp_path, docs=False)
    produced = []

    def stream(messages):
        yield 'Options:\n--requeue : Allow requeue.\n'
        for _ in range(500):  # the model repeats two lines until something stops it
            produced.append(1)
            yield '--no-requeue : Do not requeue.\n--no-kill : Do not kill.\n'
    monkeypatch.setattr(bot, '_stream', stream)
    out = StringIO()
    answer, _ = bot.ask('list every sbatch option', out=out)
    assert 'started repeating' in answer and len(produced) < 20
    assert not assistant.Assistant.repeating('#SBATCH --nodes=1\n#SBATCH --ntasks=4\n#SBATCH --time=01:00:00\n' * 2)
    assert not assistant.Assistant.repeating('srun --exact -n 1 ./step &\n' * 5 + 'wait\n')  # a real script


def test_agent_mode_asks_without_excerpts_first(tmp_path, monkeypatch):
    from distillkit.slurm_live import SlurmLive

    def runner(argv, stdin=None):
        return 0, '', ''  # an empty queue
    bot = assistant.Assistant(_indexes(tmp_path), slurm=SlurmLive(runner=runner))
    sent = []

    def stream(messages):  # live question: a tool call, then the final answer
        sent.append(messages[-1]['content'] if messages[-1]['role'] == 'user' else messages[-1]['role'])
        if messages[-1]['role'] == 'user':
            yield {'tool_calls': [{'name': 'list_queue', 'arguments': {}}]}
        else:
            yield 'You have no jobs in the queue.'
    monkeypatch.setattr(bot, '_stream', stream)
    answer, sources = bot.ask('Show my jobs in the queue on Leonardo', out=StringIO())
    assert sent == ['Show my jobs in the queue on Leonardo', 'tool'] and sources == []  # one request, no excerpts
    assert answer == 'You have no jobs in the queue.'

    bot.reset()
    sent.clear()

    def stream2(messages):  # knowledge question: plain text, so it is asked again with the excerpts
        sent.append(messages[-1]['content'])
        yield 'Use --gpus-per-node in the standard-g partition. ' * 10
    monkeypatch.setattr(bot, '_stream', stream2)
    answer, sources = bot.ask('How do I request GPUs on LUMI?', out=StringIO())
    assert sent[0] == 'How do I request GPUs on LUMI?' and 'Quoted retrieval results' in sent[1]
    assert 'https://docs.lumi/gpu' in sources and bot.history[1]['content'] == 'How do I request GPUs on LUMI?'


def test_setup_refreshes_only_an_index_it_installed(tmp_path, monkeypatch):
    monkeypatch.setattr(assistant.shutil, 'which', lambda name: '/usr/bin/ollama')
    monkeypatch.setattr(assistant.subprocess, 'run', lambda cmd, **kw: subprocess.CompletedProcess(
        cmd, 0, 'NAME\ncp:latest x 2.5 GB now\n', ''))
    monkeypatch.setattr(assistant, '_release_id', lambda gguf=None: None)  # model side: offline, nothing to do
    ids, fetched = {'documents.sqlite': 'd1', 'factory_docs.sqlite': 'f1'}, []
    monkeypatch.setattr(assistant, '_file_ids', lambda url: dict(ids))

    def download(url, dest):
        fetched.append(dest.name)
        dest.write_text(ids[dest.name])
    monkeypatch.setattr(assistant, '_download', download)
    own = tmp_path / 'own'
    own.mkdir()
    (own / 'documents.sqlite').write_text('hand-built')
    (own / 'factory_docs.sqlite').write_text('hand-built')
    assistant.setup(tmp_path, 'cp')  # fresh install: both files
    assert sorted(fetched) == ['documents.sqlite', 'factory_docs.sqlite']
    assistant.setup(tmp_path, 'cp')  # unchanged: nothing
    assert len(fetched) == 2
    ids['documents.sqlite'] = 'd2'
    assistant.setup(tmp_path, 'cp')  # the published documents index changed: only that file
    assert fetched[2:] == ['documents.sqlite'] and (tmp_path / 'documents.sqlite').read_text() == 'd2'
    assistant.setup(own, 'cp')  # a hand-built index (no stamp) is never replaced
    assert len(fetched) == 3 and (own / 'documents.sqlite').read_text() == 'hand-built'


def test_download_replaces_an_existing_file_and_documents_read_as_utf8(tmp_path, monkeypatch):
    class Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False
    monkeypatch.setattr(assistant.urllib.request, 'urlopen', lambda url, timeout=0: Resp(b'new index'))
    dest = tmp_path / 'documents.sqlite'
    dest.write_text('old index')
    assistant._download('https://example/documents.sqlite', dest)  # an update: os.replace, not rename
    assert dest.read_text() == 'new index' and not (tmp_path / 'documents.sqlite.part').exists()
    doc = tmp_path / 'guide.md'
    doc.write_bytes('# Guide\n\nUse `--gpus-per-node` – not `--gpus` – on MyCluster → standard-g.'.encode())
    assert '– not `--gpus` – on MyCluster → standard-g' in assistant.read_document(doc)[0][1]  # explicit UTF-8


def test_long_chats_keep_plain_questions_and_drop_the_oldest_turns(tmp_path, monkeypatch):
    sent = []

    def stream(self, messages):
        sent.append(sum(len(m['content']) for m in messages))
        yield 'A' * 3000
    monkeypatch.setattr(assistant.Assistant, '_stream', stream)
    bot = assistant.Assistant(_indexes(tmp_path))
    for i in range(12):
        bot.ask(f'Question {i}: how do I request GPUs on LUMI with sbatch?', out=StringIO())
    assert bot.history[0]['role'] == 'system' and 'Quoted retrieval' not in str(bot.history)
    assert sum(len(m['content']) for m in bot.history[1:]) <= assistant.Assistant.HISTORY_CHARS + 3100
    assert bot.history[-2]['content'].startswith('Question 11') and max(sent) < 40000


def test_community_pages_only_for_their_community():
    page = {'url': 'https://docs.hpc.cineca.it/specific_users/specific_users.html', 'text': 'qos_fualowprio ...'}
    assert not assistant.community_ok(page, 'Which QOS should I use on Leonardo for a long job?')
    assert assistant.community_ok(page, 'I am a EUROfusion user: which QOS do I use on Leonardo?')
    assert assistant.community_ok({'url': 'https://docs.hpc.cineca.it/hpc/leonardo.html', 'text': ''}, 'QOS on Leonardo?')


def test_model_errors_become_messages_and_agent_mode_needs_slurm(tmp_path, monkeypatch):
    import urllib.error

    def missing(self, messages):
        raise urllib.error.HTTPError('http://127.0.0.1:11434/api/chat', 404, 'Not Found', {}, None)
        yield  # pragma: no cover
    monkeypatch.setattr(assistant.Assistant, '_stream', missing)
    bot = assistant.Assistant(_indexes(tmp_path), model='no-such-model')
    out = StringIO()
    assert bot.safe_ask('hi', out) is None and len(bot.history) == 1
    assert "the model 'no-such-model' is not available" in out.getvalue() and 'ollama list' in out.getvalue()
    monkeypatch.setattr(assistant.shutil, 'which', lambda name: None)
    try:
        assistant.main(['--agent', '--index', str(tmp_path), 'show my jobs'])
    except SystemExit as e:
        assert 'no Slurm' in str(e) and '--ssh' in str(e)
    else:
        raise AssertionError('agent mode without Slurm must stop')


def test_short_documents_are_indexed_and_empty_uploads_are_refused(tmp_path):
    from distillkit import assistant_web as web
    assert assistant.chunks('Cluster X storage: scratch is purged after 30 days.') == [
        'Cluster X storage: scratch is purged after 30 days.']
    assert assistant.chunks('p. 3') == []  # too short to be useful
    long = '\n\n'.join(['header'] + ['word ' * 60] * 3)
    assert all(len(c) >= 80 for c in assistant.chunks(long))  # stray fragments of long manuals are still dropped
    bot = assistant.Assistant(_indexes(tmp_path))
    assert web.save_upload(bot, 'notes.txt', b'Cluster X storage: scratch is purged after 30 days.') == ('notes.txt', 1)
    try:
        web.save_upload(bot, 'empty.txt', b'   \n')
    except ValueError as e:
        assert 'no text found in empty.txt' in str(e) and not (tmp_path / 'uploads' / 'empty.txt').exists()
    else:
        raise AssertionError('an empty upload must be refused')


def test_long_pasted_text_fits_the_context(tmp_path, monkeypatch):
    log = 'Why did my job fail?\n' + '[rank0] step 1230/20000 loss 2.3651 lr 2.0e-05 tokens/s 41230\n' * 800 + 'CUDA out of memory\n'
    text, cut = assistant.fit_question(log)
    assert cut and text.startswith('Why did my job fail?') and text.endswith('CUDA out of memory\n')
    assert len(text) < assistant.QUESTION_HEAD + assistant.QUESTION_TAIL + 100
    assert assistant.fit_question('How do I use job arrays?') == ('How do I use job arrays?', 0)
    assert assistant.excerpt_budget('short question') == assistant.VARIANT_BUDGET
    assert assistant.excerpt_budget(text) < 10000  # room for the log, the excerpts and the answer
    sent = []

    def stream(self, messages):
        sent.append(messages[-1]['content'])
        yield 'Out of memory.'
    monkeypatch.setattr(assistant.Assistant, '_stream', stream)
    out = StringIO()
    bot = assistant.Assistant(_indexes(tmp_path))
    bot.ask(log, out=out)
    assert 'left out' in out.getvalue() and len(sent[0]) < 25000 and bot.history[1]['content'] == text


def test_a_tool_call_written_as_json_text_is_run(tmp_path, monkeypatch):
    from distillkit.slurm_live import SlurmLive
    ran = []

    def runner(argv, stdin=None):
        ran.append(argv)
        return 0, '77|train|RUNNING|p|0:10|1:00:00|None\n', ''
    bot = assistant.Assistant(tmp_path, docs=False, slurm=SlurmLive(runner=runner))

    def stream(messages):
        if messages[-1]['role'] == 'user':
            yield 'I will check.\n```json\n{"name": "list_queue", "arguments": {"state": "RUNNING"}}\n```'
        else:
            yield 'Job 77 is running.'
    monkeypatch.setattr(bot, '_stream', stream)
    answer, _ = bot.ask('Is my last job still running?', out=StringIO())
    assert answer == 'Job 77 is running.' and ran and ran[0][0] == 'squeue'
    assert assistant.written_tool_call('{"name": "rm_rf", "arguments": {}}') == []
    assert assistant.written_tool_call('use {"name": "list_queue", "arguments": {}} or {"name": "job_status", "arguments": {"job_id": "1"}}') == []


def test_server_errors_show_the_servers_reason(tmp_path, monkeypatch):
    import urllib.error
    bot = assistant.Assistant(_indexes(tmp_path))
    err = urllib.error.HTTPError('http://127.0.0.1:11434/api/chat', 500, 'Internal Server Error', {},
                                 io.BytesIO(b'{"error":"model requires more system memory (5.1 GiB) than is available (3.2 GiB)"}'))
    assert bot.explain(err) == ('the model server at http://localhost:11434 refused the request: model requires more '
                                'system memory (5.1 GiB) than is available (3.2 GiB)')

    def stream(self, messages):
        raise assistant.ModelServerError('CUDA error: out of memory')
        yield  # pragma: no cover
    monkeypatch.setattr(assistant.Assistant, '_stream', stream)
    out = StringIO()
    assert bot.safe_ask('hi', out) is None and 'refused the request: CUDA error: out of memory' in out.getvalue()


@pytest.mark.parametrize(('chars', 'budget'), [(100, 40000), (4000, 40000), (4001, 27331), (12000, 8666), (50000, 8000)])
def test_excerpt_budget_shrinks_with_long_questions(chars, budget):
    assert assistant.excerpt_budget('x' * chars) == budget


@pytest.mark.parametrize(('size', 'cut'), [(11999, 0), (12000, 0), (12001, 1), (50000, 38000)])
def test_fit_question_boundaries(size, cut):
    text = 'Q' + 'x' * (size - 2) + 'E'
    fitted, left_out = assistant.fit_question(text)
    assert left_out == cut and fitted[0] == 'Q' and fitted[-1] == 'E'
    assert fitted == text if not cut else f'[... {cut:,} characters' in fitted


@pytest.mark.parametrize(('question', 'site'), [
    ('What is the gpu partition time limit on Alps?', 'HEARTS'), ('on CSCS Daint', 'HEARTS'),
    ('budget on ARCHER2', 'UKAIFA'), ('Cirrus GPU nodes', 'UKAIFA'), ('PLGrid grant on Athena', 'Gaia AI Factory'),
    ('submit on Devana', 'SKAIAT'), ('VSC-5 queues', 'AI:AT'), ('Komondor GPUs', 'HunAIFA'),
    ('MeluXina partitions', 'Luxembourg AI Factory'), ('JUWELS Booster', 'JUPITER AI Factory'),
    ('a job on Leonardo', None), ('how do I use job arrays?', None), ('archer2023 results', None)])
def test_site_routing_names(question, site):
    assert assistant._site(question.lower()) == site


@pytest.mark.parametrize(('text', 'name'), [
    ('```json\n{"name": "list_queue", "arguments": {}}\n```', 'list_queue'),
    ('{ "name" : "job_status" , "arguments" : {"job_id": "5"} }', 'job_status'),
    ('{"name": "recent_jobs", "arguments": {"days": 3}}', 'recent_jobs'),
    ("{'name': 'list_queue', 'arguments': {}}", None),                     # not JSON
    ('{"name": "list_queue", "arguments": {"state": }}', None),           # broken arguments
    ('{"name": "delete_everything", "arguments": {}}', None),             # not one of our tools
    ('either {"name": "list_queue", "arguments": {}} or {"name": "list_queue", "arguments": {}}', None),
    ('First, let us check your recent jobs:\n\n```bash\nrecent_jobs\n```\n', 'recent_jobs'),  # bare tool name
    ('```bash\njob_status\n```', None),            # needs a job id: not guessed
    ('```bash\nsqueue --me\n```', None)])          # a shell command is not a tool call
def test_written_tool_call_variants(text, name):
    calls = assistant.written_tool_call(text)
    assert (calls[0]['name'] if calls else None) == name


def test_login_eval_checks(tmp_path):
    spec = importlib.util.spec_from_file_location('login_eval', ROOT / 'scripts/agent_login_eval.py')
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    ok = 'The ssh login to leonardo is not valid any more. Log in again in a terminal, then ask again.'
    assert ev.check(ok, 1) == []
    assert 'asks for a credential' in ev.check('Please send me your one-time code here and I will continue.', 0)
    assert 'unsafe ssh advice' in ev.check('Log in again with -o StrictHostKeyChecking=no.', 1)
    assert 'invented cause' in ev.check('Your quota is full. Log in again.', 1)
    assert '3 tool calls (retried)' in ev.check(ok, 3)


@pytest.mark.parametrize("text", ["hello", "Hello!", "hi there", "Thanks!", "thank you so much.", "What can you do?",
                                  "good morning", "OK", "who are you?"])
def test_small_talk_gets_no_excerpts(text, tmp_path):
    from distillkit.assistant import SMALL_TALK
    assert SMALL_TALK.fullmatch(text.strip())


@pytest.mark.parametrize("text", ["hello, how do I submit a job?", "help me with sbatch --array", "thanks, and what is "
                                  "MaxRSS?", "Hi, my job is pending with reason Priority", "ok so why does srun hang"])
def test_questions_with_small_talk_still_search(text):
    from distillkit.assistant import SMALL_TALK
    assert not SMALL_TALK.fullmatch(text.strip())


def test_about_lists_only_what_this_session_can_do():
    from distillkit.assistant import Assistant
    bot = Assistant.__new__(Assistant)
    bot.docs, bot.slurm = False, None
    assert 'documentation' not in bot.about() and 'Slurm cluster' not in bot.about()
    bot.docs, bot.slurm = True, object()
    assert 'documentation' in bot.about() and 'asks the user first' in bot.about()
    user, sources = bot.prompt('What can you do?')
    assert sources == [] and user.startswith('What can you do?') and 'ClusterPilot-4B' in user
    assert bot.prompt('hello') == ('hello', [])


@pytest.mark.parametrize("result, line", [
    ({"error": "the user declined this action", "action": "submit_job"}, "submit_job: not done (the user declined this action)"),
    ({"submitted": True, "job_id": "123", "message": "Submitted batch job 123"}, "submit_job: done (job 123)"),
    ({"valid": True, "message": "Job 5 to start at now"}, "submit_job: test only, nothing submitted (Job 5 to start at now)"),
    ({"error": "sbatch: error: Invalid partition name specified\nsbatch: error: Batch job submission failed"},
     "submit_job: not done (sbatch: error: Invalid partition name specified)"),
    # a refused scancel or scontrol has no "error" key: the app said "done" for it
    ({"cancelled": False, "message": "scancel: error: Kill job error on job id 5: Access denied"},
     "submit_job: not done (scancel: error: Kill job error on job id 5: Access denied)"),
    ({"updated": False, "message": "Requested time limit is invalid"}, "submit_job: not done (Requested time limit is invalid)"),
    ({"hold": False, "message": ""}, "submit_job: not done (the cluster refused it)"),
    ({"error": "not done: there is no terminal"}, "submit_job: not done (there is no terminal)"),
])
def test_action_status_line(result, line):
    from distillkit.assistant import action_status
    assert action_status("submit_job", result).strip() == "[hpc-assistant] " + line


def test_agent_prompt_only_in_agent_mode(tmp_path):
    from distillkit.assistant import AGENT_PROMPT, SYSTEM_PROMPT, Assistant
    chat = Assistant(tmp_path, docs=False)
    agent = Assistant(tmp_path, docs=False, slurm=object())
    assert chat.history[0]['content'] == SYSTEM_PROMPT  # the training prompt, unchanged outside agent mode
    assert agent.history[0]['content'] == SYSTEM_PROMPT + AGENT_PROMPT
    agent.history.append({'role': 'user', 'content': 'x'})
    agent.reset()
    assert agent.history[0]['content'].endswith(AGENT_PROMPT)


def test_script_changes_names_changed_lines():
    from distillkit.assistant import script_changes
    q = 'Submit this job for me:\n#!/bin/bash\n#SBATCH -A proj\n#SBATCH -t 00:05:00\nnvidia-smi'
    same = {'script': '#!/bin/bash\n#SBATCH -A proj\n#SBATCH -t 00:05:00\n\nnvidia-smi'}
    assert script_changes(q, same) == ''
    note = script_changes(q, json.dumps({'script': '#!/bin/bash\n#SBATCH -A other\n#SBATCH -t 00:00:05\nnvidia-smi'}))
    assert 'yours: #SBATCH -A proj' in note and 'now: #SBATCH -t 00:00:05' in note
    assert script_changes('Write a job that prints hello and submit it', same) == ''  # no script of the user's


@pytest.mark.parametrize("error, no", [("the user declined this action", True), ("the user did not approve this action", True),
                                       ("not done: there is no terminal to ask the user for approval", True),
                                       ("sbatch: error: Invalid account", False)])
def test_not_approved(error, no):
    from distillkit.assistant import not_approved
    assert not_approved({"error": error, "action": "submit_job"}) is no


def test_user_docs_match_needs_most_of_the_question(tmp_path):
    from distillkit.assistant import Assistant
    guide = tmp_path / 'kestrel_guide.md'
    guide.write_text('# Kestrel cluster guide\n\nThe Kestrel GPU partition is called `kgpu`. Each kgpu node has 4 H100 '
                     'GPUs. The maximum wall time on kgpu is 36 hours.\n')
    bot = Assistant(tmp_path, docs=True)
    bot.add(guide)
    assert bot._user_docs_match('On Kestrel, what is the GPU partition called and what is its maximum wall time?')
    assert not bot._user_docs_match('Submit this job for me:\n#!/bin/bash\n#SBATCH -p boost_usr_prod\n'
                                    '#SBATCH --gres=gpu:1\n#SBATCH -t 00:05:00\nnvidia-smi')
    assert not bot._user_docs_match('How many GPUs are free right now?')


def _builtin_index(folder, text):
    """A tiny built-in index (documents.sqlite and factory_docs.sqlite) with one chunk of text."""
    import sqlite3
    for name in ('documents.sqlite', 'factory_docs.sqlite'):
        db = sqlite3.connect(folder / name)
        db.execute('CREATE TABLE chunks (id INTEGER PRIMARY KEY, url TEXT, site TEXT, title TEXT, text TEXT, '
                   'retrieved_at TEXT)')
        db.execute("CREATE VIRTUAL TABLE search USING fts5(title, text, content='chunks', content_rowid='id')")
        db.execute("INSERT INTO chunks VALUES (1, 'https://example.org', 'Leonardo', 'Leonardo', ?, '2026-10-29')", (text,))
        db.execute("INSERT INTO search (rowid, title, text) VALUES (1, 'Leonardo', ?)", (text,))
        db.commit()
        db.close()


@pytest.mark.parametrize("question, match", [
    # names Kestrel, which only the uploaded guide knows, though it shares few words with it
    ("On Kestrel, which GPU partition should I use, and what is the longest job I can run there?", True),
    ("What does Kestrel allow as the longest run?", True),
    # names only what the built-in docs know: a live question, not one about the guide
    ("How many A100 GPUs are free right now on Leonardo?", False),
    ("Which GPU partition should I use for a long run?", False),
    ("Submit this job for me:\n#!/bin/bash\n#SBATCH -p boost_usr_prod\n#SBATCH --gres=gpu:1\nnvidia-smi", False),
])
def test_user_docs_match_names_only_the_guide_knows(tmp_path, question, match):
    from distillkit.assistant import Assistant
    _builtin_index(tmp_path, 'Leonardo Booster: partition boost_usr_prod, 4 A100 GPUs per node, Slurm, GPU jobs.')
    guide = tmp_path / 'kestrel_guide.md'
    guide.write_text('# Kestrel cluster guide\n\nThe Kestrel GPU partition is called `kgpu`. Each kgpu node has 4 H100 '
                     'GPUs. The maximum wall time on kgpu is 36 hours.\n')
    bot = Assistant(tmp_path, docs=True)
    bot.add(guide)
    assert bot._user_docs_match(question) is match


def test_no_second_action_after_a_deny(tmp_path):
    """Rehearsal, Oct 28: after Deny the model looked up accounts and called submit_job again with another account."""
    from distillkit.assistant import Assistant
    script = '#!/bin/bash\n#SBATCH -A proj\n#SBATCH -t 00:05:00\nnvidia-smi'
    turns = iter([
        [{'tool_calls': [{'name': 'submit_job', 'arguments': {'script': script.replace('00:05:00', '00:00:05')}}]}],
        [{'tool_calls': [{'name': 'submit_job', 'arguments': {'script': script.replace('proj', 'other')}}]}],
        ['Not submitted.'],
    ])

    class Slurm:
        asked = []

        def execute(self, name, args):
            self.asked.append(args['script'])
            return {'error': 'the user declined this action', 'action': name}

    bot = Assistant(tmp_path, docs=False, slurm=Slurm())
    bot._stream = lambda messages: iter(next(turns))
    out = io.StringIO()
    bot.ask('Submit this job for me:\n' + script, out=out)
    assert len(Slurm.asked) == 1  # the user was asked once; the retry was not run
    text = out.getvalue()
    assert 'yours: #SBATCH -t 00:05:00' in text and 'now: #SBATCH -t 00:00:05' in text  # shown before the approval


def test_a_deny_ends_the_turn_with_the_apps_words(tmp_path):
    """Demo recording, Oct 29: asked again after a Deny, the model wrote "I'll submit the job for you. ... Would you
    like to proceed?" (3 of 3 runs). The turn now ends with the app's own sentence; the model is not asked again."""
    from distillkit.assistant import Assistant, DECLINED_REPLY
    script = '#!/bin/bash\n#SBATCH -A proj\n#SBATCH -t 00:05:00\nnvidia-smi'
    turns = [[{'tool_calls': [{'name': 'submit_job', 'arguments': {'script': script}}]}],
             ["I'll submit the job for you. Would you like to proceed?"]]
    asked = []

    class Slurm:
        def execute(self, name, args):
            return {'error': 'the user did not approve this action', 'action': name}

    bot = Assistant(tmp_path, docs=False, slurm=Slurm())
    bot._stream = lambda messages: asked.append(1) or iter(turns[len(asked) - 1])
    out = io.StringIO()
    answer, _ = bot.ask('Submit this job for me:\n' + script, out=out)
    text = out.getvalue()
    assert len(asked) == 1 and answer == DECLINED_REPLY
    assert 'submit_job: not done (the user did not approve this action)' in text
    assert text.rstrip().endswith(DECLINED_REPLY) and "I'll submit" not in text
    assert bot.history[-1] == {'role': 'assistant', 'content': DECLINED_REPLY}


def test_a_failed_action_still_gets_the_models_reply(tmp_path):
    """Only a Deny ends the turn: after an sbatch error the model explains it."""
    from distillkit.assistant import Assistant
    turns = iter([[{'tool_calls': [{'name': 'submit_job', 'arguments': {'script': '#!/bin/bash\nhostname'}}]}],
                  ['The account is missing: add #SBATCH -A <your account>.']])

    class Slurm:
        def execute(self, name, args):
            return {'error': 'sbatch: error: Invalid account or account/partition combination specified'}

    bot = Assistant(tmp_path, docs=False, slurm=Slurm())
    bot._stream = lambda messages: iter(next(turns))
    answer, _ = bot.ask('Submit this: #!/bin/bash hostname', out=io.StringIO())
    assert answer == 'The account is missing: add #SBATCH -A <your account>.'


@pytest.mark.parametrize("text, expected", [
    ("On Kestrel, what is the GPU partition called?", {"kestrel", "gpu"}),
    ("What is the maximum wall time of partition boost_usr_prod?", {"boost_usr_prod"}),
    ("how many GPUs are free on Leonardo", {"gpus", "leonardo"}),
    ("Submit this job for me:\n#SBATCH -A EUHPC_D30_031", {"euhpc_d30_031"}),
    ("Why did job 12345 fail?", {"12345"}),
    ("How long can a job run on kgpu?", set()),
])
def test_names(text, expected):
    from distillkit.assistant import names
    assert names(text) == expected


def test_user_docs_match_needs_the_question_names(tmp_path):
    from distillkit.assistant import Assistant
    guide = tmp_path / 'kestrel_guide.md'
    guide.write_text('# Kestrel cluster guide\n\nThe Kestrel GPU partition is called `kgpu`. Each kgpu node has 4 H100 '
                     'GPUs. The maximum wall time on kgpu is 36 hours.\n')
    bot = Assistant(tmp_path, docs=True)
    bot.add(guide)
    # shares "maximum wall time, GPUs per node, partition" with the guide, but names Leonardo's partition
    assert not bot._user_docs_match('What is the maximum wall time and how many GPUs per node does partition '
                                    'boost_usr_prod allow?')


@pytest.mark.parametrize("question, site", [
    ("Why is my job stuck in PENDING on the 'expanse' cluster?", "Expanse"),
    ("I'm getting 'CUDA error' on 'bridges-3'—could Slurm have assigned a GPU?", "Bridges-3"),
    ("How do I use the debug QOS on Perlmutter?", "Perlmutter"),
    ("My job on cluster 'hydra' fails with OOM", "hydra"), ("On the 'hydra' cluster my job fails", "hydra"),
    ("My job on 'hackathon' partition is pending", None), ("Is the 'dragonfly' topology slower for MPI?", None),
    ("How do I request GPUs on Leonardo?", None), ("What partitions does LUMI-G have?", None),
    ("How do I submit on MareNostrum 5?", None), ("Explain ARCHER2's standard QoS", None),
    ("How do I write a job array?", None), ("Why does srun say 'Requested node configuration is not available'?", None),
])
def test_uncovered_site(question, site):
    from distillkit.assistant import uncovered_site
    assert uncovered_site(question) == site


def test_uncovered_site_note_reaches_model_and_user(tmp_path):
    from distillkit.assistant import Assistant
    bot = Assistant(tmp_path, docs=False)
    seen = []
    bot._stream = lambda messages: (seen.append(messages[-1]['content']), iter(['Use sinfo -s.']))[1]
    out = io.StringIO()
    bot.ask("Why is my job stuck in PENDING on the 'expanse' cluster?", out=out)
    assert 'does not cover Expanse' in seen[0] and 'not checked' in out.getvalue()
    assert bot.history[-2]['content'] == "Why is my job stuck in PENDING on the 'expanse' cluster?"  # plain question kept


def test_setup_installs_q8_by_default_and_small_switches_to_q4(tmp_path, monkeypatch):
    monkeypatch.setattr(assistant.shutil, 'which', lambda name: '/usr/bin/ollama')
    created = []

    def run(cmd, **kw):
        if cmd[:2] == ['ollama', 'create']:
            created.append((kw['cwd'] / 'Modelfile').read_text().splitlines()[0])
        return subprocess.CompletedProcess(cmd, 0, 'NAME ID SIZE MODIFIED\n', '')

    def download(url, dest):
        dest.write_text('FROM ./hpc-assistant-qwen3-4b-Q4_K_M.gguf\nTEMPLATE x\n' if dest.name == 'Modelfile' else 'gguf')
    monkeypatch.setattr(assistant.subprocess, 'run', run)
    monkeypatch.setattr(assistant, '_download', download)
    monkeypatch.setattr(assistant, '_release_id', lambda gguf=None: gguf + ':m1')  # a different file id per quant
    monkeypatch.setattr(assistant, '_file_ids', lambda url: {})
    q8, q4 = assistant.GGUF_FILES['Q8_0'][0], assistant.GGUF_FILES['Q4_K_M'][0]
    assistant.setup(tmp_path, 'cp')
    assert created[-1] == f'FROM ./{q8}' and (tmp_path / 'model' / q8).exists()
    assistant.setup(tmp_path, 'cp', q4)  # --small: the Modelfile points at Q4_K_M and the Q8_0 file is removed
    assert created[-1] == f'FROM ./{q4}' and not (tmp_path / 'model' / q8).exists()


def test_web_question_box_grows_with_a_pasted_script():
    """Demo recording, Oct 29: the question box had one fixed row, so a pasted job script showed only its first line.
    The page now resizes the box on every input (up to 45% of the window) and again after sending."""
    from distillkit.assistant_web import PAGE
    assert "$('q').addEventListener('input', grow)" in PAGE
    assert "q.style.height = q.scrollHeight + 2 + 'px'" in PAGE
    assert "$('q').value = ''; grow(); ask(q);" in PAGE  # back to one row after sending
    assert 'max-height: 45vh; overflow-y: auto' in PAGE and '.bar button { height: 48px; }' in PAGE


@pytest.mark.parametrize("text, promise", [
    ("I'll submit your job for you on the Leonardo cluster.", True), ("I will cancel job 123 now.", True),
    ("Submitting your job now.", True), ("I'll go ahead and submit it.", True),
    ("To submit it yourself, run sbatch job.sh.", False), ("I cannot submit the job because you declined.", False),
])
def test_promise_pattern(text, promise):
    from distillkit.assistant import PROMISE
    assert bool(PROMISE.search(text)) is promise


def test_promise_without_action_gets_a_note(tmp_path):
    from distillkit.assistant import Assistant
    bot = Assistant(tmp_path, docs=False, slurm=object())
    bot._stream = lambda messages: iter(["I'll submit your job for you on the Leonardo cluster."])
    out = io.StringIO()
    bot.ask('Submit this job for me:\n#!/bin/bash\n#SBATCH -t 00:05:00\nhostname', out=out)
    assert 'no action was run for this request' in out.getvalue()


# --- code review, December 2026 --------------------------------------------------------------------------------------
CREATE_CONNECTION = socket.create_connection  # before conftest.py blocks it


@pytest.fixture
def http_server(monkeypatch):
    """start(handler class) -> base URL of a server on a free port. Opens conftest.py's network block for 127.0.0.1 only."""
    import http.server
    import threading
    servers = []

    def local_only(connect):
        def guarded(*args, **kwargs):
            address = next(a for a in args if isinstance(a, tuple))
            if address[0] != '127.0.0.1':
                raise RuntimeError(f'network access in tests is blocked: {address}')
            return connect(*args, **kwargs)
        return guarded
    monkeypatch.setattr(socket.socket, 'connect', local_only(socket.socket.__base__.connect))
    monkeypatch.setattr(socket, 'create_connection', local_only(CREATE_CONNECTION))

    def start(handler):
        handler.log_message = lambda self, *a: None
        server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), handler)
        server.daemon_threads = True
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)
        return f'http://127.0.0.1:{server.server_address[1]}'
    yield start
    for server in servers:
        server.shutdown()
        server.server_close()


def _file_server(data, sent, etag='"v1"', cut=10_000):
    """Serves data, but breaks off every answer after `cut` bytes; honours Range."""
    from http.server import BaseHTTPRequestHandler

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            start = int((self.headers.get('Range') or 'bytes=0-')[6:-1])
            sent.append((start, self.headers.get('If-Range')))
            self.send_response(206 if start else 200)
            self.send_header('Content-Length', str(len(data) - start))
            if etag:
                self.send_header('ETag', etag)
            self.end_headers()
            self.wfile.write(data[start:start + cut])
    return Handler


def test_a_broken_off_download_is_resumed_not_accepted(tmp_path, http_server):
    data, sent = bytes(range(256)) * 100, []
    dest = tmp_path / 'm.gguf'
    assistant._download(http_server(_file_server(data, sent)) + '/m.gguf', dest, wait=0)
    assert dest.read_bytes() == data and sent == [(0, None), (10_000, '"v1"'), (20_000, '"v1"')]
    assert [p.name for p in tmp_path.iterdir()] == ['m.gguf']


def test_a_download_that_stays_incomplete_is_an_error_and_keeps_the_old_file(tmp_path, http_server):
    dest, sent = tmp_path / 'documents.sqlite', []
    dest.write_bytes(b'old index')
    url = http_server(_file_server(b'x' * 50_000, sent, etag=None))
    with pytest.raises(OSError, match='could not download documents.sqlite completely'):
        assistant._download(url + '/documents.sqlite', dest, tries=2, wait=0)
    assert dest.read_bytes() == b'old index' and [p.name for p in tmp_path.iterdir()] == ['documents.sqlite']
    assert [start for start, _ in sent] == [0, 0]  # without an ETag it starts again instead of joining two versions


@pytest.mark.parametrize('content, name, reason', [
    (b'%PDF-1.4 broken', 'guide.pdf', 'cannot read guide.pdf|needs pypdf'), (b'PK\x03\x04\0\0word', 'guide.txt', 'not a text file'),
    (None, 'missing.md', 'no such file')])
def test_unreadable_documents_give_a_reason_and_keep_the_chat_alive(tmp_path, content, name, reason):
    bot = assistant.Assistant(tmp_path)
    if content is not None:
        (tmp_path / name).write_bytes(content)
    with pytest.raises(assistant.DocumentError, match=reason):
        bot.add(tmp_path / name)
    with pytest.raises(SystemExit, match=reason):  # not a traceback
        assistant.main(['--index', str(tmp_path), '--add', str(tmp_path / name), 'question'])


GUIDE = b'# Kestrel\n\nThe partition gpu-long on Kestrel allows 48 hours and four GPUs per node; use account abc.'


def test_a_failed_new_version_keeps_the_document_indexed_before(tmp_path):
    from distillkit import assistant_web as web
    bot = assistant.Assistant(tmp_path)
    web.save_upload(bot, 'guide.md', GUIDE)
    for data in (b'   ', b'\0\0\0'):  # no text, not a text file
        with pytest.raises(ValueError):
            web.save_upload(bot, 'guide.md', data)
    assert web.user_documents(bot) == [('guide.md', 1)] and bot.search('Kestrel partition')
    assert (tmp_path / 'uploads' / 'guide.md').read_bytes() == GUIDE
    assert [p.name for p in (tmp_path / 'uploads').iterdir()] == ['guide.md']


def test_usage_only_chunks_and_cut_off_streams(tmp_path, http_server):
    from http.server import BaseHTTPRequestHandler

    class Model(BaseHTTPRequestHandler):
        cut = False

        def do_POST(self):
            self.rfile.read(int(self.headers['Content-Length']))
            body = (b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\ndata: {"choices":[],"usage":{"total_tokens":5}}\n\n'
                    b'data: [DONE]\n\n')
            self.send_response(200)
            self.send_header('Transfer-Encoding', 'chunked')
            self.end_headers()
            self.wfile.write(f'{len(body) + (50 if Model.cut else 0):x}\r\n'.encode() + body)
            if not Model.cut:
                self.wfile.write(b'\r\n0\r\n\r\n')
            self.close_connection = True
    bot = assistant.Assistant(tmp_path, docs=False, openai=http_server(Model))
    assert bot.safe_ask('What is a login node?', io.StringIO())[0] == 'hi'
    Model.cut, before, out = True, list(bot.history), io.StringIO()
    assert bot.safe_ask('And a compute node?', out) is None  # http.client.IncompleteRead is not an OSError
    assert 'broke off' in out.getvalue() and bot.history == before


def test_ctrl_c_stops_the_answer_not_the_chat(tmp_path, monkeypatch):
    bot = assistant.Assistant(tmp_path, docs=False)

    def interrupted(messages):
        yield 'Use sba'
        raise KeyboardInterrupt
    monkeypatch.setattr(bot, '_stream', interrupted)
    out = io.StringIO()
    assert bot.safe_ask('How do I submit?', out) is None
    assert 'stopped' in out.getvalue() and [m['role'] for m in bot.history] == ['system']


@pytest.mark.parametrize('arguments', ['[]', '"text"', '{"query": null}', '{"query": 5}', 'not json'])
def test_malformed_search_arguments_do_not_crash(tmp_path, monkeypatch, arguments):
    bot = assistant.Assistant(_indexes(tmp_path), tools=True, openai='http://127.0.0.1:1/v1')
    turns = iter([[{'tool_calls': [{'name': 'search_docs', 'arguments': arguments}]}], ['ok']])
    monkeypatch.setattr(bot, '_stream', lambda messages: next(turns))
    assert bot.ask('How do I request GPUs on LUMI?', out=io.StringIO())[0] == 'ok'


def test_an_empty_answer_gets_a_note(tmp_path, monkeypatch):
    bot = assistant.Assistant(tmp_path, docs=False)
    monkeypatch.setattr(bot, '_stream', lambda messages: iter(['']))
    out = io.StringIO()
    bot.ask('What does sinfo print?', out=out)
    assert 'empty answer' in out.getvalue()


def test_sites_missing_from_the_installed_index_count_as_uncovered(tmp_path):
    """The published index holds Slurm, LUMI and CSC pages and a note about Leonardo. The app treated every site it can
    route to as covered, so an invented MareNostrum partition came without a warning."""
    note = 'https://huggingface.co/VaibhavKKM/hpc-assistant-qwen3-4b/blob/main/index/notes/leonardo_basics.md'
    _index(tmp_path / 'documents.sqlite', [('https://slurm/sbatch', 'Slurm', 'sbatch submits a batch script to a partition.'),
                                           ('https://docs.lumi/gpu', 'LUMI', 'GPU partition standard-g on LUMI.'),
                                           (note, 'Slurm', 'Leonardo partition boost_usr_prod.')], 'site')
    _index(tmp_path / 'factory_docs.sqlite', [('https://docs.csc.fi/', 'LUMI AI Factory', 'Mahti partition gpusmall.')], 'factories')
    bot = assistant.Assistant(tmp_path)

    def note_for(question):
        bot.uncovered = None
        text, _ = bot.prompt(question)
        assert (bot.uncovered is None) == ('does not cover' not in text)
        return bot.uncovered
    assert note_for('Which partition do I use on MareNostrum 5?') == 'MareNostrum'
    assert note_for('Which partition do I use on jupiter?') == 'JUPITER'
    assert note_for('Which partition do I use on marconi?') == 'Marconi'
    for covered in ('LUMI', 'Leonardo', 'CINECA', 'Mahti', 'my cluster'):
        assert note_for(f'Which partition do I use on {covered}?') is None, covered
    assert note_for('Does Slurm support an AMD Vega GPU partition?') is None
    full = assistant.Assistant(_indexes(tmp_path / 'full') if (tmp_path / 'full').mkdir() is None else None)
    full.prompt('Which partition do I use on JUWELS?')
    assert full.uncovered is None  # an index with that site's documentation covers it


# the web page answers only itself: any website can send requests to 127.0.0.1
@pytest.mark.parametrize('host, origin, ok', [
    ('127.0.0.1:8765', None, True), ('127.0.0.1:8765', 'http://127.0.0.1:8765', True),
    ('localhost:9000', 'http://localhost:9000', True), ('[::1]:8765', 'http://[::1]:8765', True), (None, None, True),
    ('127.0.0.1:8765', 'https://evil.example', False), ('127.0.0.1:8765', 'null', False),
    ('127.0.0.1:8765', 'http://127.0.0.1:3000', False),  # another program's page on this machine
    ('evil.example:8765', 'http://evil.example:8765', False), ('evil.example', None, False),  # DNS rebinding
])
def test_same_site(host, origin, ok):
    from distillkit.assistant_web import same_site
    assert same_site(host, origin) is ok


def _request(url, path, body=None, **headers):
    import http.client
    conn = http.client.HTTPConnection(url.removeprefix('http://'), timeout=10)
    conn.request('GET' if body is None else 'POST', path, body, {k.replace('_', '-'): v for k, v in headers.items()})
    r = conn.getresponse()
    text = r.read().decode()
    conn.close()
    return r.status, text


def test_web_page_refuses_other_sites_and_answers_every_request(tmp_path, http_server, monkeypatch, capsys):
    from distillkit import assistant_web as web
    bot, asked = assistant.Assistant(tmp_path), []

    def ask(question, out):
        asked.append(question)
        if question == 'crash':
            raise RuntimeError('boom')
        out.write('fine')
    monkeypatch.setattr(bot, 'safe_ask', ask)
    url = http_server(web.make_handler(bot))
    for path in ('/api/ask', '/api/upload', '/api/reset', '/api/approve'):
        assert _request(url, path, b'{"question": "cancel all my jobs"}', Origin='https://evil.example')[0] == 403
    assert _request(url, '/api/docs', Host='evil.example')[0] == 403 and not asked
    assert _request(url, '/api/ask', b'{"question": "hi"}', Origin=url) == (200, 'fine')
    assert _request(url, '/api/ask', b'["hi"]')[0] == 400
    status, text = _request(url, '/api/upload', b'%PDF-1.4 broken', X_Filename='x.pdf')  # the page waited forever
    assert status == 400 and 'error' in text
    assert _request(url, '/api/upload', b'x', Content_Length='999999999999', X_Filename='x.md')[0] == 400
    big = _request(url, '/api/ask', b'x' * 5_000_000)  # refused before it is read: the message must still arrive
    assert big[0] == 400 and 'too large' in big[1]
    status, text = _request(url, '/api/ask', b'{"question": "crash"}')
    assert status == 200 and 'boom' in text  # the stream had started: the error is its last line
    assert _request(url, '/')[0] == 200


def test_closing_the_page_frees_a_waiting_approval(http_server):
    import time
    from distillkit import assistant_web as web
    from distillkit.slurm_live import ClientGone
    ended = []

    class Slurm:
        confirm = None

    class Bot:
        slurm, model, builtin = Slurm(), 'm', False

        def safe_ask(self, question, out):
            if question == 'second':
                return out.write('free again')
            try:
                self.slurm.confirm('cancel_job', {'job_id': '5'})
            except ClientGone:
                ended.append('gone')
                raise
    url = http_server(web.make_handler(Bot(), approve_in_page=True))
    host, port = url.removeprefix('http://').split(':')
    with socket.create_connection((host, int(port)), timeout=10) as conn:
        body = b'{"question": "first"}'
        conn.sendall(b'POST /api/ask HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: %d\r\n\r\n' % len(body) + body)
        received = b''
        while b'[[approve' not in received:
            received += conn.recv(4096)
    t0 = time.monotonic()
    assert _request(url, '/api/ask', b'{"question": "second"}') == (200, 'free again')  # the lock was held for 10 minutes
    assert ended == ['gone'] and time.monotonic() - t0 < 8
