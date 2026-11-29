"""Re-ask recorded VLM requests with and without the screenshot. Exploratory; no game runs.

    uv run python studies/inputs/replay/replay.py OLLAMA_BINARY COUNT OUTPUT_FOLDER

Needs the repeat games' run folder in runs/repeats.
"""
import base64, glob, json, sys, time
from pathlib import Path
CODE = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(CODE))
from arena import run_match as model
from arena.run_budget import start_model, terminate_group
OUT = Path(sys.argv[3]); OUT.mkdir(parents=True, exist_ok=True)
files = sorted(glob.glob(str(CODE / 'runs/repeats/games/pass_1/*/dense/model_requests/*.json')))
files = files[::3][:int(sys.argv[2]) if len(sys.argv) > 2 else 106]
cfg = json.loads((CODE / 'studies/realtime/confirmation/plan.json').read_text())
cfg['model'] = dict(cfg['model'], server_version=None, server_executable_sha256=None)
server, log = start_model(OUT, cfg, sys.argv[1])
def ask(rec, image, strip=False):
    system, user = rec['messages_without_image_bytes']
    content = user['content']
    if strip:
        c = json.loads(content); c['state']['units'] = []; c['state'].pop('allied_units', None); content = json.dumps(c)
    msg = {'role': 'user', 'content': content}
    if image is not None: msg['images'] = [base64.b64encode(image).decode()]
    t = time.monotonic()
    r = model.local_request('/api/chat', {'model': rec['model'], 'stream': False, 'think': False, 'format': rec['format_schema'],
        'messages': [system, msg], 'options': rec['options'], 'keep_alive': '5m'}, timeout=60)
    return json.loads(r['message']['content'])['choice'], round(time.monotonic() - t, 3), r.get('prompt_eval_count')
try:
    rows = []
    for n, f in enumerate(files):
        rec = json.load(open(f)); folder = Path(f).parent.parent
        image = (folder / rec['input_frame']).read_bytes()
        other = Path(files[(n + len(files) // 2) % len(files)]).parent.parent
        wrong = (other / 'p1_0000.png').read_bytes()
        menu = json.loads(rec['messages_without_image_bytes'][1]['content'])['commands']
        row = {'file': f, 'recorded': rec['selected_action_index'], 'enemy_on_menu': any(v['name'].startswith('ATTACK') for v in menu.values()),
               'names': {k: v['name'] for k, v in menu.items()}}
        for name, args in (('both', (image,)), ('text_only', (None,)), ('image_only', (image, True)), ('wrong_image', (wrong,))):
            row[name], row[name + '_s'], row[name + '_tokens'] = ask(rec, *args)
        rows.append(row); print(n, {k: row[k] for k in ('recorded', 'both', 'text_only', 'image_only', 'wrong_image')}, flush=True)
        (OUT / 'rows.json').write_text(json.dumps(rows))
finally:
    terminate_group(server); log.close()
