"""Check the saved running-clock qualification and the fixed confirmation protocol."""
import ast
from hashlib import sha256
import json
from pathlib import Path


def digest(path):
    h=sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1<<20),b''): h.update(block)
    return h.hexdigest()


def function_digests(path,names):
    source=Path(path).read_text()
    return {node.name:sha256(ast.get_source_segment(source,node).encode()).hexdigest()
            for node in ast.parse(source).body if isinstance(node,ast.FunctionDef) and node.name in names}


def inherited(studies, arena, game, engine_image, clock, destination):
    folder=studies/'realtime/confirmation';initial=folder.parent/'initial'
    load=lambda p:json.loads(p.read_text())
    lock=load(folder/'lock.json');p=load(folder/'plan.json');previous=load(initial/'provenance.json')
    old=load(initial/'summary.json')['qualification']
    checks={'registered_plan':digest(folder/'plan.json')==lock['plan_sha256'] and digest(folder/'protocol.md')==p['protocol_sha256'],
            'prior_evidence':digest(initial/'provenance.json')==lock['prior_provenance_sha256'] and digest(initial/'summary.json')==previous['tables_sha256']['summary.json'],
            'qualified':previous['qualification']['passed'] and all(previous['qualification']['gates'].values()),
            'prior_native_clock_and_intent':len(old)==3 and all(q['accepted']>0 and (q['method']=='script' or q['two_observation_clock_proofs']>0) for q in old),
            'same_gameplay':all(digest(arena/k)==v for k,v in previous['source_sha256'].items() if k!='live_budget.py') and function_digests(arena/'live_budget.py',lock['gameplay_functions_sha256'])==lock['gameplay_functions_sha256'],
            'model_and_clock':p['model']['digest']==previous['model_digest'] and clock['source_sha256']==previous['clock_check_source_sha256'],
            'game_binary_and_map':all(digest(game/k)==v for k,v in lock['asset_sha256'].items()),
            'native_image':engine_image==previous['native_image_id'],
            'analysis':all(digest(f)==lock['analysis_sha256'][f.name] for f in (folder/'score.py',folder.parent/'reproduce.py'))}
    if not all(checks.values()): raise ValueError(f'Qualification mismatch: {checks}')
    import shutil
    for f in (folder/'lock.json',folder/'score.py',folder.parent/'reproduce.py'): shutil.copy2(f,destination/f.name)
    return {'passed':True,'mode':'previous_live_qualification','gates':checks,'prior_qualification':previous['qualification'],
            'pilot_games_relaunched':0,'prior_provenance_sha256':lock['prior_provenance_sha256']}
