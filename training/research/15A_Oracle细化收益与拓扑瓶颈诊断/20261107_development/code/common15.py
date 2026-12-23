"""Stage15A read-only dependencies and development-only protocol."""
import os
import sys
import json
from pathlib import Path

sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[1]
PROJECT=ROOT.parents[1]
V14=PROJECT/'14_最终模型冻结与独立测试/20261106_selected10k'
sys.path.insert(0,str(V14/'code'))
import stage14 as old
import numpy as np

os.environ['PYTHONDONTWRITEBYTECODE']='1'
os.environ['CUDA_CACHE_PATH']=str(ROOT/'cache/cuda')
GPU=sys.executable
CPU=old.accepted.GEOMETRY_PYTHON
CAPS=(2048,4096)
SEEDS=(2026,2027,2028)
ORACLES=('absolute','per_cost')
MILESTONES=(512,1024,1536,2048,3072,4096)
TOPK=32


def init():
    for name in ('protocol','reports','logs','tables','figures','cache/oracle','cache/node_cache'):
        (ROOT/name).mkdir(parents=True,exist_ok=True)


def writejson(path,value):
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,allow_nan=False,
        default=lambda x:x.item() if isinstance(x,np.generic) else x.tolist()),encoding='utf-8')
    temp.replace(path)


def readjson(path):
    return json.loads(path.read_text(encoding='utf-8'))


def writecsv(path,rows):
    old.write_rows(path,rows)


def freeze():
    init()
    dest=ROOT/'protocol/diagnostic_freeze.json'
    if dest.exists():
        data=readjson(dest)
        old.verify_hashes(data['old_hashes'])
        return data
    roster=old.readcsv(old.V3/'protocol/policy_validation120.csv')
    monitor=old.readcsv(old.V10/'protocol/monitor_validation24.csv')
    sources=readjson(ROOT/'protocol/baseline_sources_before.json')
    for base in (old.V12,old.V13,V14):
        sources.update({str(p):old.sha(p) for p in (base/'reports').glob('*.md')})
    sources.update({str(p):old.sha(p) for p in (old.MODULES/'balanced_budget.py',
        old.MODULES/'torch_gravity.py',old.V3/'code/budget_geometry.py')})
    diagnostic=old.readcsv(old.V11/'protocol/candidate_diagnostic12.csv')
    protocol=dict(seeds=SEEDS,caps=CAPS,models='frozen FG1 C checkpoints from Stage13',
        normalizer_sha256=old.sha(old.NORMALIZER),old_hashes=sources,
        data='validation only; fixed monitor24 and fixed120',test_arrays_read=0,
        oracle='Exact all-current-candidate single-action greedy, frozen decoder, original try_split',
        closure='Reuse accepted face closure; vectorized equivalent audited against it and rebuilt trials',
        utility=['absolute signed voxel SSE gain','signed voxel SSE gain / exact added leaves'],
        tie_break='maximum utility then smaller level and canonical ID',
        positive_stop='capture before first best feasible closure gain <= 0; no positive tolerance',
        budget_match='continue from identical positive-prefix tree until no feasible action or remaining <7',
        all_candidates_evaluated=True, max_parent=5,base=512,
        candidate_recording='All candidates on fixed12 at first state reaching each milestone; same-frontier learned/structure/oracle comparison',
        milestones=MILESTONES,topk=TOPK,
        closure_audit='selected action every round against exact rebuilt refinement; initial plus deterministic frontier probes',
        fixed_L6='accepted Stage10 teacher_cap_0; at most32 legal L5 leaves per depth band by SHA seed2026',
        cohort120_ids=[int(r['sample_id']) for r in roster],
        monitor24_ids=[int(r['sample_id']) for r in monitor],
        diagnostic12_ids=[int(r['sample_id']) for r in diagnostic],
        smoke_ids=[int(r['sample_id']) for r in monitor[:3]],
        expansion='Decide from measured smoke/monitor cost before120;1000 optional with stated cost',
        statistics='matched sample mean across seeds; paired known-group bootstrap5000 seed2026; descriptive intervals',
        limits='Greedy Oracle is a diagnostic reference, not a globally optimal bound or deployed method; native20-layer nonnegative labels')
    writejson(dest,protocol)
    return protocol
