"""Stage15B paths and development-only frozen dependencies."""
import sys,os,json,csv,hashlib
from pathlib import Path
import numpy as np
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[1]
PROJECT=ROOT.parents[1]
V15A=PROJECT/'15A_Oracle细化收益与拓扑瓶颈诊断/20261107_development'
V14=PROJECT/'14_最终模型冻结与独立测试/20261106_selected10k'
sys.path.insert(0,str(V15A/'code'))
sys.path.insert(0,str(V14/'code'))
import stage14 as old
os.environ['PYTHONDONTWRITEBYTECODE']='1'
os.environ['CUDA_CACHE_PATH']=str(ROOT/'cache/cuda')
GPU=sys.executable
CPU=old.accepted.GEOMETRY_PYTHON
SEEDS=(2026,2027,2028)
CAPS=(2048,4096)
FEATURES=47
MAX_MEMBERS=13
POLICIES=('B0','Structure','PreviousPhysics','B1','B2')
CHECK_EPOCHS=(4,8,12,16)

def init():
    for folder in ('protocol','reports','tables','figures','checkpoints','logs','cache/cuda',
                   'cache/temp','cache/actions','cache/validation','cache/trees','cache/monitor'):
        (ROOT/folder).mkdir(parents=True,exist_ok=True)

def readjson(path):return json.loads(path.read_text(encoding='utf-8'))

def writejson(path,obj):
    temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,
        default=lambda v:v.item() if isinstance(v,np.generic) else v.tolist()),encoding='utf-8')
    temporary.replace(path)

def writecsv(path,rows):old.write_rows(path,rows)

def save_npz(path,**arrays):
    temporary=path.with_suffix('.tmp')
    with temporary.open('wb') as f:np.savez_compressed(f,**arrays)
    temporary.replace(path)

def row_lookup(split):
    assert split in ('train','validation')
    return {int(r['sample_id']):r for r in old.rows_for(split)}

def tensor_sha(model):
    digest=hashlib.sha256()
    for k,v in model.state_dict().items():
        digest.update(k.encode());digest.update(v.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()

def fg1(seed):return old.joint_checkpoint('FG1',seed)

def sources():
    found={}
    for base in (old.V13,V14,V15A):
        for folder in ('code','reports'):
            for p in (base/folder).glob('*'):
                if p.is_file() and p.suffix in ('.py','.md','.json'):found[str(p)]=old.sha(p)
    paths=[old.NORMALIZER,old.MANIFESTS['train'],old.MANIFESTS['validation'],
           V15A/'protocol/diagnostic_freeze.json',V15A/'protocol/closure_equivalence_gate.json',
           old.MODULES/'balanced_budget.py',old.MODULES/'torch_gravity.py',*[fg1(s) for s in SEEDS]]
    found.update({str(p):old.sha(p) for p in paths})
    return found

def protocol():return readjson(ROOT/'protocol/frozen_protocol.json')
def chosen(name):return old.readcsv(ROOT/'protocol'/f'{name}.csv')
def action_path(seed,sid):return ROOT/'cache/actions'/f's{seed}_id{sid:05d}.npz'
def prediction_path(seed,sid):return ROOT/'cache/validation'/f's{seed}_id{sid:05d}.npz'
