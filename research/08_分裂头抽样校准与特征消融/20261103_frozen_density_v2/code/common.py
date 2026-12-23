import os
os.environ.setdefault('OMP_NUM_THREADS','4')
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
os.environ.setdefault('MKL_NUM_THREADS','4')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
from pathlib import Path
import csv,json,sys,hashlib,importlib.util
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent.parent
PROJECT=ROOT.parent.parent
V1=PROJECT/'07_基础密度网络与学习型分裂策略/20261103_development2k_v1'
SUBSET=PROJECT/'06_10000组精选数据集/20261103_seed2026'
FULL=PROJECT/'05_正式数据构建/20261103_统一协议'
PHYSICS=PROJECT/'04_新物理样本验收/20261102_120组'
MODULES=PROJECT/'02_可微正演与递归预算/20261102_基础模块验收/code'
sys.path.append(str(V1/'code'))
os.environ.setdefault('CUDA_CACHE_PATH',str(ROOT/'cache/cuda'))

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*2**20),b''):h.update(b)
    return h.hexdigest()

def readcsv(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def writecsv(path,rows):
    with Path(path).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def writejson(path,obj):Path(path).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')

def external(path,name):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def development_view(split):
    if split not in ('train','validation'):raise ValueError('Test NPZ access is disabled in this experiment.')
    folder=str(SUBSET/'code')
    if folder not in sys.path:sys.path.append(folder)
    from dataset_view import DatasetView
    return DatasetView('development2k',split,'gz',config_path=SUBSET/'configs/dataset_views.json')

def protected_snapshot():
    paths=[V1/'checkpoints/density_best.pt',V1/'checkpoints/split_head_best.pt',
        V1/'tables/frozen_prediction_manifest.csv',V1/'code/hierarchy.py',V1/'code/networks.py',
        SUBSET/'configs/normalization_train2000_only.json',SUBSET/'manifests/train_2000.csv',
        SUBSET/'manifests/validation_1000.csv',FULL/'protocol/dataset_protocol.json',
        MODULES/'torch_gravity.py',MODULES/'balanced_budget.py']
    return {str(p):sha(p) for p in paths}

VARIANTS=[
    dict(name='hard_raw',sampling='v1_hard',target='raw',keep=list(range(18)),seed=2026),
    dict(name='uniform_raw',sampling='uniform',target='raw',keep=list(range(18)),seed=2026),
    dict(name='uniform_level',sampling='uniform',target='level_standardized',keep=list(range(18)),seed=2026),
    dict(name='geometry_only',sampling='uniform',target='level_standardized',keep=[11,12,13,14],seed=2026),
    dict(name='no_physics',sampling='uniform',target='level_standardized',keep=[i for i in range(18) if i!=10],seed=2026),
    dict(name='no_child_structure',sampling='uniform',target='level_standardized',keep=[0,11,12,13,14,17],seed=2026),
    dict(name='uniform_level_s2027',sampling='uniform',target='level_standardized',keep=list(range(18)),seed=2027),
    dict(name='uniform_level_s2028',sampling='uniform',target='level_standardized',keep=list(range(18)),seed=2028)]
POLICIES=['physics_previous','structure_pred','joint_candidate','legacy_head_v1']+[v['name'] for v in VARIANTS]
