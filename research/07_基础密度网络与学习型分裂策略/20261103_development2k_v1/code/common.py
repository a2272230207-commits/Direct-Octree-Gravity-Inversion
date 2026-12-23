import os
os.environ.setdefault('OMP_NUM_THREADS','4')
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
os.environ.setdefault('MKL_NUM_THREADS','4')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
from pathlib import Path
import csv,json,hashlib,sys,importlib.util
sys.dont_write_bytecode=True

ROOT=Path(__file__).resolve().parent.parent
PROJECT=ROOT.parent.parent
SUBSET=PROJECT/'06_10000组精选数据集/20261103_seed2026'
FULL=PROJECT/'05_正式数据构建/20261103_统一协议'
PHYSICS=PROJECT/'04_新物理样本验收/20261102_120组'
MODULES=PROJECT/'02_可微正演与递归预算/20261102_基础模块验收/code'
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

def writejson(path,value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')

def external(path,name):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec)
    previous=sys.dont_write_bytecode;sys.dont_write_bytecode=True
    try:spec.loader.exec_module(module)
    finally:sys.dont_write_bytecode=previous
    return module

def development_view(split):
    if split not in ('train','validation'):raise ValueError('This experiment does not open test data.')
    folder=str(SUBSET/'code')
    if folder not in sys.path:sys.path.append(folder)
    from dataset_view import DatasetView
    return DatasetView(profile='development2k',split=split,mode='gz',config_path=SUBSET/'configs/dataset_views.json')

def protected_snapshot():
    paths=[SUBSET/'configs/normalization_train2000_only.json',SUBSET/'configs/dataset_views.json',
        SUBSET/'manifests/train_2000.csv',SUBSET/'manifests/validation_1000.csv',
        FULL/'protocol/dataset_protocol.json',FULL/'tables/data_manifest.csv',
        MODULES/'torch_gravity.py',MODULES/'balanced_budget.py']
    return {str(p):sha(p) for p in paths}
