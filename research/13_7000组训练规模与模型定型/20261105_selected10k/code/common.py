"""Stage 13 paths and immutable, accepted Stage 01--12 dependencies."""
import os,sys,json
from pathlib import Path
from importlib.util import spec_from_file_location,module_from_spec
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent.parent
PROJECT=ROOT.parent.parent
V12=PROJECT/'12_粗层密度增强与轻量GNN/20261104_development2k'
spec=spec_from_file_location('accepted_stage12_common',V12/'code/common.py')
previous=module_from_spec(spec);spec.loader.exec_module(previous)
sys.path.insert(1,str(V12/'code'))
for key in ('V11','V10','V1','V2','V3','FULL','PHYSICS','MODULES','SUBSET','CAPS','DEPTHS',
            'VOLUME','RHO_SCALE','LEVELS','GEOMETRY_PYTHON','sha','readcsv','writecsv','writejson',
            'external','protected_snapshot'):
    globals()[key]=getattr(previous,key)
os.environ['CUDA_CACHE_PATH']=str(ROOT/'cache/cuda')
VARIANTS=('S0','F1','FG3','FG1')
SEEDS=(2026,2027,2028)

def init_dirs():
    for folder in ('cache','protocol','reports','tables','checkpoints','figures','logs'):
        (ROOT/folder).mkdir(parents=True,exist_ok=True)

def selected_view(split):
    if split not in ('train','validation'):
        raise ValueError('Stage 13 never exposes test arrays.')
    reader=external(SUBSET/'code/dataset_view.py','accepted_selected10k_reader')
    return reader.DatasetView(profile='selected10k',split=split,mode='gz')

# Legacy modules import this name; Stage13 always resolves it to the 7000-only view.
development_view=selected_view

def source_hashes():
    result=previous.source_hashes()
    for folder in ('code','protocol','reports','tables','checkpoints'):
        for path in (V12/folder).glob('*'):
            if path.is_file():result[str(path)]=sha(path)
    for name in ('dataset_views.json','normalization_train7000_only.json','normalization_train2000_only.json'):
        path=SUBSET/'configs'/name;result[str(path)]=sha(path)
    for path in (SUBSET/'manifests').glob('*.csv'):result[str(path)]=sha(path)
    return result

def config():
    return json.loads((ROOT/'protocol/frozen_protocol.json').read_text(encoding='utf-8'))

def assert_frozen():
    record=json.loads((ROOT/'protocol/registration.json').read_text(encoding='utf-8'))
    for path,digest in record['protocol_files'].items():assert sha(path)==digest
    assert record['written_before_training']

