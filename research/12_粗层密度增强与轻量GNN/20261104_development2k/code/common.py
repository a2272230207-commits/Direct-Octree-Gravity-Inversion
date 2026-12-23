"""Stage 12 paths; prior stages are read-only dependencies."""
import os,sys
from pathlib import Path
from importlib.util import spec_from_file_location,module_from_spec
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent.parent
PROJECT=ROOT.parent.parent
V11=PROJECT/'11_节点密度优化与物理约束/20261104_development2k'
spec=spec_from_file_location('accepted_stage11_common',V11/'code/common.py')
previous=module_from_spec(spec)
spec.loader.exec_module(previous)
sys.path.insert(1,str(V11/'code'))
for name in ('V10','V1','V2','V3','FULL','PHYSICS','MODULES','SUBSET','CAPS','DEPTHS','VOLUME',
             'RHO_SCALE','LEVELS','GEOMETRY_PYTHON','sha','readcsv','writecsv','writejson',
             'external','development_view','protected_snapshot'):
    globals()[name]=getattr(previous,name)
os.environ['CUDA_CACHE_PATH']=str(ROOT/'cache/cuda')

def init_dirs():
    for name in ('code','cache','protocol','reports','tables','checkpoints','figures','logs'):
        (ROOT/name).mkdir(parents=True,exist_ok=True)

def source_hashes():
    result=previous.source_hashes()
    for folder in ('code','protocol','reports','tables','checkpoints'):
        for path in (V11/folder).glob('*'):
            if path.is_file():
                result[str(path)]=sha(path)
    return result
