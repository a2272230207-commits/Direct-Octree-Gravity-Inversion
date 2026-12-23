"""Stage 11 location and original verified interfaces."""
import os
import sys
from pathlib import Path
from importlib.util import spec_from_file_location, module_from_spec

sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent.parent
PROJECT=ROOT.parent.parent
V10=PROJECT/'10_密度拓扑联合预测最小原型/20261103_development2k_joint'
spec=spec_from_file_location('stage10_common',V10/'code/common.py')
previous=module_from_spec(spec)
spec.loader.exec_module(previous)
sys.path.insert(1,str(V10/'code'))
V1,V2,V3,FULL,PHYSICS,MODULES,SUBSET=(previous.V1,previous.V2,previous.V3,previous.FULL,previous.PHYSICS,previous.MODULES,previous.SUBSET)
sha,readcsv,writecsv,writejson,external=previous.sha,previous.readcsv,previous.writecsv,previous.writejson,previous.external
development_view,protected_snapshot=previous.development_view,previous.protected_snapshot
CAPS,DEPTHS,VOLUME,RHO_SCALE=previous.CAPS,previous.DEPTHS,previous.VOLUME,previous.RHO_SCALE
LEVELS=(3,4,5)
GEOMETRY_PYTHON=previous.GEOMETRY_PYTHON
os.environ['CUDA_CACHE_PATH']=str(ROOT/'cache/cuda')

def init_dirs():
    for folder in ('cache','protocol','tables','reports','checkpoints','figures','logs'):
        (ROOT/folder).mkdir(parents=True,exist_ok=True)

def source_hashes():
    hashes=previous.source_hashes()
    for folder in ('code','protocol','reports','tables','checkpoints'):
        for path in (V10/folder).glob('*'):
            if path.is_file():
                hashes[str(path)]=sha(path)
    return hashes
