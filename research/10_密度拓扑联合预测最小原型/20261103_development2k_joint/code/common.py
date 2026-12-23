"""Stage 10 configuration and read-only interfaces."""
import os
import sys
from pathlib import Path
from importlib.util import spec_from_file_location, module_from_spec

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent.parent
PROJECT = ROOT.parent.parent
V3 = PROJECT / '09_折外收益监督与预算感知分裂/20261103_development2k_oof'
spec = spec_from_file_location('stage09_common', V3 / 'code/common.py')
previous = module_from_spec(spec)
spec.loader.exec_module(previous)
V1, V2, FULL, MODULES, PHYSICS = previous.V1, previous.V2, previous.FULL, previous.MODULES, previous.PHYSICS
SUBSET = previous.SUBSET
development_view = previous.development_view
sha, readcsv, writecsv, writejson, external = previous.sha, previous.readcsv, previous.writecsv, previous.writejson, previous.external
protected_snapshot = previous.protected_snapshot
os.environ['CUDA_CACHE_PATH'] = str(ROOT / 'cache/cuda')
GEOMETRY_PYTHON = os.getenv('OCTREE10_GEOMETRY_PYTHON', sys.executable)
CAPS = (2048, 4096)
DEPTHS = ((0,150),(150,300),(300,500))
VOLUME = 500e6
RHO_SCALE = .1

def init_dirs():
    for folder in ('cache','checkpoints','protocol','reports','tables','figures','logs'):
        (ROOT / folder).mkdir(parents=True, exist_ok=True)

def source_hashes():
    hashes = previous.source_hashes()
    for folder in ('code','protocol','reports','tables','checkpoints'):
        for path in (V3 / folder).glob('*'):
            if path.is_file():
                hashes[str(path)] = sha(path)
    return hashes
