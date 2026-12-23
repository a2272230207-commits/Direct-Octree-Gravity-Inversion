"""Stage 09 paths and unchanged project interfaces."""
import sys
from pathlib import Path
from importlib.util import spec_from_file_location, module_from_spec

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent.parent
PROJECT = ROOT.parent.parent
V2 = PROJECT / '08_分裂头抽样校准与特征消融/20261103_frozen_density_v2'
spec = spec_from_file_location('stage08_common', V2 / 'code/common.py')
previous = module_from_spec(spec)
spec.loader.exec_module(previous)
V1, SUBSET, FULL, PHYSICS, MODULES = (previous.V1, previous.SUBSET, previous.FULL, previous.PHYSICS, previous.MODULES)
sha, readcsv, writecsv, writejson, external = (previous.sha, previous.readcsv, previous.writecsv, previous.writejson, previous.external)
development_view, protected_snapshot = previous.development_view, previous.protected_snapshot
import os
os.environ['CUDA_CACHE_PATH'] = str(ROOT / 'cache/cuda')
SEEDS = (2026, 2027, 2028)
CAPS = (2048, 4096)
LEVELS = (3, 4, 5)

def init_dirs():
    for name in ('cache', 'reports', 'tables', 'checkpoints', 'protocol', 'figures', 'logs'):
        (ROOT / name).mkdir(exist_ok=True, parents=True)

def source_hashes():
    paths = list(previous.protected_snapshot())
    for directory in (V1, V2):
        paths.extend(str(p) for folder in ('code', 'checkpoints', 'tables', 'reports', 'protocol')
                     for p in (directory / folder).glob('*') if p.is_file())
    paths.extend(str(FULL / 'protocol' / f) for f in ('geometry.npz', 'local_physics_grams.npz'))
    return {p: sha(p) for p in sorted(set(paths))}
