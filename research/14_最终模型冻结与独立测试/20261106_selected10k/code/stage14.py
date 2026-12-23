"""Read-only access to the accepted Stage 13 implementation."""
import sys
import os
import csv
import json
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parents[1]
V13 = PROJECT / '13_7000组训练规模与模型定型/20261105_selected10k'
sys.path.insert(0, str(V13 / 'code'))
import common as accepted
from common import (V12, V11, V10, V3, FULL, SUBSET, PHYSICS, MODULES,
                    CAPS, VARIANTS, SEEDS, sha, readcsv, writecsv, writejson)

os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
os.environ['CUDA_CACHE_PATH'] = str(ROOT / 'cache/cuda')
NORMALIZER = SUBSET / 'configs/normalization_train7000_only.json'
MANIFESTS = dict(train=SUBSET / 'manifests/train_7000.csv',
                 validation=SUBSET / 'manifests/validation_1000.csv',
                 test=SUBSET / 'manifests/test_2000.csv')
FREEZE = ROOT / 'protocol/stage14_freeze.json'
CHUNK = 20
DENSE = dict(epochs=11, batch_size=8, train_exposures=77000, optimization_steps=9625,
             learning_rate=.001, final_learning_rate=.0001, weight_decay=.0001,
             density_scale=.1, physics_weight=.00025, gradient_clip=5.,
             selection='minimum monitor24 dense per-case RelL2; ties earliest',
             implementation='Stage07 DensityNet, float32, AdamW, cosine schedule')
PAIRS = [('F1/learned', 'S0/learned'), ('FG1/learned', 'FG3/learned'),
         ('FG1/learned', 'F1/learned'), ('FG3/learned', 'F1/learned'),
         ('FG1/learned', 'S0/learned'), ('FG1/learned', 'FG1/structure'),
         ('FG1/learned', 'FG1/previous_physics'), ('FG1/learned', 'D1/structure'),
         ('FG3/learned', 'D1/structure'), ('S0/learned', 'D1/structure'),
         ('FG1/learned', 'D0/dense'), ('FG3/learned', 'D0/dense'),
         ('S0/learned', 'D0/dense'), ('D1/structure', 'D0/dense')]


def joint_checkpoint(variant, seed):
    return V13 / 'checkpoints' / f'{variant}_s{seed}_C.pt'


def dense_checkpoint(seed):
    return ROOT / 'checkpoints' / f'DensityNet_s{seed}_best.pt'


def initialize():
    for name in ('protocol', 'logs', 'reports', 'tables', 'checkpoints', 'figures', 'cache'):
        (ROOT / name).mkdir(parents=True, exist_ok=True)


def load_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def atomic_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, default=lambda x:x.item()), encoding='utf-8')
    temporary.replace(path)


def verify_hashes(hashes):
    for name, digest in hashes.items():
        assert sha(Path(name)) == digest, f'Checksum mismatch: {name}'


def policies(variant):
    return ('learned', 'structure', 'previous_physics') if variant == 'FG1' else ('learned',)


def evaluation_schema():
    entries = [(v,p,cap) for v in VARIANTS for p in policies(v) for cap in CAPS]
    entries += [('D0','dense',262144), *[('D1','structure',cap) for cap in CAPS]]
    return entries


def rows_for(split):
    return readcsv(MANIFESTS[split])


def write_rows(path, rows):
    assert rows
    fields = list(dict.fromkeys(k for row in rows for k in row))
    temporary = path.with_suffix('.tmp')
    with temporary.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)
