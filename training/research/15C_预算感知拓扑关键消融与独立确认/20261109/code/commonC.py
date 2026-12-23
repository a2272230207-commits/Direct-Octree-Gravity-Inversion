"""Stage 15C constants and read-only access to accepted stages."""
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parents[1]
B = PROJECT / '15B_预算感知学习型拓扑优化/20261108_development'
sys.dont_write_bytecode = True
sys.path.insert(0, str(B / 'code'))
import commonB as prior

old = prior.old
os.environ['CUDA_CACHE_PATH'] = str(ROOT / 'cache/cuda')
CPU, GPU = prior.CPU, prior.GPU
SEEDS, CAPS = prior.SEEDS, prior.CAPS
ARMS = ('Structure', 'S1', 'B0', 'C0', 'LocalMatched', 'C1', 'B1', 'B2', 'PreviousPhysics')
NEW = ('C0', 'C1', 'S1')
CORE = ('B0', 'Structure', 'B2')
BASIS = {'C0': 'B0', 'C1': 'LocalMatched', 'S1': 'Structure'}
AGGREGATED = ('LocalMatched', 'C1', 'B1', 'B2')
COST = ('C0', 'C1', 'S1', 'B2')
PAIRS = [('B2', 'C1'), ('B2', 'C0'), ('B2', 'S1'), ('B2', 'B0'),
         ('B2', 'B1'), ('C1', 'LocalMatched'), ('C0', 'B0'), ('S1', 'Structure')]
readjson, writejson, sha = prior.readjson, prior.writejson, old.sha

def init():
    for folder in ('tables', 'figures', 'logs', 'reports', 'protocol', 'data_audit',
                   'cache/trees', 'cache/metrics', 'cache/live', 'cache/cuda'):
        (ROOT / folder).mkdir(parents=True, exist_ok=True)

def write_rows(path, rows):
    rows = list(rows)
    assert rows
    fields = list(dict.fromkeys(k for row in rows for k in row))
    temp = path.with_suffix('.tmp')
    with temp.open('w', encoding='utf-8-sig', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)

def cohort(name):
    return old.readcsv(B / 'protocol' / f'{name}.csv')

def head_file(arm, seed):
    basis = BASIS.get(arm, arm)
    if basis in ('B1', 'B2'):
        return B / 'checkpoints' / f'closure_full_s{seed}_selected.pt'
    if basis == 'LocalMatched':
        return B / 'checkpoints' / f'local_matched_s{seed}_selected.pt'
    return prior.fg1(seed)

def q_path(name, seed, sid, arm):
    basis = BASIS.get(arm, arm)
    if basis in ('B1', 'B2'):
        tag, key = 'main', 'B1B2'
    elif basis == 'LocalMatched':
        tag, key = 'local', basis
    else:
        tag, key = 'baseline', basis
    return B / 'cache/monitor' / f'{name}_{tag}_final' / f's{seed}_id{sid:05d}_{key}.npz'

def load_q(path):
    with np.load(path, allow_pickle=False) as array:
        return {l: array[f'q{l}'] for l in (3, 4, 5)}

def frozen():
    return readjson(ROOT / 'protocol/development_freeze.json')

def verify_frozen():
    old.verify_hashes(frozen()['source_sha256'])
