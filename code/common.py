"""Repository paths and the shared density scale."""
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FULL = V2 = ROOT
MODULES = ROOT / 'code'
RHO_SCALE = 0.1
GEOMETRY_PYTHON = os.environ.get('OCTREE_GEOMETRY_PYTHON', sys.executable)


def external(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def writejson(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(2**20), b''):
            digest.update(chunk)
    return digest.hexdigest()

FEATURES=47
LEVELS=(3,4,5)
