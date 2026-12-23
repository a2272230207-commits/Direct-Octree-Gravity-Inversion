"""Check repository files against the accompanying SHA-256 manifest."""
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def verify():
    count = 0
    for line in (ROOT / 'SHA256SUMS.txt').read_text(encoding='utf-8').splitlines():
        expected, name = line.split('  ', 1)
        path = ROOT / name
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != expected:
            raise ValueError(f'Checksum mismatch: {name}')
        count += 1
    print(f'Checked {count} repository files.')


if __name__ == '__main__':
    verify()
