"""Cache integrity for the evaluation and selection chain."""
import hashlib
from pathlib import Path

from .build import ROOT, fingerprint


def digest(paths):
    h = hashlib.sha256()
    for path in sorted(paths):
        h.update(path.name.encode())
        with path.open('rb') as stream:
            h.update(hashlib.file_digest(stream, 'sha256').digest())
    return h.hexdigest()


def validation_key():
    paths = list(Path(__file__).parent.glob('*.py'))
    paths.extend((ROOT/'models').glob('*'))
    return fingerprint() + ':' + digest(paths)


def audit_key():
    paths = [ROOT/'selection.json', *Path('tests').glob('test_*.py')]
    return validation_key() + ':' + digest(paths)
