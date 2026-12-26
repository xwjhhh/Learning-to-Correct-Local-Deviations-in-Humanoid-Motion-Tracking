import hashlib
import json
import os
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1]
DATA = Path(os.environ['WM10_DATA']).resolve()
G1_ASSET_SHA256 = 'f599416f2d4d5f724f34278baccb6630166e28191be5f4b221af05cbf7e86245'


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def save(path, payload):
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()
