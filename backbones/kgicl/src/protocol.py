"""Read and verify the aligned KG-ICL evaluation cache."""
import hashlib
import json
from pathlib import Path

PROTOCOL_VERSION = 'kgicl-aligned-v1'
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_ROOT = PROJECT_ROOT.parents[1] / 'data' / 'kgicl_aligned'


def read_manifest(split_dir):
    path = Path(split_dir) / 'protocol.json'
    if not path.is_file():
        raise ValueError(f'{split_dir}: missing aligned protocol manifest; unpack it with scripts/run_main.sh or rebuild it with backbones/kgicl/datasets/prepare.py')
    manifest = json.loads(path.read_text(encoding='utf-8'))
    if manifest.get('protocol') != PROTOCOL_VERSION or not manifest.get('cases_ready'):
        raise ValueError(f'{split_dir}: incompatible or incomplete preprocessing; unpack it with scripts/run_main.sh or rebuild it with backbones/kgicl/datasets/prepare.py')
    if manifest.get('prompt_source_sha256') != manifest.get('background_sha256'):
        raise ValueError(f'{split_dir}: prompts must use exactly the permitted background')
    for name, expected in manifest['file_sha256'].items():
        file = Path(split_dir) / name
        if not file.is_file() or hashlib.sha256(file.read_bytes()).hexdigest() != expected:
            raise ValueError(f'{file}: changed since aligned preprocessing; rebuild this dataset')
    return manifest
