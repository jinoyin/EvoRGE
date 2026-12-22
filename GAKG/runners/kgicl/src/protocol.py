"""Shared contract for preprocessing, training and entity evaluation."""
import hashlib
import json
from pathlib import Path

PROTOCOL_VERSION = 'kgicl-aligned-v1'
PROJECT_ROOT = Path(__file__).resolve().parents[4] / "backbones" / "kgicl"
DEFAULT_DATA_ROOT = PROJECT_ROOT.parents[1] / 'data' / 'kgicl_aligned'
TAIL_ONLY = {'WD-singer', 'NELL23K', 'FB15K-237-10', 'FB15K-237-20', 'FB15K-237-50'}
PRETRAIN_GRAPHS = ('FB15k-237', 'WN18RR', 'codex-m')


def parse_bool(value):
    if isinstance(value, bool):
        return value
    if value.lower() in {'true', 'yes', '1'}:
        return True
    if value.lower() in {'false', 'no', '0'}:
        return False
    raise ValueError('Expected true/false')


def read_manifest(split_dir):
    path = Path(split_dir) / 'protocol.json'
    if not path.is_file():
        raise ValueError(f'{split_dir}: missing aligned protocol manifest; run datasets/prepare.py')
    manifest = json.loads(path.read_text(encoding='utf-8'))
    if manifest.get('protocol') != PROTOCOL_VERSION or not manifest.get('cases_ready'):
        raise ValueError(f'{split_dir}: incompatible or incomplete preprocessing; run datasets/prepare.py')
    if manifest.get('prompt_source_sha256') != manifest.get('background_sha256'):
        raise ValueError(f'{split_dir}: prompts must use exactly the permitted background')
    for name, expected in manifest['file_sha256'].items():
        file = Path(split_dir) / name
        if not file.is_file() or hashlib.sha256(file.read_bytes()).hexdigest() != expected:
            raise ValueError(f'{file}: changed since aligned preprocessing; rebuild this dataset')
    return manifest


def finetuning_budget(dataset):
    """ULTRA/MOTIF intended run_many schedules; None means one full epoch."""
    if dataset.startswith(('FB-', 'WK-', 'NL-')):
        return 3, None
    if dataset.startswith('nell_v') or dataset in {'WD-singer', 'NELL23K', 'ILPC-small'}:
        return 3, None
    if dataset == 'ILPC-large':
        return 1, 1000
    steps = {'codex-s': 4000, 'codex-m': 4000, 'codex-l': 2000,
             'YAGO3-10': 2000, 'DB100K': 1000, 'aristo-v4': 2000,
             'ConceptNet': 2000, 'Hetionet': 4000, 'FB15K-237-50': 1000}
    return 1, steps.get(dataset)


def baseline_dataset_id(name):
    aliases = {'NELL-995': 'NELL995', 'ConceptNet': 'ConceptNet100k',
               'codex-s': 'CoDExSmall', 'codex-m': 'CoDExMedium', 'codex-l': 'CoDExLarge',
               'YAGO3-10': 'YAGO310', 'WD-singer': 'WDsinger', 'NELL23K': 'NELL23k',
               'FB15K-237-10': 'FB15k237_10', 'FB15K-237-20': 'FB15k237_20',
               'FB15K-237-50': 'FB15k237_50', 'DB100K': 'DBpedia100k',
               'aristo-v4': 'AristoV4', 'FB15k-237': 'FB15k237'}
    if name.endswith('_ind') and name.count('_') == 2:
        family, version, _ = name.split('_')
        if family in {'fb237', 'WN18RR', 'nell'}:
            return {'fb237': 'FB15k237Inductive', 'WN18RR': 'WN18RRInductive', 'nell': 'NELLInductive'}[family] + ':' + version
    if name.startswith(('FB-', 'WK-', 'NL-')):
        family, version = name.split('-')
        return family + 'Ingram:' + version
    if name.startswith('ILPC-'):
        return 'ILPC2022:' + name.split('-')[1]
    return aliases.get(name, name)
