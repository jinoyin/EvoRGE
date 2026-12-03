"""Build the aligned VALID and TEST caches used by EvoRGE's KG-ICL runner."""
import argparse
from dataclasses import dataclass
import gzip
import hashlib
import json
import os
from pathlib import Path
import random
import re
import shutil
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / 'src'))
from protocol import DEFAULT_DATA_ROOT, PROTOCOL_VERSION

DATA_ROOT = DEFAULT_DATA_ROOT.parent
PRETRAINING_GRAPHS = ('FB15k-237', 'WN18RR', 'codex-m', 'fb237_v1', 'nell_v1', 'codex-s')
INGRAM_LABEL = re.compile(r'(NL|FB|WK)-([0-9]+)')
DATASET_LABEL = re.compile(r'[A-Za-z0-9][A-Za-z0-9_.-]*')


def digest(triples):
    return hashlib.sha256(''.join('\t'.join(map(str, t)) + '\n' for t in sorted(triples)).encode()).hexdigest()


def read_triples(lines, path, *, whitespace=False):
    triples = []
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        fields = line.split() if whitespace else line.rstrip('\r\n').split('\t')
        if len(fields) != 3:
            raise ValueError(f'{path}:{number}: expected three fields in head, relation, tail order')
        triples.append(tuple(fields))
    return triples


@dataclass
class Split:
    background: list
    queries: list
    filtering: set


def layouts(name, raw_root):
    """Read the inference background and two query splits in the shared layout."""
    if not DATASET_LABEL.fullmatch(name):
        raise ValueError(f'Invalid dataset label: {name}')
    match = INGRAM_LABEL.fullmatch(name)
    if match:
        family, version = match.groups()
        directory = raw_root / 'ingram' / family.lower() / version / 'raw'
        background_file = 'inference_graph.txt'
        whitespace = False
    else:
        directory = raw_root / 'ingram' / 'local' / name / 'raw'
        # The original local protocol uses train.txt as MSG, excluding VALID.
        background_file = 'transductive_train.txt'
        whitespace = True

    raw_names = {'transductive_train.txt', 'inf_valid.txt', 'inf_test.txt', background_file}
    if not match and (directory / 'observe.txt').is_file():
        # Record the original file for provenance. It may contain VALID.
        raw_names.add('observe.txt')
    raw_hashes = {
        (directory / filename).relative_to(raw_root).as_posix():
            hashlib.sha256((directory / filename).read_bytes()).hexdigest()
        for filename in sorted(raw_names)
    }

    def read(filename):
        path = directory / filename
        with path.open(encoding='utf-8-sig') as stream:
            return read_triples(stream, path, whitespace=whitespace)

    background = read(background_file)
    valid, test = read('inf_valid.txt'), read('inf_test.txt')
    filtering = set(background).union(valid, test)
    return {'valid': Split(background, valid, filtering),
            'test': Split(background, test, filtering)}, raw_hashes


def source_training_union(root):
    triples = set()
    for name in PRETRAINING_GRAPHS:
        path = root / name / 'train.txt.gz'
        with gzip.open(path, 'rt', encoding='utf-8-sig') as stream:
            triples.update(read_triples(stream, path))
    return triples


def clean_queries(split, pretraining):
    """Export the original diagnostic subset while retaining full VALID and TEST."""
    excluded = set(split.background) | pretraining
    return [triple for triple in split.queries if triple not in excluded]


def vocab(triples):
    entities = sorted({e for h, _, t in triples for e in (h, t)})
    relations = sorted({r for _, r, _ in triples})
    safe_relations = [r.replace('/', '#') for r in relations]
    if len(safe_relations) != len(set(safe_relations)):
        raise ValueError('Relation names collide after slash escaping')
    return {e: i for i, e in enumerate(entities)}, {r: i for i, r in enumerate(relations)}


def ids(triples, entities, relations):
    return sorted((entities[h], relations[r], entities[t]) for h, r, t in triples)


def write_triples(path, triples):
    with Path(path).open('w', encoding='utf-8') as f:
        for triple in sorted(triples):
            f.write('\t'.join(map(str, triple)) + '\n')


def write_mapping(path, mapping, escape=False):
    with Path(path).open('w', encoding='utf-8') as f:
        for key, value in mapping.items():
            f.write(f'{key.replace("/", "#") if escape else key}\t{value}\n')


def build_cases(background, entity_count, relation_count, count, seed, hop, device='cpu'):
    from utils_all import KG
    random.seed(seed)
    np.random.seed(seed)
    graph = KG(background, entity_count, relation_count)
    if device != 'cpu':
        from gpu_distances import CudaDistances
        graph.distance_index = CudaDistances(background, entity_count, device)
    result = graph.build_cases_for_large_graph(case_num=count, enclosing=False, hop=hop)
    if device != 'cpu':
        print(f'CUDA preprocessing: device={device}, distance_batches={graph.distance_index.batches}, edge_filters={graph.distance_index.edge_filters}, hop={hop}', flush=True)
    return result


def prepare(name, raw_root, output_root, seed, case_num, overwrite, pretraining, device):
    split_map, raw_hashes = layouts(name, raw_root)
    if any(not split.background or not split.queries for split in split_map.values()):
        raise ValueError(f'{name}: background, VALID and TEST must be nonempty')
    entities, relations = vocab(split_map['valid'].filtering)
    clean_rows = {part: clean_queries(split, pretraining) for part, split in split_map.items()}
    summary = {
        'dataset': name, 'family': 'fully-inductive', 'protocol': PROTOCOL_VERSION,
        'policy': 'baseline', 'case_num': case_num, 'distance_backend': device,
        'sources': raw_hashes, 'pretraining_exclusion': '3g plus legacy KG-ICL source training backgrounds',
        'pretraining_exclusion_sha256': digest(pretraining),
        'splits': {part: {'background': len(split.background), 'selected_queries': len(split.queries),
                          'clean_queries': len(clean_rows[part]), 'query_sha256': digest(split.queries)}
                   for part, split in split_map.items()},
    }
    target = output_root / name
    if target.exists() and not overwrite:
        raise FileExistsError(f'{target}: already exists; use --overwrite to rebuild')
    Path(output_root).mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f'.{name}-', dir=output_root))
    try:
        for part, split in split_map.items():
            directory = temporary / part
            directory.mkdir()
            background = ids(split.background, entities, relations)
            write_triples(directory / 'background.txt', background)
            write_triples(directory / 'facts.txt', ids(split.queries, entities, relations))
            write_triples(directory / 'filter.txt', ids(split.filtering, entities, relations))
            write_mapping(directory / 'entity2id.txt', entities)
            write_mapping(directory / 'relation2id.txt', relations, escape=True)
            write_triples(directory / 'queries.tsv', split.queries)
            write_triples(directory / 'clean_queries.tsv', clean_rows[part])
            if part == 'valid':
                cases = build_cases(background, len(entities), len(relations), case_num, seed, 3, device)
                from utils_all import write_cases
                for relation, relation_id in relations.items():
                    case_dir = directory / 'cases' / relation.replace('/', '#')
                    case_dir.mkdir(parents=True)
                    for i, case in enumerate(cases[relation_id]):
                        write_cases(str(case_dir / str(i)), case)
            else:
                shutil.copytree(temporary / 'valid' / 'cases', directory / 'cases', copy_function=os.link)
            manifest = {
                'protocol': PROTOCOL_VERSION, 'dataset': name, 'part': part, 'family': 'fully-inductive',
                'policy': 'baseline', 'seed': seed, 'case_num': case_num, 'cases_ready': True,
                'distance_backend': device,
                'subgraph_backend': device if device != 'cpu' else 'networkx',
                'tail_only': False, 'background_sources': ['inference'],
                'background_sha256': digest(background), 'prompt_source_sha256': digest(background),
                'query_sha256': digest(split.queries), 'raw_files': raw_hashes,
                'file_sha256': {str(p.relative_to(directory)): hashlib.sha256(p.read_bytes()).hexdigest()
                                for p in sorted(directory.rglob('*')) if p.is_file()},
            }
            (directory / 'protocol.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
        (temporary / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
        if target.exists():
            if not overwrite:
                raise FileExistsError(f'{target}: already exists; use --overwrite to rebuild')
            backup = target.with_name(target.name + '.previous')
            if backup.exists():
                raise FileExistsError(f'{backup}: move previous backup before rebuilding again')
            target.rename(backup)
            try:
                temporary.rename(target)
            except Exception:
                backup.rename(target)
                raise
        else:
            temporary.rename(target)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--datasets', nargs='+', required=True, metavar='DATASET')
    parser.add_argument('--raw-root', type=Path, default=DATA_ROOT, help='Parent of ingram/')
    parser.add_argument('--output-root', type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument('--pretraining-root', type=Path, default=DATA_ROOT / 'kgicl_pretraining')
    parser.add_argument('--seed', type=int, default=1234)
    parser.add_argument('--case-num', type=int, default=25)
    parser.add_argument('--device', default='cpu', help='cpu or a CUDA device such as cuda:0')
    parser.add_argument('--overwrite', action='store_true', help='Keep the old cache with a .previous suffix')
    args = parser.parse_args()
    if args.case_num < 1:
        parser.error('--case-num must be positive')
    if not 0 <= args.seed < 2**32:
        parser.error('--seed must be in [0, 2**32)')
    pretraining = source_training_union(args.pretraining_root)
    for name in args.datasets:
        result = prepare(name, args.raw_root, args.output_root, args.seed, args.case_num,
                         args.overwrite, pretraining, args.device)
        print(json.dumps({'dataset': name, 'splits': result['splits']}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
