"""Exact bounded-hop distances using batched CUDA sparse matrix multiplication."""
from collections import OrderedDict
import numpy as np
import torch


class CudaDistances:
    def __init__(self, triples, num_nodes, device, batch_size=128, cache_size=512):
        self.device = torch.device(device)
        if self.device.type != 'cuda' or not torch.cuda.is_available():
            raise RuntimeError('CUDA distance preprocessing requires an available CUDA device')
        torch.cuda.set_device(self.device)
        self.num_nodes = num_nodes
        self.batch_size, self.cache_size = batch_size, cache_size
        self.cache = OrderedDict()
        self.batches = 0
        self.edge_filters = 0
        self.triples = torch.as_tensor(triples, dtype=torch.long, device=self.device).reshape(-1, 3)
        self.num_relations = int(self.triples[:, 1].max().item()) + 1 if len(self.triples) else 1
        if num_nodes * num_nodes * self.num_relations >= torch.iinfo(torch.long).max:
            raise ValueError('Graph dimensions exceed exact int64 triple encoding')
        edges = self.triples[:, [0, 2]].t()
        edges = torch.cat((edges, edges.flip(0)), dim=1)
        values = torch.ones(edges.shape[1], device=self.device)
        self.adjacency = torch.sparse_coo_tensor(edges, values, (num_nodes, num_nodes)).coalesce().to_sparse_csr()

    @torch.no_grad()
    def prefetch(self, roots, hop):
        if not 0 <= hop < 255:
            raise ValueError('Distance cache uses uint8; hop must be below 255')
        missing = sorted({int(root) for root in roots if (int(root), hop) not in self.cache})
        for start in range(0, len(missing), self.batch_size):
            batch = missing[start:start + self.batch_size]
            root_ids = torch.tensor(batch, dtype=torch.long, device=self.device)
            frontier = torch.zeros((self.num_nodes, len(batch)), device=self.device)
            frontier[root_ids, torch.arange(len(batch), device=self.device)] = 1
            visited = frontier.bool()
            distances = torch.full(frontier.shape, 255, dtype=torch.uint8, device=self.device)
            distances[visited] = 0
            for depth in range(1, hop + 1):
                reached = torch.sparse.mm(self.adjacency, frontier) > 0
                unseen = reached & ~visited
                distances[unseen] = depth
                visited |= unseen
                frontier = unseen.float()
            host = distances.t().contiguous().cpu().numpy()
            self.batches += 1
            for root, row in zip(batch, host):
                self.cache[(root, hop)] = row.copy()
                self.cache.move_to_end((root, hop))
                while len(self.cache) > self.cache_size:
                    self.cache.popitem(last=False)

    def get(self, root, hop):
        key = (int(root), hop)
        if key not in self.cache:
            self.prefetch([root], hop)
        self.cache.move_to_end(key)
        return self.cache[key]

    @torch.no_grad()
    def induced_triples(self, node_mapping, example):
        """Filter background edges on GPU, keeping the original prompt multiset.

        The CPU builder deduplicates source facts and emits noncentral self loops
        twice, because it visits both orientations of an undirected edge. Match
        those weights; only the serialization order is canonicalized here.
        """
        mapping = torch.full((self.num_nodes,), -1, dtype=torch.long, device=self.device)
        self.edge_filters += 1
        nodes = torch.tensor(list(node_mapping), dtype=torch.long, device=self.device)
        values = torch.tensor(list(node_mapping.values()), dtype=torch.long, device=self.device)
        mapping[nodes] = values
        selected = (mapping[self.triples[:, 0]] >= 0) & (mapping[self.triples[:, 2]] >= 0)
        edges = self.triples[selected]
        n, r = len(node_mapping), self.num_relations
        hashes = (mapping[edges[:, 0]] * r + edges[:, 1]) * n + mapping[edges[:, 2]]
        unique = torch.unique(hashes, sorted=True)
        center = (example[0] * r + example[1]) * n + example[2]
        other = unique[unique != center]
        loops = other[other // (r * n) == other % n]
        ordered = torch.cat((other, loops)).sort().values
        body = torch.stack((ordered // (r * n), ordered // n % r, ordered % n), dim=1)
        central = torch.tensor([example], dtype=torch.long, device=self.device)
        return torch.cat((central, body)).cpu().numpy()
