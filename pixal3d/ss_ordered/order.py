"""Stateless ordering and quota assignments. No target pose or unseen RGB is used."""
from __future__ import annotations

import hashlib
import random

import numpy as np


def seed_for(*parts):
    """Stable across Python processes, worker counts and interrupted epochs."""
    raw = repr(parts).encode('utf-8')
    return int.from_bytes(hashlib.blake2b(raw, digest_size=8).digest(), 'little')


def slots(block, epoch, seed):
    """Eight global positions preserve both quotas even for two microsteps per rank."""
    rng = random.Random(seed_for('slots', block, epoch, seed))
    variants = ['complete', 'synthetic', 'natural'] * 2
    rng.shuffle(variants)
    entries = list(zip(['comob'] * 4 + ['legacy'] * 2, variants))
    entries.extend([('front', 'natural')] * 2)
    rng.shuffle(entries)
    return entries


def simulation_edges(kind, evidence):
    """Read positive evidence only. Each ordered pair names anchor then dependent."""
    edges = {}
    for pair in evidence['relations']['pairs']:
        a, b = pair['source'], pair['target']
        for u, v, key in [(a, b, 'source_to_target'), (b, a, 'target_to_source')]:
            if kind in {'stacking', 'piled', 'tabletop2', 'tabletop3'} and pair['support_' + key]:
                edges[u, v] = 'onto'
            elif kind == 'containing' and (pair['full_contains_' + key] or pair['rim_held_' + key]):
                edges[u, v] = 'contain'
            elif kind == 'leaning' and pair['lean_' + key]:
                edges[u, v] = 'lean'
        if pair['observed_contact'] and (a, b) not in edges and (b, a) not in edges:
            edges[a, b] = 'contact'
    return edges


def order_for_view(ids, edges, camera_seed):
    """Randomized topological sort with reproducible, recorded cycle breaks."""
    remaining = set(ids)
    dependencies = {(a, b) for (a, b), kind in edges.items()
                    if kind in ('onto', 'contain', 'lean') and {a, b} <= remaining}
    rng = random.Random(camera_seed)
    order, held = [], []
    while remaining:
        available = sorted(remaining - {b for a, b in dependencies if a in remaining})
        if not available:
            node = min(remaining)
            seen = set()
            while node not in seen:
                seen.add(node)
                prev = node
                node = min(a for a, b in dependencies if b == node and a in remaining)
            held.append((node, prev))
            dependencies.remove(held[-1])
            continue
        chosen = rng.choice(available)
        order.append(chosen)
        remaining.remove(chosen)
    return order, held


def observed_center(mask, depth, k):
    """A robust representative of visible pixels in camera coordinates."""
    rows, cols = np.nonzero(mask & (depth > 0) & (depth < 1.e4) & np.isfinite(depth))
    if not len(rows):
        return None
    z = depth[rows, cols]
    return np.array([np.median((cols + .5 - k[0, 2]) * z / k[0, 0]),
                     np.median((rows + .5 - k[1, 2]) * z / k[1, 1]), np.median(z)])


def predecessors(order, target, edges, held, *, centers=None, limit=0):
    """Strict prefix filter before any neighbor mesh lookup, crop or field creation."""
    prefix = order[:order.index(target)]
    mapping = {}
    for other in prefix:
        if (other, target) in edges and (other, target) not in held:
            mapping[other] = edges[other, target]
        elif edges.get((target, other)) == 'contact':
            mapping[other] = 'contact'
    if limit and centers is not None and centers.get(target) is not None:
        candidates = sorted((np.linalg.norm(centers[other] - centers[target]), other)
                            for other in prefix if other not in mapping and centers.get(other) is not None)
        for _, other in candidates[:max(0, limit - len(mapping))]:
            mapping[other] = 'unknown'
    if not set(mapping).issubset(prefix):
        raise RuntimeError('non-predecessor selected')
    return mapping
