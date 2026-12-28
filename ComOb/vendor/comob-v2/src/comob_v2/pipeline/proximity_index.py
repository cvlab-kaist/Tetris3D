"""Exact rigid-geometry broad phase; never replaces the surface distance query."""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


class ProximityIndex:
    def __init__(self, model, body_ids, collision_indices):
        self.model = model
        self.body_ids = body_ids
        self.indices = collision_indices
        self.buckets = {}
        for member, indices in collision_indices.items():
            radii = model.geom_rbound[indices]
            bands = np.floor(np.log2(np.maximum(radii, 1e-12))).astype(int)
            buckets = []
            for band in np.unique(bands):
                local = np.flatnonzero(bands == band)
                buckets.append((local, float(radii[local].max()),
                    cKDTree(model.geom_pos[indices[local]], copy_data=True)))
            self.buckets[member] = buckets

    def pairs(self, data, left, right, tolerance):
        """Return exactly the old sphere-overlap pairs, in the old order."""
        model = self.model
        first, second = self.indices[left], self.indices[right]
        slack = tolerance * 1.01 + 1e-9
        if len(first) * len(second) < 4096:
            delta = data.geom_xpos[first, None, :] - data.geom_xpos[second][None, :, :]
            radius = model.geom_rbound[first, None] + model.geom_rbound[second][None, :] + slack
            return np.argwhere(np.einsum('ijk,ijk->ij', delta, delta) <= radius**2)
        body = self.body_ids[right]
        rotation = data.xmat[body].reshape(3, 3)
        query = (data.geom_xpos[first] - data.xpos[body]) @ rotation
        found = []
        for local, maximum, tree in self.buckets[right]:
            # Extra query-only padding covers roundoff in rigid transforms.
            radius = model.geom_rbound[first] + maximum + slack + 1e-9
            candidates = tree.query_ball_point(query, radius, workers=1)
            counts = np.fromiter(map(len, candidates), dtype=int, count=len(first))
            if not counts.sum():
                continue
            left_hits = np.repeat(np.arange(len(first)), counts)
            right_hits = local[np.concatenate(candidates).astype(int)]
            delta = data.geom_xpos[first[left_hits]] - data.geom_xpos[second[right_hits]]
            exact_radius = model.geom_rbound[first[left_hits]] + model.geom_rbound[second[right_hits]] + slack
            keep = np.einsum('ij,ij->i', delta, delta) <= exact_radius**2
            found.append(np.column_stack((left_hits[keep], right_hits[keep])))
        if not found:
            return np.empty((0, 2), dtype=int)
        pairs = np.concatenate(found)
        return pairs[np.lexsort((pairs[:, 1], pairs[:, 0]))]


def contact_graph_possible(counts, members, remaining, quiet_steps, minimum_fraction):
    """Optimistic graph: even every future step cannot recover missing edges."""
    reached = {0}
    edges = [(a, b) for a in range(members) for b in range(a+1, members)
             if (counts.get((a, b), 0) + remaining) / quiet_steps >= minimum_fraction]
    for _ in range(members):
        for a, b in edges:
            if a in reached or b in reached:
                reached.update((a, b))
    return len(reached) == members
