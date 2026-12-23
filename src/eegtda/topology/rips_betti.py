"""Betti-1 of a Vietoris-Rips complex at ONE scale, exact over GF(2), without ripser.

The secure environment has no persistent-homology package, and the delay-embedding readout needs
only the number of loops at one distance. The flag complex of the neighbour graph is shrunk with
moves that keep its homotopy type, then beta1 is read off with linear algebra:
  1. a vertex v is removed when some neighbour w is adjacent to everything v is adjacent to
     (N[v] inside N[w], strong collapse; Barmak and Minian 2012);
  2. an edge uv is removed when some third vertex w is adjacent to u, v and all their common
     neighbours (edge collapse; Boissonnat and Pritam 2020);
  3. what is left: beta1 = E - V + C - rank(d2), with rank(d2) over the triangles. Each edge first
     takes one triangle in which it is the last edge (independent by construction), so only the
     other triangles need elimination.
One pass of step 2 is the fastest; any number of passes gives the same answer.
Neighbourhoods are Python integers used as bit sets. tests/test_delay.py compares with ripser.
"""

from __future__ import annotations

import numpy as np


def _bits(m: int):
    while m:
        low = m & -m
        yield low.bit_length() - 1
        m ^= low


def neighbour_sets(adj: np.ndarray) -> list[int]:
    """Closed neighbourhoods (each vertex counts as its own neighbour) as bit sets."""
    a = np.asarray(adj, dtype=bool) | np.eye(len(adj), dtype=bool)
    packed = np.packbits(a, axis=1, bitorder="little")
    return [int.from_bytes(r.tobytes(), "little") for r in packed]


def _drop_vertices(g: dict[int, int], todo: set[int]) -> None:
    while todo:
        v = todo.pop()
        if v not in g:
            continue
        nv = g[v]
        others = nv & ~(1 << v)
        for w in _bits(others):
            if nv & ~g[w] == 0:
                for u in _bits(others):
                    g[u] &= ~(1 << v)
                    todo.add(u)
                del g[v]
                break


def _drop_edges(g: dict[int, int]) -> set[int]:
    changed: set[int] = set()
    for u in list(g):
        for v in _bits(g[u] >> (u + 1) << (u + 1)):
            common = g[u] & g[v]
            for w in _bits(common & ~(1 << u) & ~(1 << v)):
                if common & ~g[w] == 0:
                    g[u] &= ~(1 << v)
                    g[v] &= ~(1 << u)
                    changed.update((u, v))
                    break
    return changed


def collapse(nb: list[int]) -> dict[int, int]:
    """Closed neighbourhoods of the vertices left after vertex and edge collapses."""
    g = dict(enumerate(nb))
    _drop_vertices(g, set(g))
    _drop_vertices(g, _drop_edges(g))
    return g


def betti1(adj: np.ndarray) -> int:
    """beta1 over GF(2) of the flag complex of a symmetric boolean adjacency matrix."""
    g = collapse(neighbour_sets(adj))
    edges = [(u, v) for v in sorted(g) for u in _bits(g[v] & ((1 << v) - 1))]  # u < v
    index = {e: i for i, e in enumerate(edges)}
    parent = {v: v for v in g}

    def root(v: int) -> int:
        while parent[v] != v:
            parent[v] = parent[parent[v]]
            v = parent[v]
        return v

    cycles = 0
    for u, v in edges:
        a, b = root(u), root(v)
        if a == b:
            cycles += 1
        else:
            parent[a] = b
    pivots: dict[int, int] = {}
    rest = []
    for (u, v), i in index.items():
        first = True
        for w in _bits(g[u] & g[v] & ((1 << u) - 1)):  # triangle w < u < v: uv is its last edge
            col = (1 << i) ^ (1 << index[(w, v)]) ^ (1 << index[(w, u)])
            if first:
                pivots[i + 1] = col
                first = False
            else:
                rest.append(col)
    for col in rest:
        if len(pivots) == cycles:
            break
        while col:
            p = col.bit_length()
            if p not in pivots:
                pivots[p] = col
                break
            col ^= pivots[p]
    return cycles - len(pivots)
