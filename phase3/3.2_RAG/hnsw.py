"""A small, static HNSW index implemented with NumPy and Python heaps.

Reference: Malkov & Yashunin, https://arxiv.org/abs/1603.09320.
No FAISS/hnswlib, exhaustive-search fallback, persistence, or deletion.
"""

from __future__ import annotations

from dataclasses import dataclass
import heapq
import math
from typing import Callable

import numpy as np


@dataclass
class SearchResult:
    ids: list[int]
    scores: list[float]
    distance_evaluations: int


class HNSWIndex:
    """Cosine HNSW over unit vectors; row number is the stable vector ID."""

    def __init__(
        self, vectors: np.ndarray, *, m: int = 8,
        ef_construction: int = 64, ef_search: int = 32, seed: int = 42,
    ):
        matrix = np.array(vectors, dtype=np.float32, copy=True)
        if matrix.ndim != 2 or matrix.shape[1] == 0:
            raise ValueError("vectors must have shape (N, dimensions), dimensions > 0")
        if not np.isfinite(matrix).all():
            raise ValueError("vectors must be finite")
        if not np.allclose(np.linalg.norm(matrix, axis=1), 1, atol=1e-5):
            raise ValueError("HNSW requires L2-normalized vectors")
        if m < 2 or ef_construction < m or ef_search < 1:
            raise ValueError("Require m >= 2, ef_construction >= m, ef_search >= 1")
        matrix.flags.writeable = False
        self.vectors = matrix
        self.m = m
        self.ef_construction = ef_construction
        self.ef_search = ef_search
        self.seed = seed
        self.graph: list[dict[int, list[int]]] = []
        self.levels: list[int] = []
        self.entry_point: int | None = None
        self.max_level = -1
        rng = np.random.default_rng(seed)
        for node in range(len(matrix)):
            level = int(-math.log(max(float(rng.random()), 1e-12)) / math.log(m))
            self._insert(node, level)

    def _distances(self, query: np.ndarray) -> tuple[Callable[[int], float], dict[int, float]]:
        cache: dict[int, float] = {}

        def distance(node: int) -> float:
            if node not in cache:
                cache[node] = 1.0 - float(self.vectors[node] @ query)
            return cache[node]

        return distance, cache

    def _greedy(self, entry: int, level: int, distance: Callable[[int], float]) -> int:
        current = entry
        while True:
            best = min(
                [current, *self.graph[level][current]],
                key=lambda node: (distance(node), node),
            )
            if best == current:
                return current
            current = best

    def _search_layer(
        self, entries: list[int], ef: int, level: int,
        distance: Callable[[int], float],
    ) -> list[tuple[float, int]]:
        visited = set(entries)
        candidates = [(distance(node), node) for node in visited]
        heapq.heapify(candidates)
        # Negate both fields so the worst (distance, ID) is at the root.
        best = [(-dist, -node) for dist, node in candidates]
        heapq.heapify(best)
        while len(best) > ef:
            heapq.heappop(best)
        while candidates:
            candidate = heapq.heappop(candidates)
            worst = (-best[0][0], -best[0][1])
            if len(best) >= ef and candidate > worst:
                break
            for neighbor in self.graph[level][candidate[1]]:
                if neighbor in visited:
                    continue
                visited.add(neighbor)
                pair = (distance(neighbor), neighbor)
                worst = (-best[0][0], -best[0][1])
                if len(best) < ef or pair < worst:
                    heapq.heappush(candidates, pair)
                    heapq.heappush(best, (-pair[0], -pair[1]))
                    if len(best) > ef:
                        heapq.heappop(best)
        return sorted((-dist, -node) for dist, node in best)

    def _select_neighbors(self, candidates: list[tuple[float, int]], limit: int) -> list[int]:
        """Diversify neighbors, then fill unused slots with the nearest rejected nodes."""
        selected: list[int] = []
        rejected: list[int] = []
        for distance, node in sorted(candidates):
            if all(
                1.0 - float(self.vectors[node] @ self.vectors[other]) >= distance
                for other in selected
            ):
                selected.append(node)
                if len(selected) == limit:
                    return selected
            else:
                rejected.append(node)
        return selected + rejected[:limit - len(selected)]

    def _insert(self, node: int, level: int) -> None:
        self.levels.append(level)
        while len(self.graph) <= level:
            self.graph.append({})
        for layer in range(level + 1):
            self.graph[layer][node] = []
        if self.entry_point is None:
            self.entry_point, self.max_level = node, level
            return

        distance, _ = self._distances(self.vectors[node])
        entry = self.entry_point
        for layer in range(self.max_level, level, -1):
            entry = self._greedy(entry, layer, distance)
        entries = [entry]
        for layer in range(min(level, self.max_level), -1, -1):
            candidates = self._search_layer(entries, self.ef_construction, layer, distance)
            neighbors = self._select_neighbors(candidates, self.m)
            self.graph[layer][node] = neighbors
            for neighbor in neighbors:
                links = self.graph[layer][neighbor]
                links.append(node)
                limit = 2 * self.m if layer == 0 else self.m
                if len(links) > limit:
                    ranked = [
                        (1.0 - float(self.vectors[neighbor] @ self.vectors[other]), other)
                        for other in links
                    ]
                    self.graph[layer][neighbor] = self._select_neighbors(ranked, limit)
            entries = [candidate for _, candidate in candidates]
        if level > self.max_level:
            self.entry_point, self.max_level = node, level

    def search(self, query: np.ndarray, top_k: int = 5) -> SearchResult:
        query = np.asarray(query, dtype=np.float32)
        if query.shape != (self.vectors.shape[1],) or not np.isfinite(query).all():
            raise ValueError("query must be a finite vector with the indexed dimension")
        if not np.isclose(np.linalg.norm(query), 1, atol=1e-5):
            raise ValueError("query must be L2-normalized")
        if top_k < 1:
            raise ValueError("top_k must be positive")
        if self.entry_point is None:
            return SearchResult([], [], 0)
        distance, cache = self._distances(query)
        entry = self.entry_point
        for layer in range(self.max_level, 0, -1):
            entry = self._greedy(entry, layer, distance)
        ranked = self._search_layer([entry], max(top_k, self.ef_search), 0, distance)[:top_k]
        return SearchResult(
            [node for _, node in ranked], [1.0 - dist for dist, _ in ranked], len(cache),
        )
