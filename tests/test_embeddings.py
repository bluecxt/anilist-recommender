"""Unit tests for embeddings.py helpers (pure Python — no model download)."""

from __future__ import annotations

import json
import math
import sqlite3
import unittest

from anilist_recommender import embeddings


class TestTasteVectorAndMMR(unittest.TestCase):
    def test_compute_taste_vector_subtracts_negative_centroid(self) -> None:
        items = [
            ([1.0, 0.0], 2.0),
            ([0.0, 1.0], -2.0),
        ]
        vec = embeddings.compute_taste_vector(items, negative_scale=0.5)
        self.assertIsNotNone(vec)
        assert vec is not None
        norm = math.sqrt(sum(x * x for x in vec))
        self.assertAlmostEqual(norm, 1.0, places=6)
        self.assertGreater(vec[0], 0.0)
        self.assertLess(vec[1], 0.0)

    def test_compute_taste_vector_returns_none_without_positives(self) -> None:
        self.assertIsNone(embeddings.compute_taste_vector([([1.0, 0.0], -1.0)]))

    def test_mmr_rerank_diversifies_and_caps_franchise(self) -> None:
        items = [
            {"media_id": 1, "final_score": 1.0},
            {"media_id": 2, "final_score": 0.99},  # same franchise as 1
            {"media_id": 3, "final_score": 0.95},  # identical vector to 1
            {"media_id": 4, "final_score": 0.90},  # orthogonal (diverse)
        ]
        vectors = {
            1: [1.0, 0.0],
            2: [1.0, 0.0],
            3: [1.0, 0.0],
            4: [0.0, 1.0],
        }
        root_of = {1: 100, 2: 100, 3: 300, 4: 400}
        result = embeddings.mmr_rerank(
            items, vectors, root_of, limit=2, lambda_param=0.72, max_per_franchise=1
        )
        # First pick is #1 (highest score); second pick should be #4 (orthogonal)
        # rather than #2 (capped franchise) or #3 (redundant vector).
        self.assertEqual([r["media_id"] for r in result], [1, 4])


class TestTasteClusters(unittest.TestCase):
    def test_compute_taste_clusters_empty_without_positives(self) -> None:
        self.assertEqual(embeddings.compute_taste_clusters([([1.0, 0.0], -1.0)]), [])

    def test_compute_taste_clusters_separates_orthogonal_groups(self) -> None:
        # 24 positive items -> k = min(4, max(1, 24 // 12)) = 2
        items = [([1.0, 0.0], 1.0)] * 12 + [([0.0, 1.0], 1.0)] * 12
        items.append(([-1.0, -1.0], -2.0))  # negative ignored
        clusters = embeddings.compute_taste_clusters(items, max_k=4, max_iter=15)
        self.assertEqual(len(clusters), 2)
        for c in clusters:
            self.assertAlmostEqual(math.sqrt(sum(x * x for x in c)), 1.0, places=6)
        # Centroids should recover the two axes (order may vary).
        sorted_c = sorted(clusters, key=lambda c: c[0])
        self.assertAlmostEqual(sorted_c[0][1], 1.0, places=6)
        self.assertAlmostEqual(sorted_c[1][0], 1.0, places=6)

    def test_load_taste_clusters_and_max_cluster_similarities(self) -> None:
        conn = sqlite3.connect(":memory:")
        conn.row_factory = sqlite3.Row
        conn.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT)")
        conn.execute(
            "CREATE TABLE embedding_cache (media_id INTEGER, model TEXT, vector TEXT)"
        )
        conn.execute(
            "INSERT INTO meta (key, value) VALUES (?, ?)",
            ("taste_clusters_anime", json.dumps([[1.0, 0.0], [0.0, 1.0]])),
        )
        conn.execute(
            "INSERT INTO meta (key, value) VALUES (?, ?)",
            ("taste_clusters", json.dumps([[0.5, 0.5]])),
        )
        conn.executemany(
            "INSERT INTO embedding_cache (media_id, model, vector) VALUES (?, ?, ?)",
            [
                (1, "m", json.dumps([1.0, 0.0])),
                (2, "m", json.dumps([0.0, 1.0])),
                (3, "m", json.dumps([-1.0, -1.0])),
            ],
        )
        loaded_anime = embeddings.load_taste_clusters(conn, media_type="ANIME")
        self.assertEqual(loaded_anime, [[1.0, 0.0], [0.0, 1.0]])
        loaded_fallback = embeddings.load_taste_clusters(conn, media_type="MANGA")
        self.assertEqual(loaded_fallback, [[0.5, 0.5]])
        sims = embeddings.max_cluster_similarities(conn, loaded_anime, [1, 2, 3], model="m")
        self.assertAlmostEqual(sims[1], 1.0)
        self.assertAlmostEqual(sims[2], 1.0)
        self.assertAlmostEqual(sims[3], 0.0)
        conn.close()


if __name__ == "__main__":
    unittest.main()
