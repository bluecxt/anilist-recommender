"""Unit tests for embeddings.py helpers (pure Python — no model download)."""

from __future__ import annotations

import math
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


if __name__ == "__main__":
    unittest.main()
