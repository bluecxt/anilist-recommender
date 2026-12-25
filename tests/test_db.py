"""Unit tests for db.py (stdlib unittest + temp sqlite-vec DB)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from anilist_recommender import db as db_module, scoring


def _media(media_id: int, *, media_type: str = "ANIME", is_adult: bool = False) -> dict:
    return {
        "id": media_id,
        "type": media_type,
        "title_romaji": f"Media {media_id}",
        "title_english": f"Media {media_id}",
        "title_native": None,
        "synonyms": [],
        "format": "TV" if media_type == "ANIME" else "MANGA",
        "status": "FINISHED",
        "episodes": 12 if media_type == "ANIME" else None,
        "duration": 24 if media_type == "ANIME" else None,
        "chapters": 50 if media_type == "MANGA" else None,
        "volumes": 5 if media_type == "MANGA" else None,
        "country_of_origin": "JP",
        "average_score": 80,
        "popularity": 5000,
        "is_adult": is_adult,
        "genres": ["Action"],
        "tags": ["Philosophy"],
        "studios": [],
        "description": "Test synopsis.",
    }


class TestDbQueries(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.conn = db_module.connect(Path(self._tmp.name) / "test.db")
        db_module.reset_schema(self.conn, embedding_dim=4)

        works = [
            scoring.Work(
                media_id=10,
                media=_media(10),
                status="CURRENT",
                score=80.0,
                progress=5,
                progress_volumes=0,
                repeat=0,
                updated_at=0,
                progress_ratio=0.4,
                weight=0.8,
                z_score=0.2,
                is_favourite=False,
            ),
            scoring.Work(
                media_id=11,
                media=_media(11),
                status="PAUSED",
                score=0.0,
                progress=2,
                progress_volumes=0,
                repeat=0,
                updated_at=0,
                progress_ratio=0.1,
                weight=-0.5,
                z_score=0.0,
                is_favourite=False,
            ),
            scoring.Work(
                media_id=12,
                media=_media(12),
                status="PLANNING",
                score=0.0,
                progress=0,
                progress_volumes=0,
                repeat=0,
                updated_at=0,
                progress_ratio=0.0,
                weight=0.0,
                z_score=0.0,
                is_favourite=False,
            ),
        ]
        # Intentionally insert low-score with smaller id and high-score with larger id
        # to catch any missing ORDER BY.
        candidates = [
            scoring.Candidate(media_id=10, media=_media(10), graph_score=99.0, source_pool="DISCOVERY"),
            scoring.Candidate(media_id=11, media=_media(11), graph_score=88.0, source_pool="DISCOVERY"),
            scoring.Candidate(
                media_id=12, media=_media(12), graph_score=5.0, planning_bonus=1.0, source_pool="PLANNING"
            ),
            scoring.Candidate(media_id=20, media=_media(20), graph_score=10.0, source_pool="DISCOVERY"),
            scoring.Candidate(media_id=50, media=_media(50), graph_score=50.0, source_pool="DISCOVERY"),
            scoring.Candidate(
                media_id=60, media=_media(60, is_adult=True), graph_score=70.0, source_pool="DISCOVERY"
            ),
        ]
        db_module.persist(self.conn, works, candidates, [], [], "tester", "2026-01-01T00:00:00+00:00", "m")
        self.conn.commit()

    def tearDown(self) -> None:
        self.conn.close()
        self._tmp.cleanup()

    def test_search_orders_by_graph_score_and_filters_non_planning_and_adult(self) -> None:
        rows = db_module.search_new_recommendations(
            self.conn, category="ANIME", limit=2, allow_adult=False
        )
        self.assertEqual([r["media_id"] for r in rows], [50, 20])

    def test_top_by_graph_score_excludes_non_planning_and_adult(self) -> None:
        rows = db_module.top_by_graph_score(self.conn, limit=10, media_type="ANIME", allow_adult=False)
        self.assertEqual([r["media_id"] for r in rows], [50, 20, 12])

        rows_adult = db_module.top_by_graph_score(self.conn, limit=10, media_type="ANIME", allow_adult=True)
        self.assertEqual([r["media_id"] for r in rows_adult], [60, 50, 20, 12])

    def test_excluded_from_discovery_ids(self) -> None:
        self.assertEqual(db_module.excluded_from_discovery_ids(self.conn), {10, 11})


if __name__ == "__main__":
    unittest.main()
