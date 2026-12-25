"""Unit tests for db.py (stdlib unittest + temp sqlite-vec DB)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from anilist_recommender import db as db_module, scoring


def _media(
    media_id: int,
    *,
    media_type: str = "ANIME",
    is_adult: bool = False,
    season_year: int | None = 2020,
    popularity: int = 5000,
    studios: list[str] | None = None,
    tag_ranks: dict[str, int] | None = None,
    prequel_id: int | None = None,
) -> dict:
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
        "popularity": popularity,
        "is_adult": is_adult,
        "genres": ["Action"],
        "tags": ["Philosophy"],
        "tag_ranks": tag_ranks or {},
        "studios": studios or [],
        "description": "Test synopsis.",
        "season_year": season_year,
        "prequel_id": prequel_id,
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
            scoring.Candidate(
                media_id=20,
                media=_media(20, season_year=2015, popularity=12000, studios=["Madhouse"], tag_ranks={"Philosophy": 85}),
                graph_score=10.0,
                source_pool="DISCOVERY",
            ),
            scoring.Candidate(
                media_id=50,
                media=_media(50, season_year=2023, popularity=2000, studios=["Kyoto Animation"], tag_ranks={"Philosophy": 90}),
                graph_score=50.0,
                source_pool="DISCOVERY",
            ),
            scoring.Candidate(
                media_id=60, media=_media(60, is_adult=True), graph_score=70.0, source_pool="DISCOVERY"
            ),
        ]
        db_module.reset_schema(self.conn, embedding_dim=4)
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

    def test_dismissed_lifecycle_and_exclusion(self) -> None:
        db_module.dismiss_media(self.conn, 50, "Media 50")
        self.conn.commit()

        self.assertEqual(db_module.dismissed_ids(self.conn), {50})
        listed = db_module.list_dismissed(self.conn)
        self.assertEqual(len(listed), 1)
        self.assertEqual(listed[0]["media_id"], 50)
        self.assertEqual(listed[0]["title"], "Media 50")

        self.assertEqual(
            [r["media_id"] for r in db_module.search_new_recommendations(self.conn, category="ANIME")],
            [20, 12],
        )
        self.assertEqual(
            [r["media_id"] for r in db_module.top_by_graph_score(self.conn, limit=10, media_type="ANIME")],
            [20, 12],
        )

        # Also test planning_candidates exclusion.
        db_module.dismiss_media(self.conn, 12, "Media 12")
        self.conn.commit()
        self.assertEqual(db_module.planning_candidates(self.conn, "ANIME"), [])

        # Persists across reset_schema.
        db_module.reset_schema(self.conn, embedding_dim=4)
        self.assertEqual(db_module.dismissed_ids(self.conn), {50, 12})

        self.assertTrue(db_module.undismiss_media(self.conn, 50))
        self.assertFalse(db_module.undismiss_media(self.conn, 50))
        self.assertEqual(db_module.dismissed_ids(self.conn), {12})

    def test_search_filters_and_limit_none(self) -> None:
        all_rows = db_module.search_new_recommendations(self.conn, category="ANIME", limit=None)
        self.assertEqual([r["media_id"] for r in all_rows], [50, 20, 12])

        by_year = db_module.search_new_recommendations(
            self.conn, category="ANIME", min_year=2020, max_year=2023, limit=None
        )
        self.assertEqual([r["media_id"] for r in by_year], [50, 12])

        by_studio = db_module.search_new_recommendations(
            self.conn, category="ANIME", studio="kyoto", limit=None
        )
        self.assertEqual([r["media_id"] for r in by_studio], [50])
        self.assertEqual(by_studio[0]["studios"], ["Kyoto Animation"])
        self.assertEqual(by_studio[0]["season_year"], 2023)
        self.assertEqual(by_studio[0]["tag_ranks"], {"Philosophy": 90})

        by_pop = db_module.search_new_recommendations(
            self.conn, category="ANIME", max_popularity=5000, limit=None
        )
        self.assertEqual([r["media_id"] for r in by_pop], [50, 12])

    def test_gate_sql_allows_repeating_prequel(self) -> None:
        works = [
            scoring.Work(
                media_id=100,
                media=_media(100),
                status="REPEATING",
                score=90.0,
                progress=12,
                progress_volumes=0,
                repeat=1,
                updated_at=0,
                progress_ratio=1.0,
                weight=1.2,
                z_score=1.0,
                is_favourite=False,
            ),
            scoring.Work(
                media_id=101,
                media=_media(101),
                status="CURRENT",
                score=70.0,
                progress=3,
                progress_volumes=0,
                repeat=0,
                updated_at=0,
                progress_ratio=0.25,
                weight=0.5,
                z_score=0.0,
                is_favourite=False,
            ),
        ]
        candidates = [
            scoring.Candidate(
                media_id=200,
                media=_media(200, prequel_id=100),
                graph_score=40.0,
                source_pool="DISCOVERY",
            ),
            scoring.Candidate(
                media_id=201,
                media=_media(201, prequel_id=101),
                graph_score=60.0,
                source_pool="DISCOVERY",
            ),
        ]
        db_module.reset_schema(self.conn, embedding_dim=4)
        db_module.persist(self.conn, works, candidates, [], [], "tester", "2026-01-01T00:00:00+00:00", "m")
        self.conn.commit()

        rows = db_module.search_new_recommendations(self.conn, category="ANIME", limit=None)
        ids = [r["media_id"] for r in rows]
        self.assertIn(200, ids)
        self.assertNotIn(201, ids)


if __name__ == "__main__":
    unittest.main()
