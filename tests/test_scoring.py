"""Unit tests for scoring.py (stdlib unittest — no extra test deps required)."""

from __future__ import annotations

import math
import unittest

from anilist_recommender import scoring


def _media(
    media_id: int,
    *,
    media_type: str = "ANIME",
    title: str = "Title",
    tags: list[str] | None = None,
    genres: list[str] | None = None,
    is_adult: bool = False,
) -> dict:
    return {
        "id": media_id,
        "type": media_type,
        "title_romaji": title,
        "title_english": title,
        "title_native": None,
        "synonyms": [],
        "format": "TV" if media_type == "ANIME" else "MANGA",
        "status": "FINISHED",
        "episodes": 12 if media_type == "ANIME" else None,
        "duration": 24 if media_type == "ANIME" else None,
        "chapters": 100 if media_type == "MANGA" else None,
        "volumes": 10 if media_type == "MANGA" else None,
        "country_of_origin": "JP",
        "average_score": 80,
        "popularity": 10000,
        "is_adult": is_adult,
        "genres": genres or [],
        "tags": tags or [],
        "tag_ranks": {},
        "studios": [],
        "description": "",
    }


def _work(
    media_id: int,
    *,
    status: str = "COMPLETED",
    weight: float = 1.0,
    score: float = 85.0,
    tags: list[str] | None = None,
    media_type: str = "ANIME",
) -> scoring.Work:
    return scoring.Work(
        media_id=media_id,
        media=_media(media_id, media_type=media_type, title=f"Work {media_id}", tags=tags),
        status=status,
        score=score,
        progress=12,
        progress_volumes=0,
        repeat=0,
        updated_at=0,
        progress_ratio=1.0 if status == "COMPLETED" else 0.5,
        weight=weight,
        z_score=0.5,
        is_favourite=False,
    )


class TestComputeGraphScores(unittest.TestCase):
    def test_excludes_all_non_planning_statuses_from_discovery(self) -> None:
        works = [
            _work(1, status="COMPLETED", weight=2.0),
            _work(2, status="CURRENT", weight=1.0),
            _work(3, status="PAUSED", weight=0.1),
            _work(4, status="REPEATING", weight=2.0),
            _work(5, status="DROPPED", weight=-2.0),
            _work(6, status="PLANNING", weight=0.0),
        ]
        rec_edges = [
            (1, 10, _media(2, title="Current")),
            (1, 10, _media(3, title="Paused")),
            (1, 10, _media(4, title="Repeating")),
            (1, 10, _media(5, title="Dropped")),
            (1, 10, _media(6, title="Planning")),
            (1, 10, _media(99, title="Unseen")),
        ]
        candidates = scoring.compute_graph_scores(works, rec_edges)
        ids = {c.media_id for c in candidates}
        self.assertEqual(ids, {6, 99})
        by_id = {c.media_id: c for c in candidates}
        self.assertEqual(by_id[6].source_pool, "BOTH")
        self.assertEqual(by_id[99].source_pool, "DISCOVERY")

    def test_hub_popularity_damping_curbs_mega_hits(self) -> None:
        works = [_work(1, status="COMPLETED", weight=2.0)]
        niche = _media(10, title="Niche")
        niche["popularity"] = 1000
        mega = _media(11, title="MegaHit")
        mega["popularity"] = 100000
        rec_edges = [
            (1, 10, niche),
            (1, 10, mega),
        ]
        by_id = {c.media_id: c for c in scoring.compute_graph_scores(works, rec_edges)}
        expected_niche = 2.0 * math.log1p(10.0)
        expected_mega = expected_niche / (1.0 + 0.15 * math.log10(100.0))
        self.assertAlmostEqual(by_id[10].graph_score, expected_niche)
        self.assertAlmostEqual(by_id[11].graph_score, expected_mega)
        self.assertGreater(by_id[10].graph_score, by_id[11].graph_score)
        self.assertGreater(by_id[11].graph_score, 0.0)


class TestAmortizeContributions(unittest.TestCase):
    def test_damps_same_franchise_by_inv_sqrt_rank(self) -> None:
        contribs = [(10, 4.0), (11, 2.0), (20, 3.0)]
        root_of = {10: 10, 11: 10, 20: 20}
        result = dict(scoring.amortize_contributions(contribs, root_of))
        self.assertAlmostEqual(result[10], 4.0)
        self.assertAlmostEqual(result[11], 2.0 / math.sqrt(2.0))
        self.assertAlmostEqual(result[20], 3.0)


class TestPrequelGatekeeping(unittest.TestCase):
    def test_gates_orphan_sequel_and_transfers_score_to_root(self) -> None:
        works = [_work(1, status="COMPLETED", weight=2.0)]
        c_root = scoring.Candidate(media_id=10, media=_media(10, title="S1"), graph_score=5.0)
        c_seq = scoring.Candidate(media_id=11, media=_media(11, title="S2"), graph_score=3.0)
        prequel_of = {11: 10}
        survivors = scoring.apply_prequel_gatekeeping(works, [c_root, c_seq], prequel_of, {})
        self.assertEqual([c.media_id for c in survivors], [10])
        self.assertAlmostEqual(survivors[0].graph_score, 8.0)

    def test_multi_hop_transfer_amortizes_same_franchise_sources(self) -> None:
        works = [
            _work(1, status="COMPLETED", weight=2.0),
            _work(2, status="COMPLETED", weight=2.0),
        ]
        c_root = scoring.Candidate(media_id=10, media=_media(10, title="S1"), graph_score=1.0)
        c_seq = scoring.Candidate(
            media_id=11,
            media=_media(11, title="S2"),
            graph_score=0.0,
            positive_sources=[
                {"media_id": 1, "weight": 2.0, "rating": 10},
                {"media_id": 2, "weight": 2.0, "rating": 10},
            ],
        )
        # Sources 1 and 2 belong to the same franchise (2 is sequel of 1).
        prequel_of = {11: 10, 2: 1}
        survivors = scoring.apply_prequel_gatekeeping(works, [c_root, c_seq], prequel_of, {})
        self.assertEqual([c.media_id for c in survivors], [10])
        contrib = 2.0 * math.log1p(10.0)
        expected = 1.0 + contrib + contrib / math.sqrt(2.0)
        self.assertAlmostEqual(survivors[0].graph_score, expected)


class TestBuildTasteProfileAntiTags(unittest.TestCase):
    def test_anti_tags_rank_by_lift_not_raw_frequency(self) -> None:
        # "Common" appears in every single work (liked and disliked equally).
        # "Hated" appears only in disliked/dropped works.
        works = [
            _work(1, status="COMPLETED", weight=2.0, tags=["Common", "Loved"]),
            _work(2, status="COMPLETED", weight=1.5, tags=["Common", "Loved"]),
            _work(3, status="COMPLETED", weight=1.0, tags=["Common"]),
            _work(4, status="COMPLETED", weight=1.0, tags=["Common"]),
            _work(5, status="COMPLETED", weight=1.0, tags=["Common"]),
            _work(6, status="DROPPED", weight=-2.0, tags=["Common", "Hated"]),
            _work(7, status="DROPPED", weight=-1.5, tags=["Common", "Hated"]),
            _work(8, status="COMPLETED", weight=-0.8, tags=["Common", "Hated"]),
        ]
        profile = scoring.build_taste_profile("tester", works, {})
        anti_names = [item["name"] for item in profile["anti_tags"]]
        self.assertIn("Hated", anti_names)
        self.assertNotIn("Loved", anti_names)
        self.assertNotIn("Common", anti_names)
        self.assertGreater(profile["anti_tags"][0]["lift"], 1.0)

    def test_tag_ranks_weight_central_tags_higher(self) -> None:
        w = _work(1, status="COMPLETED", weight=2.0, tags=["Central", "Minor"])
        w.media["tag_ranks"] = {"Central": 95, "Minor": 20}
        profile = scoring.build_taste_profile("tester", [w], {})
        scores = {item["name"]: item["score"] for item in profile["top_tags"]}
        self.assertAlmostEqual(scores["Central"], round(2.0 * 0.95, 2))
        self.assertAlmostEqual(scores["Minor"], round(2.0 * 0.2, 2))
        self.assertGreater(scores["Central"], scores["Minor"])


if __name__ == "__main__":
    unittest.main()
