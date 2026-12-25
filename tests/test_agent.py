"""Unit tests for agent.py guardrails, normalization, ranking, and alias resolution."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from anilist_recommender import agent, config, db as db_module


def _settings() -> config.Settings:
    tmp = Path(tempfile.gettempdir())
    return config.Settings(
        data_dir=tmp,
        db_path=tmp / "unused.db",
        taste_profile_path=tmp / "unused.json",
        username="tester",
        llm_base_url="http://127.0.0.1:8080/v1",
        llm_model="test-model",
        embedding_model="intfloat/multilingual-e5-small",
        embedding_dim=384,
        max_graph_sources=60,
        request_interval=0.0,
        title_language="english",
        language="fr",
        allow_adult=False,
        config_path=None,
    )


def _cand(media_id: int, graph_score: float, avg: int = 80, pop: int = 50000) -> dict:
    return {
        "media_id": media_id,
        "title_romaji": f"Title {media_id}",
        "title_english": f"Title {media_id}",
        "title_native": None,
        "type": "ANIME",
        "format": "TV",
        "country_of_origin": "JP",
        "genres": [],
        "tags": [],
        "description": "",
        "episodes": 12,
        "chapters": None,
        "volumes": None,
        "average_score": avg,
        "popularity": pop,
        "planning_bonus": 0.0,
        "list_updated_at": None,
        "graph_score": graph_score,
        "positive_sources": [],
        "negative_warnings": [],
    }


class TestAgentHelpers(unittest.TestCase):
    def test_adult_hint_does_not_block_adult_protagonist_or_ecchi(self) -> None:
        self.assertFalse(agent._wants_adult("un anime avec un protagoniste adulte"))
        self.assertFalse(agent._wants_adult("un seinen adulte sombre"))
        self.assertFalse(agent._wants_adult("recommend an ecchi comedy"))
        self.assertTrue(agent._wants_adult("un hentai court"))
        self.assertTrue(agent._wants_adult("contenu adulte 18+"))

    def test_negation_hint_avoids_romaji_no_false_positive(self) -> None:
        self.assertFalse(agent._has_negation("un anime comme Oshi no Ko"))
        self.assertFalse(agent._has_negation("Shingeki no Kyojin"))
        self.assertFalse(agent._has_negation("je n'ai pas d'idée"))
        self.assertTrue(agent._has_negation("un thriller sans romance"))
        self.assertTrue(agent._has_negation("no harem please"))

    def test_normalize_category(self) -> None:
        self.assertEqual(agent._normalize_category("anime"), "ANIME")
        self.assertEqual(agent._normalize_category("manhua"), "MANHWA")
        self.assertEqual(agent._normalize_category("LN"), "LIGHT_NOVEL")
        self.assertEqual(agent._normalize_category("unknown_cat"), "ANIME")

    def test_rank_candidates_tie_breaks_zero_graph_equally(self) -> None:
        settings = _settings()
        rows = [_cand(1, 0.0), _cand(2, 0.0), _cand(3, 0.0), _cand(4, 10.0)]
        ranked = agent.rank_candidates(rows, {}, False, settings)
        zeros = [r["final_score"] for r in ranked if r["media_id"] in (1, 2, 3)]
        self.assertEqual(zeros[0], zeros[1])
        self.assertEqual(zeros[1], zeros[2])
        self.assertGreater(ranked[0]["final_score"], zeros[0])

    def test_rank_candidates_normalizes_narrow_e5_cosine_cone(self) -> None:
        settings = _settings()
        rows = [_cand(1, 0.0), _cand(2, 0.0)]
        # Narrow E5-like cone [0.76, 0.88] should still produce a meaningful gap.
        sims = {1: 0.76, 2: 0.88}
        ranked = agent.rank_candidates(rows, sims, True, settings)
        self.assertEqual(ranked[0]["media_id"], 2)
        self.assertAlmostEqual(ranked[0]["final_score"] - ranked[1]["final_score"], 0.30, places=3)

    def test_jev_p_yes_handles_one_sided_high_confidence(self) -> None:
        class _FakeCompletions:
            def create(self, **kwargs):
                tok = SimpleNamespace(token=" Y", logprob=-0.02)
                return SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            logprobs=SimpleNamespace(
                                content=[SimpleNamespace(top_logprobs=[tok])]
                            ),
                            message=SimpleNamespace(content="Y"),
                        )
                    ]
                )

        fake_client = SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions()))
        p = agent._jev_p_yes(
            fake_client,
            _settings(),
            "no romance",
            "No romance?",
            {"title": "X", "genres": [], "tags": [], "description": ""},
        )
        self.assertGreater(p, 0.95)


class TestAliasWordBoundaryAndNonMutation(unittest.TestCase):
    def test_alias_requires_word_boundary_and_preserves_genres_tags(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            conn = db_module.connect(Path(tmp) / "test.db")
            try:
                db_module.reset_schema(conn, embedding_dim=4)
                conn.execute(
                    "INSERT INTO media (id, type, title_romaji, title_english, title_native, "
                    "synonyms, genres, tags, description) VALUES (?,?,?,?,?,?,?,?,?)",
                    (
                        1,
                        "ANIME",
                        "Air",
                        "Air",
                        None,
                        '["Air TV"]',
                        '["Drama"]',
                        '["Tragedy"]',
                        "Summer drama.",
                    ),
                )
                conn.commit()
                # "scolaire" contains "air" as substring — must NOT match "Air"!
                self.assertIsNone(db_module.resolve_media_by_alias(conn, "un anime scolaire"))
                # Exact word match with both short "Air" and longer "Air TV" must keep genres/tags.
                hit = db_module.resolve_media_by_alias(conn, "comme Air TV")
                self.assertIsNotNone(hit)
                assert hit is not None
                self.assertEqual(hit["genres"], ["Drama"])
                self.assertEqual(hit["tags"], ["Tragedy"])
            finally:
                conn.close()


if __name__ == "__main__":
    unittest.main()
