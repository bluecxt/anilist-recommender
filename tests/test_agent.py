"""Unit tests for agent.py guardrails, normalization, ranking, and alias resolution."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from anilist_recommender import agent, config, db as db_module, i18n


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

    def test_similar_hint_tightened(self) -> None:
        self.assertFalse(agent._wants_similar("un anime du genre thriller"))
        self.assertFalse(agent._wants_similar("style cyberpunk"))
        self.assertFalse(agent._wants_similar("I like mystery anime"))
        self.assertTrue(agent._wants_similar("un anime comme Monster"))
        self.assertTrue(agent._wants_similar("quelque chose proche de Frieren"))
        self.assertTrue(agent._wants_similar("un manga similaire à Berserk"))
        self.assertTrue(agent._wants_similar("un titre qui ressemble à Steins;Gate"))
        self.assertTrue(agent._wants_similar("something similar to Pluto"))

    def test_rank_candidates_anti_tags_penalty_bounded(self) -> None:
        settings = _settings()
        base = _cand(1, 5.0)
        one_hit = _cand(2, 5.0)
        one_hit["tags"] = ["Harem"]
        many_hits = _cand(3, 5.0)
        many_hits["genres"] = ["Ecchi"]
        many_hits["tags"] = ["Harem", "Fanservice", "Slapstick", "Nudity"]
        ranked = agent.rank_candidates(
            [base, one_hit, many_hits],
            {},
            False,
            settings,
            anti_tags=["harem", "ecchi", "fanservice", "slapstick", "nudity"],
        )
        by_id = {r["media_id"]: r for r in ranked}
        self.assertAlmostEqual(
            by_id[1]["final_score"] - by_id[2]["final_score"], 0.04, places=3
        )
        self.assertAlmostEqual(
            by_id[1]["final_score"] - by_id[3]["final_score"], 0.12, places=3
        )
        self.assertAlmostEqual(by_id[3]["anti_tag_penalty"], -0.12, places=4)

    def test_inspect_title_returns_full_details(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "test.db"
            conn = db_module.connect(db_path)
            try:
                db_module.reset_schema(conn, embedding_dim=4)
                conn.execute(
                    "INSERT INTO media (id, type, title_romaji, title_english, title_native, "
                    "synonyms, format, status, episodes, average_score, popularity, genres, tags, "
                    "studios, description) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        19,
                        "ANIME",
                        "Monster",
                        "Monster",
                        "モンスター",
                        "[]",
                        "TV",
                        "FINISHED",
                        74,
                        88,
                        300000,
                        '["Drama", "Mystery", "Psychological"]',
                        '["Crime", "Noir"]',
                        '["Madhouse"]',
                        "A brilliant neurosurgeon saves a boy who grows up to be a sociopath.",
                    ),
                )
                conn.execute(
                    "INSERT INTO candidates (media_id, graph_score, planning_bonus, source_pool, "
                    "positive_sources, negative_warnings) VALUES (?,?,?,?,?,?)",
                    (
                        19,
                        4.2,
                        0.0,
                        "DISCOVERY",
                        '[{"media_id": 1, "type": "ANIME", "title_english": "Pluto", "score": 90}]',
                        "[]",
                    ),
                )
                conn.commit()
            finally:
                conn.close()

            settings = _settings()
            settings = config.Settings(**{**settings.__dict__, "db_path": db_path})
            out = agent.execute_tool("inspect_title", {"title": "Monster"}, settings)
            assert isinstance(out, str)
            self.assertIn("Monster", out)
            self.assertIn("Madhouse", out)
            self.assertIn("88/100", out)
            self.assertIn("Pluto", out)
            self.assertIn("neurosurgeon", out)

            missing = agent.execute_tool("inspect_title", {"title": "DoesNotExistXYZ"}, settings)
            assert isinstance(missing, str)
            self.assertIn("DoesNotExistXYZ", missing)

    def test_run_agent_relaxes_once_on_empty_result(self) -> None:
        call_count = 0

        class _FakeCompletions:
            def create(self, **kwargs):
                nonlocal call_count
                call_count += 1
                args = '{"category": "ANIME", "min_length": 999}' if call_count == 1 else '{"category": "ANIME"}'
                tool_call = SimpleNamespace(
                    id=f"call_{call_count}",
                    function=SimpleNamespace(name="search_new_recommendations", arguments=args),
                )
                return SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            message=SimpleNamespace(content="", tool_calls=[tool_call])
                        )
                    ]
                )

        fake_openai_mod = SimpleNamespace(
            OpenAI=lambda **kwargs: SimpleNamespace(
                chat=SimpleNamespace(completions=_FakeCompletions())
            )
        )
        fake_result = [
            {
                "media_id": 42,
                "title": "Relaxed Hit",
                "type": "ANIME",
                "format": "TV",
                "length": "12 eps",
                "final_score": 0.9,
                "semantic_similarity": None,
                "positive_sources": [],
                "negative_warnings": [],
            }
        ]
        settings = _settings()
        with (
            mock.patch.dict("sys.modules", {"openai": fake_openai_mod}),
            mock.patch.object(
                agent, "execute_tool", side_effect=[[], fake_result]
            ) as exec_mock,
            mock.patch.object(agent, "_annotate_search", return_value={}),
        ):
            out = agent.run_agent("un anime rare", settings)
        self.assertEqual(call_count, 2)
        self.assertEqual(exec_mock.call_count, 2)
        self.assertIn("Relaxed Hit", out)

    def test_run_agent_stops_after_single_relaxation_retry(self) -> None:
        call_count = 0

        class _FakeCompletions:
            def create(self, **kwargs):
                nonlocal call_count
                call_count += 1
                tool_call = SimpleNamespace(
                    id=f"call_{call_count}",
                    function=SimpleNamespace(
                        name="search_new_recommendations",
                        arguments='{"category": "ANIME"}',
                    ),
                )
                return SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            message=SimpleNamespace(content="", tool_calls=[tool_call])
                        )
                    ]
                )

        fake_openai_mod = SimpleNamespace(
            OpenAI=lambda **kwargs: SimpleNamespace(
                chat=SimpleNamespace(completions=_FakeCompletions())
            )
        )
        settings = _settings()
        with (
            mock.patch.dict("sys.modules", {"openai": fake_openai_mod}),
            mock.patch.object(agent, "execute_tool", side_effect=[[], []]) as exec_mock,
        ):
            out = agent.run_agent("introuvable", settings)
        self.assertEqual(call_count, 2)
        self.assertEqual(exec_mock.call_count, 2)
        self.assertEqual(out, i18n.t("fr", "no_results"))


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
