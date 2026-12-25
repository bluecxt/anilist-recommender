"""Typer + rich CLI (V2): sync, profile, sequels, explain, ask, chat."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import re
import time
from datetime import datetime, timezone

import typer
from rich.console import Console
from rich.progress import (
    BarColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
)
from rich.prompt import Prompt
from rich.table import Table

from . import agent, db as db_module, embeddings, graphql_client as gc, scoring
from .config import get_settings, Settings, pick_title

logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def _set_log_level(verbose: bool) -> None:
    """Show transient AniList rate-limit/retry logs only when `--verbose` is set."""
    logging.getLogger().setLevel(logging.INFO if verbose else logging.WARNING)

app = typer.Typer(
    name="anilist-rec",
    help="Local AniList anime/manga/LN/manhwa recommender (llama-server + sqlite-vec).",
    no_args_is_help=True,
)
console = Console()

_RELATION_TYPE_MAP: dict[str, list[str]] = {
    "SEQUEL": ["SEQUEL"],
    "SIDE_STORY": ["SIDE_STORY", "SPIN_OFF"],
    "ADAPTATION": ["ADAPTATION", "SOURCE"],
    "ALL": ["SEQUEL", "SIDE_STORY", "SPIN_OFF", "ADAPTATION", "SOURCE"],
}


# --------------------------------------------------------------------------- sync


async def _sync(username: str, settings: Settings) -> None:
    client = gc.AniListClient(min_interval=settings.request_interval)
    try:
        with console.status("[cyan]Fetching AniList profile & lists…[/cyan]"):
            user = await client.fetch_user_profile(username)
            anime_entries = await client.fetch_media_list(username, "ANIME")
            manga_entries = await client.fetch_media_list(username, "MANGA")
        entries = anime_entries + manga_entries
        fav_ids = await client.fetch_all_favourite_ids(username, user)
        stats = gc.user_statistics(user)

        works = scoring.build_works(entries, fav_ids, stats)
        works_by_id = {w.media_id: w for w in works}

        # Open DB briefly to reuse fresh `relations_cache` entries (greatly cuts
        # AniList API calls on incremental syncs).
        cached_relations: dict[int, list[tuple[int, str, dict]]] = {}
        if settings.db_path.exists():
            cache_conn = db_module.connect(settings.db_path)
            try:
                all_engaged = [w.media_id for w in works if w.status != "PLANNING"]
                cached_relations = db_module.load_relations_cache(cache_conn, all_engaged)
            except Exception:
                cached_relations = {}
            finally:
                cache_conn.close()

        async def _fetch_relations_with_cache(
            ids_to_get: list[int], label: str
        ) -> tuple[list[tuple[int, str, dict]], dict[int, list[tuple[str, dict]]]]:
            edges_out: list[tuple[int, str, dict]] = []
            missing: list[int] = []
            for mid in ids_to_get:
                hit = cached_relations.get(mid)
                if hit is not None:
                    edges_out.extend(hit)
                else:
                    missing.append(mid)
            newly_fetched: dict[int, list[tuple[str, dict]]] = {}
            if missing:
                console.print(
                    f"[cyan]Fetching {label} relations for {len(missing)} works "
                    f"({len(ids_to_get) - len(missing)} cached)…[/cyan]"
                )
                chunk_size = 32
                with Progress(
                    SpinnerColumn(), TextColumn("[progress.description]{task.description}"),
                    BarColumn(), TextColumn("{task.completed}/{task.total}"), TimeElapsedColumn(),
                ) as progress:
                    task = progress.add_task(f"Relations ({label})", total=len(missing))
                    for start in range(0, len(missing), chunk_size):
                        chunk = missing[start : start + chunk_size]
                        chunk_edges: list[tuple[int, str, dict]] = []
                        try:
                            chunk_edges = await client.fetch_relations_chunk(chunk)
                        except gc.AniListError as exc:
                            logger.info("relations chunk failed (%s) — retrying one-by-one", exc)
                            for media_id in chunk:
                                try:
                                    chunk_edges.extend(await client.fetch_relations_chunk([media_id]))
                                except gc.AniListError as exc2:
                                    logger.info("relations for #%s failed: %s", media_id, exc2)
                        edges_out.extend(chunk_edges)
                        for mid in chunk:
                            newly_fetched.setdefault(mid, [])
                        for src_id, rel_type, node in chunk_edges:
                            newly_fetched.setdefault(int(src_id), []).append((rel_type, node))
                        progress.advance(task, len(chunk))
            return edges_out, newly_fetched

        # --- 1. franchise relations for engaged works FIRST so we can diversify
        # the collaborative graph budget across franchise roots.
        engaged_ids = [w.media_id for w in works if w.status != "PLANNING"]
        relation_edges, newly_fetched_rel = await _fetch_relations_with_cache(engaged_ids, "engaged")
        prequel_of_eng, parent_of_eng, _ = scoring.build_relation_maps(relation_edges)

        # --- 2. collaborative graph (diversified top-N sources: <=2 per franchise
        # root, <=20% negative sources so drops never starve positive discovery)
        sources = [w for w in works if w.status != "PLANNING"]
        max_sources = settings.max_graph_sources
        max_neg = max(2, int(max_sources * 0.2))
        ordered_sources: list[scoring.Work] = []
        root_counts: dict[int, int] = {}
        neg_count = 0
        for src in sorted(sources, key=lambda w: -abs(w.weight)):
            if len(ordered_sources) >= max_sources:
                break
            root = scoring.chain_root(src.media_id, prequel_of_eng, parent_of_eng)
            if root_counts.get(root, 0) >= 2:
                continue
            if src.weight < 0 and neg_count >= max_neg:
                continue
            ordered_sources.append(src)
            root_counts[root] = root_counts.get(root, 0) + 1
            if src.weight < 0:
                neg_count += 1

        console.print(
            f"[cyan]Scored {len(works)} entries; pulling graph from {len(ordered_sources)} diversified sources…[/cyan]"
        )
        rec_edges: list[tuple[int, int, dict]] = []
        with Progress(
            SpinnerColumn(), TextColumn("[progress.description]{task.description}"),
            BarColumn(), TextColumn("{task.completed}/{task.total}"), TimeElapsedColumn(),
        ) as progress:
            task = progress.add_task("Collaborative graph", total=len(ordered_sources))
            batch_size = 12
            for start in range(0, len(ordered_sources), batch_size):
                chunk = ordered_sources[start : start + batch_size]
                ids = [source.media_id for source in chunk]
                try:
                    rec_edges.extend(await client.fetch_recommendations_batch(ids, per_page=15))
                except gc.AniListError as exc:
                    logger.info("batch recommendations failed (%s) — retrying one-by-one", exc)
                    for source in chunk:
                        try:
                            nodes = await client.fetch_recommendations(source.media_id, per_page=15)
                        except gc.AniListError as exc2:
                            logger.info("skipping #%s: %s", source.media_id, exc2)
                            continue
                        for node in nodes:
                            rating = node.get("rating")
                            target = node.get("mediaRecommendation")
                            if rating is not None and target is not None:
                                rec_edges.append((source.media_id, int(rating), target))
                progress.advance(task, len(chunk))

        # --- 3. franchise relations for discovery candidates (closes orphan sequels)
        engaged_set = set(engaged_ids)
        discovery_ids = sorted(
            {
                int(target["id"])
                for _, _, target in rec_edges
                if target and target.get("id") is not None and int(target["id"]) not in engaged_set
            }
        )
        if discovery_ids:
            if settings.db_path.exists():
                cache_conn = db_module.connect(settings.db_path)
                try:
                    cached_relations.update(db_module.load_relations_cache(cache_conn, discovery_ids))
                except Exception:
                    pass
                finally:
                    cache_conn.close()
            disc_edges, disc_new = await _fetch_relations_with_cache(discovery_ids, "discovery")
            relation_edges.extend(disc_edges)
            newly_fetched_rel.update(disc_new)
    finally:
        await client.close()

    # Relation maps first: the graph scoring needs the franchise roots to
    # amortize the echo chamber (P0 #3).
    prequel_of, parent_of, relation_rows = scoring.build_relation_maps(relation_edges)
    candidates = scoring.compute_graph_scores(works, rec_edges, prequel_of, parent_of)

    before = len(candidates)
    candidates = scoring.apply_prequel_gatekeeping(works, candidates, prequel_of, parent_of)
    if before - len(candidates):
        console.print(f"[yellow]Gated {before - len(candidates)} orphan sequels → transferred to roots.[/yellow]")

    all_media = [w.media for w in works] + [c.media for c in candidates]
    scoring.annotate_roots(all_media, prequel_of, parent_of)
    scoring.compute_franchise_stats(all_media, prequel_of, parent_of)

    candidate_ids = {c.media_id for c in candidates}
    edge_map: dict[tuple[int, int], int] = {}
    for source_id, rating, raw_target in rec_edges:
        target_id = (raw_target or {}).get("id")
        if target_id is None or target_id not in candidate_ids:
            continue
        key = (source_id, target_id)
        edge_map[key] = max(edge_map.get(key, -10**9), rating)
    edges = [(s, t, r) for (s, t), r in edge_map.items()]

    connection = db_module.connect(settings.db_path)
    try:
        # ONE transaction around the whole rebuild: a crash mid-sync (network
        # errors already passed, but embeddings can fail) rolls back to the
        # previous intact DB instead of leaving a half-built one (P1 #9).
        connection.execute("BEGIN IMMEDIATE")
        try:
            db_module.reset_schema(connection, settings.embedding_dim)
            synced_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
            db_module.persist(
                connection, works, candidates, edges, relation_rows,
                username, synced_at, settings.embedding_model,
            )
            if newly_fetched_rel:
                db_module.save_relations_cache(connection, newly_fetched_rel)

            if candidates or works:
                console.print("[cyan]Embedding candidates & taste profile on CPU (never touches the GPU)…[/cyan]")
                engaged_works = [w for w in works if w.status != "PLANNING" and w.weight != 0.0]
                cand_id_set = {c.media_id for c in candidates}
                embed_items: list[tuple[int, dict]] = [(c.media_id, c.media) for c in candidates]
                for w in engaged_works:
                    if w.media_id not in cand_id_set:
                        embed_items.append((w.media_id, w.media))

                ids = [mid for mid, _ in embed_items]
                texts = [embeddings.build_embedding_text(media) for _, media in embed_items]
                hashes = [embeddings.content_hash(settings, text) for text in texts]

                cache = db_module.load_embedding_cache(connection, settings.embedding_model)
                reused: list[tuple[int, list[float]]] = []
                to_embed: list[int] = []
                vector_by_id: dict[int, list[float]] = {}
                for index, media_id in enumerate(ids):
                    entry = cache.get(media_id)
                    if entry is not None and entry[0] == hashes[index]:
                        reused.append((media_id, entry[1]))
                        vector_by_id[media_id] = entry[1]
                    else:
                        to_embed.append(index)

                new_entries: list[tuple[int, str, list[float]]] = []
                if to_embed:
                    with Progress(
                        SpinnerColumn(), TextColumn("[progress.description]{task.description}"),
                        BarColumn(), TextColumn("{task.completed}/{task.total}"), TimeElapsedColumn(),
                    ) as progress:
                        task = progress.add_task("Embedding works", total=len(to_embed))
                        for start in range(0, len(to_embed), 32):
                            chunk = to_embed[start : start + 32]
                            chunk_ids = [ids[i] for i in chunk]
                            vectors = embeddings.embed_texts([texts[i] for i in chunk], settings)
                            for media_id, vector, index in zip(chunk_ids, vectors, chunk):
                                vector_by_id[media_id] = vector
                                new_entries.append((media_id, hashes[index], vector))
                            progress.advance(task, len(chunk))

                cand_vectors = [
                    (c.media_id, vector_by_id[c.media_id])
                    for c in candidates
                    if c.media_id in vector_by_id
                ]
                if cand_vectors:
                    embeddings.store_vectors(connection, cand_vectors)

                work_root_of = {
                    w.media_id: scoring.chain_root(w.media_id, prequel_of, parent_of)
                    for w in engaged_works
                }
                amortized_weights = dict(
                    scoring.amortize_contributions(
                        [(w.media_id, w.weight) for w in engaged_works], work_root_of
                    )
                )
                global_weighted = [
                    (vector_by_id[w.media_id], amortized_weights.get(w.media_id, w.weight))
                    for w in engaged_works
                    if w.media_id in vector_by_id
                ]
                taste_vec = embeddings.compute_taste_vector(global_weighted)
                if taste_vec is not None:
                    db_module.write_meta(connection, "taste_vector", json.dumps(taste_vec))
                compute_clusters = getattr(embeddings, "compute_taste_clusters", None)
                if compute_clusters is not None:
                    global_clusters = compute_clusters(global_weighted, max_k=4)
                    if global_clusters:
                        db_module.write_meta(
                            connection, "taste_clusters", json.dumps(global_clusters)
                        )
                for mtype, meta_key, cluster_key in (
                    ("ANIME", "taste_vector_anime", "taste_clusters_anime"),
                    ("MANGA", "taste_vector_manga", "taste_clusters_manga"),
                ):
                    mworks = [
                        w
                        for w in engaged_works
                        if w.media.get("type") == mtype and w.media_id in vector_by_id
                    ]
                    if len(mworks) >= 3:
                        mweighted = [
                            (vector_by_id[w.media_id], amortized_weights.get(w.media_id, w.weight))
                            for w in mworks
                        ]
                        mvec = embeddings.compute_taste_vector(mweighted)
                        if mvec is not None:
                            db_module.write_meta(connection, meta_key, json.dumps(mvec))
                        if compute_clusters is not None:
                            mclusters = compute_clusters(mweighted, max_k=4)
                            if mclusters:
                                db_module.write_meta(
                                    connection, cluster_key, json.dumps(mclusters)
                                )

                db_module.save_embedding_cache(connection, settings.embedding_model, new_entries)
                db_module.prune_embedding_cache(connection, settings.embedding_model, set(ids))
                if reused:
                    console.print(
                        f"[dim]Embedding cache: {len(reused)} réutilisés, {len(to_embed)} recalculés.[/dim]"
                    )
            connection.commit()
        except BaseException:
            connection.rollback()
            raise
    finally:
        connection.close()

    profile = scoring.build_taste_profile(username, works, stats)
    settings.taste_profile_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = settings.taste_profile_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(profile, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp_path, settings.taste_profile_path)

    console.print(
        f"[green]Done.[/green] {len(works)} works, {len(candidates)} candidates, "
        f"{len(relation_rows)} relations → {settings.taste_profile_path}"
    )


@app.command()
def sync(
    username: str = typer.Argument(None, help="Your AniList username."),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Show AniList rate-limit / retry logs."),
) -> None:
    """Download AniList (anime + manga/LN/manhwa), score it, build graph + relations + embeddings."""
    settings = get_settings()
    _set_log_level(verbose)
    username = username or settings.username
    if not username:
        console.print("[red]Provide a username: `anilist-rec sync <username>`[/red]")
        console.print("[dim]Or set it in config.toml (see config.example.toml) or $ANILIST_USERNAME.[/dim]")
        raise typer.Exit(1)
    asyncio.run(_sync(username, settings))


# --------------------------------------------------------------------------- profile


def _require_synced(settings: Settings) -> None:
    if not settings.db_path.exists() or not settings.taste_profile_path.exists():
        console.print("[red]No synced data. Run `anilist-rec sync <username>` first.[/red]")
        raise typer.Exit(1)
    # Guard against a stale DB from an older schema (e.g. pre title_native).
    try:
        connection = db_module.connect(settings.db_path)
        try:
            meta = db_module.read_meta(connection)
            columns = {row["name"] for row in connection.execute("PRAGMA table_info(media)")}
            version = int(meta.get("schema_version", "0") or 0)
            stored_model = meta.get("embedding_model")
        finally:
            connection.close()
    except Exception:
        return  # let the actual command surface any real DB error
    if (
        "title_native" not in columns
        or "is_adult" not in columns
        or "synonyms" not in columns
        or "season_year" not in columns
        or version < db_module.SCHEMA_VERSION
    ):
        console.print("[red]Database schema is outdated — run `anilist-rec sync` again.[/red]")
        raise typer.Exit(1)
    if stored_model and stored_model != settings.embedding_model:
        console.print(
            f"[red]Embedding model changed ({stored_model} → {settings.embedding_model}) — "
            "run `anilist-rec sync` again.[/red]"
        )
        raise typer.Exit(1)


def _candidate_table(title: str, candidates: list[dict], language: str = "english") -> Table:
    table = Table(title=title)
    table.add_column("#", justify="right")
    table.add_column("Title")
    table.add_column("Type")
    table.add_column("Format")
    table.add_column("GraphScore", justify="right")
    table.add_column("Pool")
    for index, candidate in enumerate(candidates, start=1):
        table.add_row(
            str(index),
            agent.anilist_link(pick_title(candidate, language), candidate["type"], candidate["media_id"]),
            candidate["type"],
            candidate["format"] or "—",
            agent._heat(candidate["graph_score"] or 0.0, 0.0, 50.0, f"{candidate['graph_score']:.2f}"),
            "IN_PLANNING" if candidate["planning_bonus"] else "DISCOVERY",
        )
    return table


@app.command()
def profile() -> None:
    """Show an analytical summary of your taste, split anime vs manga/LN."""
    settings = get_settings()
    _require_synced(settings)

    profile = agent.load_profile(settings)
    connection = db_module.connect(settings.db_path)
    try:
        meta = db_module.read_meta(connection)
        summary = connection.execute(
            "SELECT ROUND(AVG(z_score), 3) AS avg_z, ROUND(AVG(affinity_weight), 3) AS avg_w "
            "FROM user_list WHERE status != 'PLANNING'"
        ).fetchone()
        top_anime_pool = db_module.top_by_graph_score(
            connection, 40, "ANIME", allow_adult=settings.allow_adult
        )
        top_manga_pool = db_module.top_by_graph_score(
            connection, 40, "MANGA", allow_adult=settings.allow_adult
        )
        prequel_of, parent_of = scoring.derive_prequel_parent_maps(
            db_module.franchise_triples(connection)
        )
        pool_ids = [int(c["media_id"]) for c in top_anime_pool + top_manga_pool]
        vectors_by_id = embeddings.load_vectors_by_ids(connection, pool_ids)
        root_of = {mid: scoring.chain_root(mid, prequel_of, parent_of) for mid in pool_ids}

        def _diversify(pool: list[dict]) -> list[dict]:
            if not pool:
                return []
            g_vals = [float(c["graph_score"] or 0.0) for c in pool]
            lo, hi = min(g_vals), max(g_vals)
            spread = hi - lo
            scored = [
                {
                    **c,
                    "final_score": (float(c["graph_score"] or 0.0) - lo) / spread
                    if spread > 1e-9
                    else 0.5,
                }
                for c in pool
            ]
            return embeddings.mmr_rerank(
                scored, vectors_by_id, root_of, limit=10, lambda_param=0.72, max_per_franchise=1
            )

        top_anime = _diversify(top_anime_pool)
        top_manga = _diversify(top_manga_pool)
    finally:
        connection.close()

    console.print(f"[bold]Profile — {meta.get('username', '?')}[/bold]  (synced {meta.get('synced_at', '?')})")
    console.print(
        f"{meta.get('num_works', '?')} works · {meta.get('num_candidates', '?')} candidates · "
        f"{meta.get('num_relations', '?')} relations"
    )

    stats_table = Table(title="Global statistics")
    stats_table.add_column("Type")
    stats_table.add_column("Count", justify="right")
    stats_table.add_column("Mean score", justify="right")
    stats_table.add_column("Std dev", justify="right")
    for key, label in (("anime", "ANIME"), ("manga", "MANGA / LN / Manhwa")):
        block = (profile.get("stats") or {}).get(key) or {}
        stats_table.add_row(
            label,
            str(block.get("count") or 0),
            f"{block.get('mean_score', 0):.2f}",
            f"{block.get('std_dev', 0):.2f}",
        )
    stats_table.add_row("ALL", "", f"avg Z = {summary['avg_z']}", f"avg weight = {summary['avg_w']}")
    console.print(stats_table)

    if profile.get("top_tags"):
        tags_table = Table(title="Top affinity tags")
        tags_table.add_column("Tag")
        tags_table.add_column("Score", justify="right")
        tags_table.add_column("Count", justify="right")
        for item in profile["top_tags"][:15]:
            tags_table.add_row(item["name"], str(item["score"]), str(item["count"]))
        console.print(tags_table)

    if profile.get("anti_tags"):
        anti_table = Table(title="Anti-tags (over-represented in drops / negative scores)")
        anti_table.add_column("Tag")
        anti_table.add_column("Count", justify="right")
        anti_table.add_column("Lift", justify="right")
        for item in profile["anti_tags"][:10]:
            lift = f"×{item['lift']:.2f}" if "lift" in item else "—"
            anti_table.add_row(item["name"], str(item["count"]), lift)
        console.print(anti_table)

    if profile.get("top_studios"):
        studios_table = Table(title="Top affinity studios")
        studios_table.add_column("Studio")
        studios_table.add_column("Score", justify="right")
        studios_table.add_column("Count", justify="right")
        for item in profile["top_studios"][:12]:
            studios_table.add_row(
                str(item.get("name", "—")),
                str(item.get("score", "—")),
                str(item.get("count", "—")),
            )
        console.print(studios_table)

    pref_len = profile.get("preferred_length")
    if pref_len:
        if isinstance(pref_len, dict):
            parts = [f"{k}: {v}" for k, v in pref_len.items() if v is not None]
            if parts:
                console.print(f"[bold]Preferred length:[/bold] {' · '.join(parts)}")
        else:
            console.print(f"[bold]Preferred length:[/bold] {pref_len}")

    console.print(_candidate_table("Top 10 latent — ANIME", top_anime, settings.title_language))
    console.print(_candidate_table("Top 10 latent — MANGA / LN / Manhwa", top_manga, settings.title_language))


# --------------------------------------------------------------------------- triage


@app.command()
def triage(
    media: str = typer.Option("ALL", "--media", help="ANIME | MANGA | ALL"),
    limit: int = typer.Option(12, "--limit", help="Max rows per bucket"),
) -> None:
    """Triage your PLANNING backlog into Start / Keep / Consider dropping."""
    settings = get_settings()
    _require_synced(settings)

    media_type = media.upper()
    if media_type not in ("ANIME", "MANGA", "ALL"):
        console.print("[red]--media must be ANIME, MANGA or ALL.[/red]")
        raise typer.Exit(1)

    connection = db_module.connect(settings.db_path)
    try:
        rows = db_module.planning_candidates(
            connection, None if media_type == "ALL" else media_type
        )
        done_ids = {
            int(r["media_id"])
            for r in connection.execute(
                "SELECT media_id FROM user_list WHERE status IN ('COMPLETED','REPEATING')"
            ).fetchall()
        }
        taste_sims: dict[int, float] = {}
        if rows:
            for mtype in (("ANIME", "MANGA") if media_type == "ALL" else (media_type,)):
                mrows = [r for r in rows if r["type"] == mtype]
                if not mrows:
                    continue
                tvec = embeddings.load_taste_vector(connection, media_type=mtype)
                if tvec:
                    taste_sims.update(
                        embeddings.cosine_similarities_for_ids(
                            connection, tvec, [int(r["media_id"]) for r in mrows], settings.embedding_model
                        )
                    )
    finally:
        connection.close()

    if not rows:
        console.print("[yellow]Ta PLANNING est vide (ou aucun média correspondant).[/yellow]")
        return

    ranked = agent.rank_candidates(
        rows, {}, False, settings, taste_similarities=taste_sims or None
    )
    scores = [float(item["final_score"]) for item in ranked]
    sorted_scores = sorted(scores)
    top_cut = sorted_scores[int(len(sorted_scores) * 0.8)] if len(sorted_scores) >= 5 else 0.70

    start_now: list[dict] = []
    keep: list[dict] = []
    drop_candidates: list[dict] = []
    for item in ranked:
        gs = float(item.get("graph_score") or 0.0)
        warnings = item.get("negative_warnings") or []
        positives = item.get("positive_sources") or []
        if gs < 0 or (warnings and not positives):
            drop_candidates.append(item)
        elif float(item["final_score"]) >= top_cut and (gs > 0 or bool(taste_sims)):
            start_now.append(item)
        else:
            keep.append(item)

    has_taste = bool(taste_sims)

    def _render_bucket(title: str, style: str, items: list[dict]) -> None:
        if not items:
            return
        table = Table(title=f"[{style}]{title} ({len(items)})[/{style}]")
        table.add_column("#", justify="right")
        table.add_column("Title")
        table.add_column("Type")
        table.add_column("Format")
        table.add_column("GraphScore", justify="right")
        if has_taste:
            table.add_column("Taste", justify="right")
        table.add_column("Score", justify="right")
        for idx, item in enumerate(items[:limit], start=1):
            title_cell = agent.anilist_link(
                pick_title(item, settings.title_language), item["type"], item["media_id"]
            )
            prequel_id = item.get("prequel_id")
            if prequel_id is not None and int(prequel_id) not in done_ids:
                title_cell += " [yellow]\\[prequel][/yellow]"
            row_vals = [
                str(idx),
                title_cell,
                item["type"],
                item["format"] or "—",
                agent._heat(float(item["graph_score"] or 0.0), -10.0, 40.0, f"{item['graph_score']:.2f}"),
            ]
            if has_taste:
                ts = item.get("taste_similarity")
                row_vals.append(f"{ts:.2f}" if ts is not None else "—")
            row_vals.append(f"{item['final_score']:.2f}")
            table.add_row(*row_vals)
        console.print(table)

    console.print(
        f"[bold]Triage PLANNING[/bold] — {len(rows)} titres"
        + (" (taste_vec actif)" if has_taste else " (relance `sync` pour activer taste_vec)")
    )
    _render_bucket("À lancer", "green", start_now)
    _render_bucket("À garder", "cyan", keep)
    _render_bucket("À purger ?", "red", drop_candidates)


# --------------------------------------------------------------------------- sequels


def _target_length(row: dict) -> str:
    if row.get("target_episodes"):
        return f"{row['target_episodes']} eps"
    if row.get("target_chapters"):
        return f"{row['target_chapters']} chap"
    if row.get("target_volumes"):
        return f"{row['target_volumes']} vol"
    return "—"


@app.command()
def sequels(
    media: str = typer.Option("ALL", "--media", help="ANIME | MANGA | ALL"),
    type_: str = typer.Option("ALL", "--type", help="SEQUEL | SIDE_STORY | ADAPTATION | ALL"),
    limit: int = typer.Option(30, "--limit", help="Number of rows to show"),
) -> None:
    """List your unseen sequels / OVAs / movies / spin-offs / adaptations, by affinity."""
    settings = get_settings()
    _require_synced(settings)

    source_type = media.upper()
    if source_type not in ("ANIME", "MANGA", "ALL"):
        console.print("[red]--media must be ANIME, MANGA or ALL.[/red]")
        raise typer.Exit(1)
    relation_types = _RELATION_TYPE_MAP.get(type_.upper())
    if relation_types is None:
        console.print("[red]--type must be SEQUEL, SIDE_STORY, ADAPTATION or ALL.[/red]")
        raise typer.Exit(1)

    connection = db_module.connect(settings.db_path)
    try:
        pool_rows = db_module.find_unseen_franchise_entries(
            connection,
            source_type=source_type if source_type != "ALL" else "BOTH",
            relation_types=relation_types,
            limit=max(limit * 4, 60),
        )
        prequel_of, parent_of = scoring.derive_prequel_parent_maps(
            db_module.franchise_triples(connection)
        )
    finally:
        connection.close()

    rows: list[dict] = []
    root_counts: dict[int, int] = {}
    for row in pool_rows:
        root = scoring.chain_root(int(row["source_id"]), prequel_of, parent_of)
        if root_counts.get(root, 0) >= 2:
            continue
        root_counts[root] = root_counts.get(root, 0) + 1
        rows.append(row)
        if len(rows) >= limit:
            break

    table = Table(title=f"Unseen franchise entries ({len(rows)})")
    table.add_column("#", justify="right")
    table.add_column("From (watched/read)")
    table.add_column("Affinity", justify="right")
    table.add_column("Relation")
    table.add_column("Target")
    table.add_column("Format")
    table.add_column("Status")
    table.add_column("Length")
    table.add_column("Avg score", justify="right")
    for index, row in enumerate(rows, start=1):
        table.add_row(
            str(index),
            agent.anilist_link(
                pick_title(
                    {
                        "id": row["source_id"],
                        "title_romaji": row["source_title_romaji"],
                        "title_english": row["source_title_english"],
                        "title_native": row["source_title_native"],
                    },
                    settings.title_language,
                ),
                row["source_type"],
                row["source_id"],
            ),
            f"{row['parent_weight']:+.2f}",
            row["relation_type"],
            agent.anilist_link(
                pick_title(
                    {
                        "id": row["target_id"],
                        "title_romaji": row["target_title_romaji"],
                        "title_english": row["target_title_english"],
                        "title_native": row["target_title_native"],
                    },
                    settings.title_language,
                ),
                row["target_type"],
                row["target_id"],
            ),
            row["target_format"] or "—",
            row["target_status"] or "—",
            _target_length(row),
            str(row["target_score"]) if row["target_score"] is not None else "—",
        )
    console.print(table)


# --------------------------------------------------------------------------- explain


def _age_label(timestamp: int | None) -> str:
    if not timestamp:
        return "—"
    days = (time.time() - float(timestamp)) / 86_400
    if days < 1:
        return f"{days * 24:.1f} h"
    if days < 365:
        return f"{days:.0f} j"
    return f"{days / 365:.1f} ans"


@app.command()
def explain(
    title: str = typer.Argument(..., help="Titre (ou fragment) du candidat à expliquer."),
) -> None:
    """Deterministic 'why is this recommended' breakdown — no LLM involved."""
    settings = get_settings()
    _require_synced(settings)

    connection = db_module.connect(settings.db_path)
    try:
        matches = db_module.find_media_by_title(connection, title, limit=10)
        if not matches:
            console.print(f"[red]Aucun média trouvé pour « {title} ».[/red]")
            raise typer.Exit(1)
        needle = title.strip().lower()
        chosen = next(
            (
                media
                for media in matches
                if any(
                    (media.get(key) or "").strip().lower() == needle
                    for key in ("title_romaji", "title_english", "title_native")
                )
            ),
            None,
        )
        if chosen is None:
            if len(matches) > 1:
                console.print("[yellow]Plusieurs correspondances — précise le titre :[/yellow]")
                for media in matches:
                    console.print(
                        f"  • {agent.anilist_link(pick_title(media, settings.title_language), media.get('type'), media.get('id'))} "
                        f"({media['type']}, {media['format'] or '?'})"
                    )
                raise typer.Exit(1)
            chosen = matches[0]
        media_id = int(chosen["id"])

        cand = db_module.get_candidate(connection, media_id)
        if cand is None:
            console.print(
                f"[red]{pick_title(chosen, settings.title_language)} n'est pas un candidat "
                f"(ni dans ta planning, ni découvert par le graphe collaboratif).[/red]"
            )
            raise typer.Exit(1)

        sources = db_module.recommendation_sources(connection, media_id)
        relations = db_module.relation_context(connection, media_id)
        prequel_of, parent_of = scoring.derive_prequel_parent_maps(
            db_module.franchise_triples(connection)
        )
        # Title lookup for every id we need to name (sources, roots, relations).
        needed = {row["source_media_id"] for row in sources}
        needed |= {scoring.chain_root(sid, prequel_of, parent_of) for sid in needed}
        needed |= {row["source_id"] for row in relations}
        needed |= {row["target_id"] for row in relations}
        title_of: dict[int, dict] = {}
        if needed:
            placeholders = ",".join("?" * len(needed))
            title_of = {
                row["id"]: dict(row)
                for row in connection.execute(
                    f"SELECT id, type, title_romaji, title_english, title_native FROM media "
                    f"WHERE id IN ({placeholders})",
                    sorted(needed),
                ).fetchall()
            }

        def name(media_id: int) -> str:
            info = title_of.get(media_id)
            if not info:
                return f"#{media_id}"
            return agent.anilist_link(
                pick_title(info, settings.title_language), info.get("type"), media_id
            )
        # Recompute the amortized graph score from the stored edges (same math
        # as sync — see scoring.compute_graph_scores).
        raw_contribs: list[tuple[int, float]] = []
        root_of: dict[int, int] = {}
        for row in sources:
            sid = int(row["source_media_id"])
            weight = float(row["affinity_weight"] or 0.0)
            rating = float(row["rating"] or 0.0)
            raw_contribs.append((sid, weight * math.log1p(max(0.0, rating))))
            root_of.setdefault(sid, scoring.chain_root(sid, prequel_of, parent_of))
        damped = dict(scoring.amortize_contributions(raw_contribs, root_of))
        own_total = sum(damped.values())
        stored = float(cand["graph_score"] or 0.0)
        transferred = stored - own_total

        taste_similarity: float | None = None
        load_clusters = getattr(embeddings, "load_taste_clusters", None)
        max_cluster_sims = getattr(embeddings, "max_cluster_similarities", None)
        if load_clusters is not None and max_cluster_sims is not None:
            clusters = load_clusters(connection, media_type=chosen.get("type"))
            if clusters:
                sim_map = max_cluster_sims(
                    connection, clusters, [media_id], settings.embedding_model
                )
                taste_similarity = sim_map.get(media_id)
        if taste_similarity is None:
            tvec = embeddings.load_taste_vector(connection, media_type=chosen.get("type"))
            if tvec:
                sim_map = embeddings.cosine_similarities_for_ids(
                    connection, tvec, [media_id], settings.embedding_model
                )
                taste_similarity = sim_map.get(media_id)
    finally:
        connection.close()

    # --- header
    fmt = " · ".join(bit for bit in (chosen.get("format"), agent._length_label(chosen, settings.language)) if bit)
    console.print(
        f"[bold]{agent.anilist_link(pick_title(chosen, settings.title_language), chosen.get('type'), media_id)}[/bold] — {fmt}"
    )
    avg = chosen.get("average_score")
    avg_text = agent._heat(float(avg), 0.0, 100.0, str(avg)) if avg else "?"
    console.print(
        f"type [cyan]{chosen['type']}[/cyan] · statut [cyan]{chosen.get('status') or '?'}[/cyan] · "
        f"note communautaire {avg_text} · "
        f"popularité [cyan]{chosen.get('popularity') or '?'}[/cyan]"
    )
    if chosen.get("genres"):
        try:
            genres = json.loads(chosen["genres"]) if isinstance(chosen["genres"], str) else chosen["genres"]
            console.print(f"genres : {', '.join(genres or [])}")
        except ValueError:
            pass
    console.print()

    # --- planning status + stagnation (P2 #12)
    if cand["planning_bonus"]:
        updated = cand.get("list_updated_at")
        if updated:
            age_years = max(0.0, (time.time() - float(updated)) / 31_536_000)
            decay = 0.5 ** (age_years / 2.0)
            console.print(
                f"Dans ta [bold]planning[/bold] depuis {_age_label(updated)} "
                f"→ bonus de planning amorti ×[cyan]{decay:.2f}[/cyan] "
                "(demi-vie 2 ans : une vieille intention compte moins)."
            )
        else:
            console.print(
                "Dans ta [bold]planning[/bold] (date inconnue) → bonus complet ×1.00."
            )
    else:
        console.print("Source du candidat : [bold]découverte collaborative[/bold] (pas dans ta planning).")
    console.print()

    # --- graph score decomposition
    table = Table(title=f"GraphScore = {stored:.3f} (amorti par franchise)")
    table.add_column("Source", overflow="fold")
    table.add_column("Poids", justify="right")
    table.add_column("Note", justify="right")
    table.add_column("Brut", justify="right")
    table.add_column("Racine franchise", overflow="fold")
    table.add_column("Amorti", justify="right")
    ordered = sorted(raw_contribs, key=lambda pair: -pair[1])
    for sid, raw in ordered[:12]:
        row = next(r for r in sources if int(r["source_media_id"]) == sid)
        root_id = root_of[sid]
        root_label = "—" if root_id == sid else name(root_id)
        factor = damped.get(sid, 0.0) / raw if raw else 0.0
        weight = float(row["affinity_weight"] or 0.0)
        damped_val = damped.get(sid, 0.0)
        table.add_row(
            agent.anilist_link(
                pick_title(
                    {
                        "id": sid,
                        "title_romaji": row["title_romaji"],
                        "title_english": row["title_english"],
                        "title_native": row["title_native"],
                    },
                    settings.title_language,
                ),
                row.get("type"),
                sid,
            ),
            agent._heat(weight, -2.0, 2.5, f"{weight:+.2f}"),
            str(row["rating"]),
            agent._heat(raw, -30.0, 30.0, f"{raw:+.3f}"),
            root_label,
            agent._heat(damped_val, -30.0, 30.0, f"{damped_val:+.3f}") + (
                f" {'×' + f'{factor:.2f}' if factor < 0.999 else ''}"
            ),
        )
    console.print(table)
    raw_total = sum(value for _, value in raw_contribs)
    if abs(transferred) > 1e-6:
        if abs(stored - raw_total) <= 1e-6:
            console.print(
                f"[yellow]Écart de {transferred:+.3f} : le score stocké date d'un sync "
                f"antérieur à l'amortissement par franchise — relance `sync` pour l'aligner.[/yellow]"
            )
        else:
            console.print(
                f"[yellow]Dont {transferred:+.3f} transféré depuis des suites retirées par le "
                f"Prequel Gatekeeping (leur préquel n'est pas terminé).[/yellow]"
            )
    elif not sources:
        console.print("[dim]Aucun bord collaboratif — score issu uniquement de ta planning.[/dim]")
    if cand.get("negative_warnings"):
        warnings = " · ".join(
            agent._format_source(s, settings, colorize=True) for s in cand["negative_warnings"][:4]
        )
        console.print(f"[red]⚠ recommandé aussi par : {warnings}[/red]")
    console.print()

    # --- quality factor (Bayesian)
    average = chosen.get("average_score")
    popularity = chosen.get("popularity") or 0
    if average:
        avg_f = float(average)
        pop_f = max(0.0, float(popularity))
        quality = (pop_f * avg_f + 500.0 * 68.0) / (pop_f + 500.0) / 100.0
        console.print(
            f"Facteur qualité (bayésien) : {agent._heat(quality, 0.0, 1.0, f'{quality:.2f}')} "
            f"= ({int(pop_f)}×{avg_f:g} + 500×68) / ({int(pop_f)} + 500) / 100"
        )
    else:
        quality = 0.5
        console.print(
            f"Facteur qualité (bayésien) : {agent._heat(quality, 0.0, 1.0, f'{quality:.2f}')} "
            "(note inconnue → neutre 0.5)"
        )
    if taste_similarity is not None:
        console.print(
            f"Similarité au profil de goût : "
            f"{agent._heat(taste_similarity, 0.0, 1.0, f'{taste_similarity:.3f}')}"
        )
    try:
        profile_data = agent.load_profile(settings)
    except Exception:
        profile_data = {}
    anti_map = {
        str(item["name"]).lower(): item
        for item in (profile_data.get("anti_tags") or [])
        if isinstance(item, dict) and item.get("name")
    }
    matched_anti = [
        t for t in (cand.get("tags") or []) if str(t).lower() in anti_map
    ]
    if matched_anti:
        details = ", ".join(
            f"{t} (×{anti_map[str(t).lower()]['lift']:.2f})"
            if "lift" in anti_map[str(t).lower()]
            else str(t)
            for t in matched_anti
        )
        console.print(f"[red]⚠ Anti-tags du profil présents : {details}[/red]")
    console.print()

    # --- relations context
    if relations:
        console.print("[bold]Contexte relationnel[/bold]")
        for row in relations:
            kind = agent.i18n.relation(settings.language, row["relation_type"])
            if int(row["source_id"]) == media_id:
                label = f"→ {kind} : {name(int(row['target_id']))}"
            else:
                label = f"← {kind} de : {name(int(row['source_id']))}"
            console.print(f"  {label}")
    else:
        console.print("[dim]Aucune relation franchise connue (racine autonome).[/dim]")
    console.print()
    console.print(
        "[dim]Note : le score final affiché par `ask` dépend du lot filtré au moment de la "
        "requête (normalisation par rang + similarité sémantique + bonus de planning).[/dim]"
    )


# --------------------------------------------------------------------------- dismiss


@app.command()
def dismiss(
    title: str = typer.Argument(None, help="Titre (ou fragment) du média à masquer."),
    undo: bool = typer.Option(False, "--undo", help="Annuler le masquage d'un média."),
    show_list: bool = typer.Option(False, "--list", help="Afficher tous les médias masqués."),
) -> None:
    """Masquer un média des recommandations (persiste entre les syncs)."""
    settings = get_settings()
    _require_synced(settings)

    connection = db_module.connect(settings.db_path)
    try:
        if show_list:
            rows = db_module.list_dismissed(connection)
            if not rows:
                console.print("[dim]Aucun média masqué.[/dim]")
                return
            table = Table(title=f"Médias masqués ({len(rows)})")
            table.add_column("ID", justify="right")
            table.add_column("Title")
            table.add_column("Dismissed")
            for row in rows:
                ts = datetime.fromtimestamp(int(row["dismissed_at"]), tz=timezone.utc).strftime(
                    "%Y-%m-%d"
                )
                table.add_row(str(row["media_id"]), row.get("title") or f"#{row['media_id']}", ts)
            console.print(table)
            return

        if not title:
            console.print("[red]Précise un titre, ou utilise `--list`.[/red]")
            raise typer.Exit(1)

        needle = title.strip().lower()
        if undo:
            dismissed_rows = db_module.list_dismissed(connection)
            exact = [r for r in dismissed_rows if (r.get("title") or "").strip().lower() == needle]
            partial = [r for r in dismissed_rows if needle in (r.get("title") or "").strip().lower()]
            target_row = exact[0] if exact else (partial[0] if len(partial) == 1 else None)
            if target_row is not None:
                removed = db_module.undismiss_media(connection, int(target_row["media_id"]))
                connection.commit()
                if removed:
                    console.print(
                        f"[green]Restauré :[/green] {target_row.get('title') or '#' + str(target_row['media_id'])}"
                    )
                    return

        matches = db_module.find_media_by_title(connection, title, limit=10)
        if not matches:
            console.print(f"[red]Aucun média trouvé pour « {title} ».[/red]")
            raise typer.Exit(1)
        chosen = next(
            (
                media
                for media in matches
                if any(
                    (media.get(key) or "").strip().lower() == needle
                    for key in ("title_romaji", "title_english", "title_native")
                )
            ),
            None,
        )
        if chosen is None:
            if len(matches) > 1:
                console.print("[yellow]Plusieurs correspondances — précise le titre :[/yellow]")
                for media in matches:
                    console.print(
                        f"  • {pick_title(media, settings.title_language)} "
                        f"({media['type']}, {media['format'] or '?'})"
                    )
                raise typer.Exit(1)
            chosen = matches[0]

        media_id = int(chosen["id"])
        display_title = pick_title(chosen, settings.title_language)
        if undo:
            removed = db_module.undismiss_media(connection, media_id)
            connection.commit()
            if removed:
                console.print(f"[green]Restauré :[/green] {display_title}")
            else:
                console.print(f"[yellow]{display_title} n'était pas masqué.[/yellow]")
        else:
            db_module.dismiss_media(connection, media_id, display_title)
            connection.commit()
            console.print(f"[green]Masqué :[/green] {display_title} (#{media_id})")
    finally:
        connection.close()


# --------------------------------------------------------------------------- config


@app.command()
def config() -> None:
    """Show where the config file is read from and the effective settings."""
    settings = get_settings()

    if settings.config_path:
        console.print(f"[bold]Config file:[/bold] {settings.config_path}")
    else:
        console.print("[yellow]No config file found.[/yellow]")
        console.print("Searched (first match wins):")
        console.print("  1. $ANILIST_CONFIG")
        console.print("  2. ./config.toml")
        console.print("  3. ~/.config/anilist-recommender/config.toml")
        console.print("Create one with: cp config.example.toml config.toml")

    table = Table(title="Effective settings")
    table.add_column("Key")
    table.add_column("Value")
    table.add_row("username", settings.username or "(unset)")
    table.add_row("data_dir", str(settings.data_dir))
    table.add_row("llm_model", settings.llm_model)
    table.add_row("llm_base_url", settings.llm_base_url)
    table.add_row("embedding_model", settings.embedding_model)
    table.add_row("max_graph_sources", str(settings.max_graph_sources))
    table.add_row("request_interval", str(settings.request_interval))
    table.add_row("title_language", settings.title_language)
    table.add_row("language", settings.language)
    table.add_row("allow_adult", str(settings.allow_adult))
    console.print(table)


# --------------------------------------------------------------------------- ask / chat


def _log_tool(name: str, args: dict) -> None:
    console.print(f"[dim]→ tool {name}: {json.dumps(args, ensure_ascii=False)[:220]}[/dim]")


@app.command()
def ask(
    query: str = typer.Argument(..., help="Your request in natural language."),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Show the LLM's tool calls."),
) -> None:
    """One-shot recommendation request through the local LLM."""
    settings = get_settings()
    _require_synced(settings)
    console.print("[cyan]Thinking (local LLM)…[/cyan]")
    answer = agent.run_agent(query, settings, on_tool_call=_log_tool if verbose else None)
    console.print(answer)


_RICH_TAG_RE = re.compile(r"\[/?[^\]]+\]")


def _strip_rich(text: str) -> str:
    return _RICH_TAG_RE.sub("", text).strip()


@app.command()
def chat(
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Show the LLM's tool calls."),
) -> None:
    """Interactive conversation keeping session history to refine recommendations."""
    settings = get_settings()
    _require_synced(settings)
    history: list[dict] = []
    seen_ids: set[int] = set()
    console.print("[bold]chat mode[/bold] — type [italic]/exit[/italic] to quit.")
    while True:
        try:
            query = Prompt.ask("[bold green]you[/bold green]")
        except (EOFError, KeyboardInterrupt):
            console.print()
            break
        query = query.strip()
        if query.lower() in ("/exit", "/quit", "exit", "quit"):
            break
        if not query:
            continue
        newly_shown: set[int] = set()
        answer = agent.run_agent(
            query,
            settings,
            history=history,
            on_tool_call=_log_tool if verbose else None,
            exclude_ids=seen_ids,
            shown_ids_out=newly_shown,
        )
        console.print(answer)
        seen_ids |= newly_shown
        plain_summary = _strip_rich(answer)[:800]
        history.append({"role": "user", "content": query})
        history.append({"role": "assistant", "content": plain_summary})
        if len(history) > 12:
            history = history[-12:]


if __name__ == "__main__":
    app()
