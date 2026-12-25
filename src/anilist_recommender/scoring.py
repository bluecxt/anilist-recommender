"""Deterministic scoring — the LLM never guesses your taste.

V2 additions:
* Unified progress ratio (anime episodes / manga chapters / LN volumes / 20-chapter
  engagement threshold for ongoing works).
* Structural relation maps (prequel / parent) from the `relations` graph.
* Prequel Gatekeeping + Root Score Transfer: a discovered sequel whose prequel is
  not completed is removed and its GraphScore is transferred onto the root,
  resolved **multi-hop** through the prequel/parent chain.
* Franchise echo-chamber amortization: watching 6 seasons of a franchise is ONE
  attachment, not six — contributions (positive **and** negative) from the same
  franchise root are damped by ``1/sqrt(rank)``.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from .graphql_client import normalize_media, normalize_relation_node


def clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def compute_progress_ratio(
    media: dict[str, Any], status: str, progress: int, progress_volumes: int = 0
) -> float:
    """Fraction of the media consumed, in [0, 1]."""
    if status == "COMPLETED":
        return 1.0
    progress = progress or 0
    if media.get("type") == "ANIME":
        total = media.get("episodes") or 12
        consumed = progress
    else:
        # MANGA / NOVEL: chapters, else volumes, else a 20-chapter engagement estimate.
        if media.get("chapters"):
            total = media.get("chapters")
            consumed = progress
        elif media.get("volumes"):
            total = media.get("volumes")
            consumed = progress_volumes or 0
        else:
            total = 20
            consumed = progress
    if not total or total <= 0:
        return 0.0
    return min(1.0, consumed / total)


def compute_affinity(
    status: str,
    score: float,
    repeat: int,
    progress_ratio: float,
    mu: float,
    sigma: float,
    is_favourite: bool,
) -> tuple[float, float]:
    sigma = max(sigma, 10.0)
    z = (score - mu) / sigma if score > 0 else 0.0

    if status == "COMPLETED":
        if score > 0:
            weight = clamp(z * 1.2, -1.5, 2.5)
            if 0.0 <= z <= 0.05:
                weight = max(weight, 0.25)
        else:
            weight = 0.5
    elif status == "REPEATING":
        if score > 0:
            weight = clamp(z * 1.2, -1.5, 2.5)
        else:
            weight = 0.5
    elif status == "CURRENT":
        if score > 0:
            weight = clamp(z, -0.5, 1.8)
        else:
            weight = 0.8 if progress_ratio > 0.5 else 0.4
    elif status == "PAUSED":
        if score > 0:
            weight = clamp(z * 0.6, -1.0, 0.8)
        elif progress_ratio < 0.25:
            weight = -0.5
        else:
            weight = 0.1
    elif status == "DROPPED":
        if score == 0:
            weight = -2.0
        else:
            weight = clamp(z * 1.5 - 1.0, -3.0, -0.5)
    else:
        weight = 0.0  # PLANNING

    if status == "REPEATING" or repeat > 0:
        weight = min(weight + 1.5, 3.0)

    if is_favourite:
        weight = max(weight + 2.0, 3.5)

    return weight, z


@dataclass
class Work:
    media_id: int
    media: dict[str, Any]
    status: str
    score: float
    progress: int
    progress_volumes: int
    repeat: int
    updated_at: int
    progress_ratio: float
    weight: float
    z_score: float
    is_favourite: bool


def build_works(
    entries: list[dict[str, Any]],
    fav_ids: set[int],
    stats: dict[str, dict[str, float]],
) -> list[Work]:
    works: list[Work] = []
    seen_ids: set[int] = set()
    for entry in entries:
        media = normalize_media(entry.get("media") or {})
        media_id = media["id"]
        if media_id is None or media_id in seen_ids:
            continue
        seen_ids.add(media_id)
        status = entry.get("status") or ""
        score = float(entry.get("score") or 0.0)
        progress = int(entry.get("progress") or 0)
        progress_volumes = int(entry.get("progressVolumes") or 0)
        repeat = int(entry.get("repeat") or 0)
        updated_at = int(entry.get("updatedAt") or 0)

        stat = stats.get("anime" if media["type"] == "ANIME" else "manga", {})
        mu = float(stat.get("mean_score", 0.0))
        sigma = float(stat.get("std_dev", 0.0))

        ratio = compute_progress_ratio(media, status, progress, progress_volumes)
        is_fav = media_id in fav_ids
        weight, z = compute_affinity(status, score, repeat, ratio, mu, sigma, is_fav)

        works.append(
            Work(
                media_id=media_id,
                media=media,
                status=status,
                score=score,
                progress=progress,
                progress_volumes=progress_volumes,
                repeat=repeat,
                updated_at=updated_at,
                progress_ratio=ratio,
                weight=weight,
                z_score=z,
                is_favourite=is_fav,
            )
        )
    return works


@dataclass
class Candidate:
    media_id: int
    media: dict[str, Any]
    graph_score: float = 0.0
    planning_bonus: float = 0.0
    source_pool: str = "DISCOVERY"
    positive_sources: list[dict[str, Any]] = field(default_factory=list)
    negative_warnings: list[dict[str, Any]] = field(default_factory=list)


def _source_evidence(work: Work, rating: int) -> dict[str, Any]:
    """Language-neutral evidence about a recommending source, stored in the DB.

    Keeps the title in all three languages + the user's own 0-100 score + list
    status, so the display layer can phrase it in French with the *configured*
    ``title_language`` — the pre-formatted-string approach froze titles in romaji.
    """
    return {
        "media_id": work.media_id,
        "type": work.media.get("type"),
        "title_romaji": work.media.get("title_romaji"),
        "title_english": work.media.get("title_english"),
        "title_native": work.media.get("title_native"),
        "score": work.score,
        "status": work.status,
        "rating": rating,
        "weight": work.weight,
    }


def chain_root(
    media_id: int,
    prequel_of: dict[int, int],
    parent_of: dict[int, int],
    limit: int = 40,
) -> int:
    """Follow prequel (then parent) links up to the franchise root, cycle-safe.

    ``prequel_of[X] = Y`` means *Y is X's prequel*, so the walk goes to the
    oldest entry. A ``parent`` link is only used when no prequel link exists.
    """
    current = media_id
    seen: list[int] = []
    seen_pos: dict[int, int] = {}
    for _ in range(limit):
        nxt = prequel_of.get(current) or parent_of.get(current)
        if nxt is None:
            return current
        if nxt in seen_pos:
            cycle = seen[seen_pos[nxt] :] + [current]
            return min(cycle)
        seen_pos[current] = len(seen)
        seen.append(current)
        current = nxt
    return current


def amortize_contributions(
    contributions: list[tuple[int, float]], root_of: dict[int, int]
) -> list[tuple[int, float]]:
    """Damp contributions sharing a franchise root (echo-chamber guard).

    Watching 6 seasons of a franchise is ONE attachment, not six independent
    votes — and dropping 3 entries of the same saga is ONE aversion, not three.
    Inside each root group both **positive and negative** contributions are
    damped by ``1/sqrt(rank)`` (rank = descending |contribution|, source_id as
    tiebreaker so the result is deterministic across call sites). The strongest
    signal keeps full weight; redundant same-franchise signals are down-weighted.
    Zero contributions pass through untouched.
    """
    groups: dict[int, list[tuple[int, float]]] = defaultdict(list)
    for source_id, contribution in contributions:
        groups[root_of.get(source_id, source_id)].append((source_id, contribution))

    damped: list[tuple[int, float]] = []
    for items in groups.values():
        positives = sorted(
            (item for item in items if item[1] > 0.0), key=lambda item: (-item[1], item[0])
        )
        negatives = sorted(
            (item for item in items if item[1] < 0.0), key=lambda item: (item[1], item[0])
        )
        for rank, (source_id, contribution) in enumerate(positives, start=1):
            damped.append((source_id, contribution / math.sqrt(rank)))
        for rank, (source_id, contribution) in enumerate(negatives, start=1):
            damped.append((source_id, contribution / math.sqrt(rank)))
        damped.extend(item for item in items if item[1] == 0.0)
    return damped


def compute_graph_scores(
    works: list[Work],
    rec_edges: list[tuple[int, int, dict[str, Any]]],
    prequel_of: dict[int, int] | None = None,
    parent_of: dict[int, int] | None = None,
) -> list[Candidate]:
    works_by_id: dict[int, Work] = {w.media_id: w for w in works}
    status_by_id: dict[int, str] = {w.media_id: w.status for w in works}
    planning_ids: set[int] = {w.media_id for w in works if w.status == "PLANNING"}

    # Franchise roots of the SOURCE works, used to amortize the echo chamber
    # (P0 #3): several seasons of the same franchise must not vote six times.
    prequel_of = prequel_of or {}
    parent_of = parent_of or {}
    root_of: dict[int, int] = {
        w.media_id: chain_root(w.media_id, prequel_of, parent_of) for w in works
    }

    edges: dict[int, dict[int, int]] = defaultdict(dict)
    discovered_media: dict[int, dict[str, Any]] = {}

    for source_id, rating, raw_target in rec_edges:
        if rating is None or rating <= 0:
            continue
        target = normalize_media(raw_target or {})
        target_id = target["id"]
        if target_id is None:
            continue
        target_status = status_by_id.get(target_id)
        if target_status and target_status != "PLANNING":
            continue
        discovered_media[target_id] = target
        current = edges[target_id].get(source_id, -10**9)
        if rating > current:
            edges[target_id][source_id] = rating

    candidates: dict[int, Candidate] = {}
    for pid in planning_ids:
        candidates[pid] = Candidate(media_id=pid, media=works_by_id[pid].media)

    for did, media in discovered_media.items():
        if did in candidates:
            # Preserve richer fields (studios, popularity, duration) from user_list.
            existing = candidates[did].media
            merged = dict(media)
            for key in ("studios", "popularity", "duration", "synonyms", "description"):
                if not merged.get(key) and existing.get(key):
                    merged[key] = existing[key]
            candidates[did].media = merged
        else:
            candidates[did] = Candidate(media_id=did, media=media)

    for media_id, source_ratings in edges.items():
        cand = candidates[media_id]
        contributions: list[tuple[int, float]] = []
        for source_id, rating in source_ratings.items():
            work = works_by_id.get(source_id)
            if work is None:
                continue
            contributions.append(
                (source_id, work.weight * math.log1p(max(0.0, float(rating))))
            )
        damped = amortize_contributions(contributions, root_of)

        total = 0.0
        positive: list[tuple[float, dict[str, Any]]] = []
        negative: list[dict[str, Any]] = []
        for source_id, contribution in damped:
            work = works_by_id[source_id]
            rating = source_ratings[source_id]
            total += contribution
            source = _source_evidence(work, rating)
            if work.weight > 0.5:
                positive.append((contribution, source))
            elif work.weight < 0.0:
                negative.append(source)
        pop = int(cand.media.get("popularity") or 1000)
        hub_damp = 1.0 / (1.0 + 0.15 * math.log10(max(pop, 1000) / 1000.0))
        cand.graph_score = total * hub_damp
        positive.sort(key=lambda pair: -pair[0])
        cand.positive_sources = [evidence for _, evidence in positive]
        cand.negative_warnings = negative

    for media_id, cand in candidates.items():
        in_planning = media_id in planning_ids
        in_discovery = media_id in discovered_media
        cand.planning_bonus = 1.0 if in_planning else 0.0
        if in_planning and in_discovery:
            cand.source_pool = "BOTH"
        elif in_planning:
            cand.source_pool = "PLANNING"
        else:
            cand.source_pool = "DISCOVERY"

    return list(candidates.values())


def derive_prequel_parent_maps(
    relation_triples: list[tuple[int, str, int]],
) -> tuple[dict[int, int], dict[int, int]]:
    """Derive ``prequel_of`` / ``parent_of`` from ``(source, type, target)`` triples.

    AniList direction: ``X --SEQUEL--> Y`` = *Y is the sequel of X* (so X is Y's
    prequel); ``X --PREQUEL--> Y`` = *Y is the prequel of X*; ``X --PARENT--> Y``
    = *Y is X's franchise parent*.
    """
    prequel_of: dict[int, int] = {}
    parent_of: dict[int, int] = {}
    for source_id, relation_type, target_id in relation_triples:
        if relation_type == "SEQUEL":
            prequel_of[target_id] = source_id
        elif relation_type == "PREQUEL":
            prequel_of[source_id] = target_id
        elif relation_type == "PARENT":
            parent_of[source_id] = target_id
    return prequel_of, parent_of


def build_relation_maps(
    relation_edges: list[tuple[int, str, dict[str, Any]]],
) -> tuple[dict[int, int], dict[int, int], list[dict[str, Any]]]:
    """Derive prequel/parent maps + denormalized `media_relations` rows.

    ``relation_edges`` items are ``(source_id, relation_type, raw_target_node)``.
    """
    triples: list[tuple[int, str, int]] = []
    rows: list[dict[str, Any]] = []

    for source_id, relation_type, raw_target in relation_edges:
        target = normalize_relation_node(raw_target or {})
        target_id = target.get("id")
        if target_id is None:
            continue
        triples.append((source_id, relation_type, target_id))
        rows.append(
            {
                "source_id": source_id,
                "target_id": target_id,
                "relation_type": relation_type,
                "target_type": target.get("type"),
                "target_format": target.get("format"),
                "target_country": target.get("country"),
                "target_status": target.get("status"),
                "target_title_romaji": target.get("title_romaji"),
                "target_title_english": target.get("title_english"),
                "target_title_native": target.get("title_native"),
                "target_episodes": target.get("episodes"),
                "target_chapters": target.get("chapters"),
                "target_volumes": target.get("volumes"),
                "target_score": target.get("average_score"),
            }
        )
    prequel_of, parent_of = derive_prequel_parent_maps(triples)
    return prequel_of, parent_of, rows


def apply_prequel_gatekeeping(
    works: list[Work],
    candidates: list[Candidate],
    prequel_of: dict[int, int],
    parent_of: dict[int, int],
) -> list[Candidate]:
    """Remove discovered sequels whose prequel/parent is not completed.

    Their GraphScore (+ deduplicated sources/warnings) is transferred onto the
    deepest candidate ancestor resolved **multi-hop** through the mixed
    prequel/parent chain (``prequel_of`` preferred, then ``parent_of``). Sources
    already present on the target are NOT double-counted in ``graph_score`` or
    duplicated in ``positive_sources`` / ``negative_warnings``.
    """
    completed = {w.media_id for w in works if w.status in ("COMPLETED", "REPEATING")}
    cand_by_id = {c.media_id: c for c in candidates}
    gated: set[int] = set()

    def _merge_sources(existing: list[dict[str, Any]], incoming: list[dict[str, Any]]) -> list[dict[str, Any]]:
        by_id: dict[int, dict[str, Any]] = {}
        order: list[int] = []
        for src in existing + incoming:
            sid = src.get("media_id")
            if sid is None:
                continue
            sid = int(sid)
            if sid not in by_id:
                by_id[sid] = src
                order.append(sid)
            elif int(src.get("rating") or 0) > int(by_id[sid].get("rating") or 0):
                by_id[sid] = src
        return [by_id[sid] for sid in order]

    for candidate in candidates:
        if candidate.source_pool != "DISCOVERY":
            continue  # never gate my own planning list
        prequel = prequel_of.get(candidate.media_id)
        parent = parent_of.get(candidate.media_id)
        if prequel is not None and prequel not in completed:
            start_node = prequel
        elif parent is not None and parent not in completed:
            start_node = parent
        else:
            continue

        # Walk the mixed chain upward: [direct ancestor, …, root].
        chain: list[int] = []
        seen: set[int] = set()
        current: int | None = start_node
        while current is not None and current not in seen:
            seen.add(current)
            chain.append(current)
            current = prequel_of.get(current) or parent_of.get(current)

        target = None
        for node in reversed(chain):  # root-first (deepest candidate ancestor)
            if node not in gated and node in cand_by_id:
                target = cand_by_id[node]
                break

        gated.add(candidate.media_id)
        if target is not None:
            existing_pos_ids = {
                int(s["media_id"]) for s in target.positive_sources if s.get("media_id") is not None
            }
            existing_neg_ids = {
                int(s["media_id"]) for s in target.negative_warnings if s.get("media_id") is not None
            }
            existing_all_ids = existing_pos_ids | existing_neg_ids
            all_incoming = candidate.positive_sources + candidate.negative_warnings
            if all_incoming:
                novel_contribs: list[tuple[int, float]] = []
                seen_incoming: set[int] = set()
                for src in all_incoming:
                    sid = src.get("media_id")
                    if sid is None:
                        continue
                    sid = int(sid)
                    if sid in existing_all_ids or sid in seen_incoming:
                        continue
                    seen_incoming.add(sid)
                    weight = float(src.get("weight") or 0.0)
                    rating = float(src.get("rating") or 0.0)
                    novel_contribs.append((sid, weight * math.log1p(max(0.0, rating))))
                if novel_contribs:
                    src_root_of = {
                        sid: chain_root(sid, prequel_of, parent_of) for sid, _ in novel_contribs
                    }
                    damped_novel = amortize_contributions(novel_contribs, src_root_of)
                    target.graph_score += sum(c for _, c in damped_novel)
            else:
                target.graph_score += candidate.graph_score
            target.positive_sources = _merge_sources(
                target.positive_sources, candidate.positive_sources
            )
            target.negative_warnings = _merge_sources(
                target.negative_warnings, candidate.negative_warnings
            )

    return [c for c in candidates if c.media_id not in gated]


def annotate_roots(
    media_items: list[dict[str, Any]],
    prequel_of: dict[int, int],
    parent_of: dict[int, int],
) -> None:
    """Set ``prequel_id`` / ``parent_id`` / ``is_root`` on each media dict in place."""
    for media in media_items:
        media_id = media.get("id")
        media["prequel_id"] = prequel_of.get(media_id)
        media["parent_id"] = parent_of.get(media_id)
        media["is_root"] = 1 if (media["prequel_id"] is None and media["parent_id"] is None) else 0


def compute_franchise_stats(
    media_items: list[dict[str, Any]],
    prequel_of: dict[int, int],
    parent_of: dict[int, int],
) -> None:
    """Annotate each media dict with ``season_number`` + ``franchise_episodes``.

    ``season_number`` = position in the prequel chain (root = 1); computed only
    from SEQUEL/PREQUEL links, never the PARENT umbrella. ``franchise_episodes``
    = sum of episodes of every anime sharing the same franchise root that is
    present locally. Only relations involving the user's own list were fetched,
    so an unknown/partial franchise degrades gracefully to the entry's own
    episode count.
    """
    groups: dict[int, list[dict[str, Any]]] = defaultdict(list)
    roots: dict[int, int] = {}
    seen_ids: set[int] = set()
    for media in media_items:
        mid = media.get("id")
        if mid is None:
            continue
        root = chain_root(mid, prequel_of, parent_of)
        roots[mid] = root
        if mid not in seen_ids:
            seen_ids.add(mid)
            groups[root].append(media)

    total_by_root: dict[int, int] = {}
    for root, items in groups.items():
        total_by_root[root] = sum(
            int(item.get("episodes") or 0) for item in items if item.get("type") == "ANIME"
        )

    def _season(mid: int) -> int:
        depth = 0
        current, seen = mid, set()
        while current is not None and current not in seen:
            seen.add(current)
            nxt = prequel_of.get(current)
            if nxt is None:
                break
            current = nxt
            depth += 1
        return depth + 1

    for media in media_items:
        mid = media.get("id")
        if mid is None:
            continue
        if media.get("type") == "ANIME":
            media["season_number"] = _season(mid)
            media["franchise_episodes"] = total_by_root.get(roots[mid])
        else:
            media["season_number"] = None
            media["franchise_episodes"] = None


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def build_taste_profile(
    username: str,
    works: list[Work],
    stats: dict[str, dict[str, float]],
) -> dict[str, Any]:
    genre_score: dict[str, float] = defaultdict(float)
    genre_count: dict[str, int] = defaultdict(int)
    tag_score: dict[str, float] = defaultdict(float)
    tag_count: dict[str, int] = defaultdict(int)
    studio_score: dict[str, float] = defaultdict(float)
    studio_count: dict[str, int] = defaultdict(int)
    engaged_tag_count: dict[str, int] = defaultdict(int)
    anti_tag_count: dict[str, int] = defaultdict(int)
    total_engaged = 0
    total_anti = 0

    favourites: list[dict[str, str | None]] = []
    anime_lengths: list[float] = []
    manga_lengths: list[float] = []

    for work in works:
        media = work.media
        if work.is_favourite:
            favourites.append({"romaji": media.get("title_romaji"), "english": media.get("title_english")})
        if work.status == "PLANNING":
            continue
        total_engaged += 1
        for tag in media.get("tags") or []:
            engaged_tag_count[tag] += 1
        if work.weight > 0:
            for genre in media.get("genres") or []:
                genre_score[genre] += work.weight
                genre_count[genre] += 1
            tag_ranks = media.get("tag_ranks") or {}
            for tag in media.get("tags") or []:
                tag_weight = max(0.2, tag_ranks.get(tag, 70) / 100.0)
                tag_score[tag] += work.weight * tag_weight
                tag_count[tag] += 1
            for studio in media.get("studios") or []:
                studio_score[studio] += work.weight
                studio_count[studio] += 1
        if work.status == "DROPPED" or work.weight < 0:
            total_anti += 1
            for tag in media.get("tags") or []:
                anti_tag_count[tag] += 1
        if work.weight > 0.5:
            if media.get("type") == "ANIME" and media.get("episodes"):
                anime_lengths.append(float(media["episodes"]))
            elif media.get("type") == "MANGA" and media.get("chapters"):
                manga_lengths.append(float(media["chapters"]))

    def top(score_map: dict[str, float], count_map: dict[str, int], n: int) -> list[dict[str, Any]]:
        items = sorted(score_map.items(), key=lambda kv: (-kv[1], kv[0]))[:n]
        return [{"name": name, "score": round(score, 2), "count": count_map[name]} for name, score in items]

    # Rank anti-tags by Laplace-smoothed lift (dislike rate with tag / global
    # dislike rate) so universally common AniList tags don't dominate both
    # `top_tags` and `anti_tags`.
    base_rate = total_anti / total_engaged if total_engaged else 0.0
    min_anti_count = 2 if total_anti >= 5 else 1
    anti_scored: list[tuple[str, int, float]] = []
    if base_rate > 0.0:
        for name, count in anti_tag_count.items():
            if count < min_anti_count:
                continue
            denom = engaged_tag_count.get(name, count)
            smoothed_rate = (count + 0.5) / (denom + 1.0)
            lift = smoothed_rate / base_rate
            if lift > 1.05:
                anti_scored.append((name, count, lift))
    anti_scored.sort(key=lambda item: (-item[2], -item[1], item[0]))
    anti_tags = [
        {"name": name, "count": count, "lift": round(lift, 2)}
        for name, count, lift in anti_scored[:10]
    ]

    return {
        "username": username,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "stats": stats,
        "top_genres": top(genre_score, genre_count, 15),
        "top_tags": top(tag_score, tag_count, 15),
        "top_studios": top(studio_score, studio_count, 10),
        "anti_tags": anti_tags,
        "preferred_length": {
            "anime_avg_episodes": round(_mean(anime_lengths), 1),
            "manga_avg_chapters": round(_mean(manga_lengths), 1),
        },
        "favourites": favourites,
    }
