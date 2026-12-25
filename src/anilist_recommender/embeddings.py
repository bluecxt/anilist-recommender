"""CPU-only embeddings + sqlite-vec cosine search.

The embedding model is *always* instantiated with ``device="cpu"`` so it never
touches the GPU — 100% of VRAM stays available for the LLM. The model is cached
as a module-level singleton so repeated `ask`/`chat` turns don't reload it.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import sqlite3
import warnings
from typing import TYPE_CHECKING, Any

# Set BEFORE importing sentence_transformers/transformers/tqdm so their notices
# and progress bars are silenced from the very first cold load.
os.environ.setdefault("TQDM_DISABLE", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

from .config import Settings

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

_model: SentenceTransformer | None = None


def _quiet_hf_logs() -> None:
    """Silence huggingface_hub's 'unauthenticated requests' notice — it fires on
    every cold model load (a metadata ping to the HF Hub) even though the model
    is cached locally. Noise, not an error: the anonymous download still works,
    and a free HF_TOKEN only raises rate limits."""
    for name in ("huggingface_hub", "transformers", "sentence_transformers", "filelock"):
        logging.getLogger(name).setLevel(logging.ERROR)
    warnings.filterwarnings("ignore", message=r".*unauthenticated requests.*")


def get_model(settings: Settings) -> SentenceTransformer:
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer

        _quiet_hf_logs()
        _model = SentenceTransformer(settings.embedding_model, device="cpu")
    return _model


def build_embedding_text(media: dict[str, Any]) -> str:
    """The exact string we embed for each candidate."""
    title_romaji = media.get("title_romaji") or ""
    title_english = media.get("title_english") or ""
    genres = ", ".join(media.get("genres") or [])
    top_tags = (media.get("tags") or [])[:12]
    tags = ", ".join(top_tags)
    studios = ", ".join(media.get("studios") or [])
    synopsis = media.get("description") or ""
    studio_bit = f" | Studios: {studios}" if studios else ""
    return (
        f"{title_romaji} | {title_english} | Genres: {genres} | "
        f"Tags: {tags}{studio_bit} | Synopsis: {synopsis}"
    )


def embed_texts(texts: list[str], settings: Settings) -> list[list[float]]:
    """Embed a batch of candidate documents on CPU (normalized to unit norm)."""
    if not texts:
        return []
    model = get_model(settings)
    prefixed = [settings.embedding_doc_prefix + text for text in texts]
    vectors = model.encode(
        prefixed,
        normalize_embeddings=True,
        batch_size=16,
        show_progress_bar=False,
        convert_to_numpy=True,
    )
    return [vector.tolist() for vector in vectors]


def embed_query(text: str, settings: Settings) -> list[float]:
    """Embed a semantic query on CPU."""
    model = get_model(settings)
    vector = model.encode(
        [settings.embedding_query_prefix + text],
        normalize_embeddings=True,
        batch_size=1,
        show_progress_bar=False,
        convert_to_numpy=True,
    )[0]
    return vector.tolist()


def content_hash(settings: Settings, text: str) -> str:
    """Cache key for one candidate: model + prefix are part of the hash, so a
    change of embedding model or prefix automatically invalidates every entry."""
    return hashlib.sha256((settings.embedding_doc_prefix + text).encode("utf-8")).hexdigest()


_MAX_VEC_KNN = 4096


def neighbor_similarities(
    db: sqlite3.Connection,
    anchor_text: str,
    candidate_ids: list[int],
    settings: Settings,
) -> dict[int, float]:
    """Document-to-document cosine similarity: rank candidates by proximity to an anchor media.

    Unlike :func:`query_similarities` (which embeds a *query* with the ``query:``
    prefix), the anchor is embedded as a *passage* (``passage:`` prefix) — the same
    representation the candidates were stored with — so "recommend like X" compares
    like with like.
    """
    if not candidate_ids:
        return {}
    anchor_vector = embed_texts([anchor_text], settings)[0]
    total = db.execute("SELECT COUNT(*) AS n FROM vec_media").fetchone()["n"]
    k = max(1, min(int(total), _MAX_VEC_KNN))
    rows = db.execute(
        "SELECT media_id, distance FROM vec_media WHERE embedding MATCH ? AND k = ?",
        (json.dumps(anchor_vector), k),
    ).fetchall()
    similarities: dict[int, float] = {}
    for row in rows:
        similarity = 1.0 - float(row["distance"])
        similarities[row["media_id"]] = max(0.0, min(1.0, similarity))
    return similarities


def store_vectors(db: sqlite3.Connection, vectors: list[tuple[int, list[float]]]) -> None:
    """Insert (media_id, embedding) rows into the vec_media virtual table.

    No commit: `sync` runs inside one transaction so the whole rebuild is atomic
    (P1 #9). The caller commits.
    """
    db.executemany(
        "INSERT INTO vec_media (media_id, embedding) VALUES (?, ?)",
        [(media_id, json.dumps(vector)) for media_id, vector in vectors],
    )


def query_similarities(
    db: sqlite3.Connection,
    query_text: str,
    candidate_ids: list[int],
    settings: Settings,
) -> dict[int, float]:
    """Cosine similarity in [0, 1] for every candidate vs the semantic query."""
    if not candidate_ids:
        return {}
    query_vector = embed_query(query_text, settings)
    # `k` must cover the WHOLE index, not just the filtered candidate set: the
    # top-N nearest neighbours of the query can be other media, and then the
    # filtered candidates would wrongly fall back to 0.0 similarity.
    total = db.execute("SELECT COUNT(*) AS n FROM vec_media").fetchone()["n"]
    k = max(1, min(int(total), _MAX_VEC_KNN))
    sql = (
        "SELECT media_id, distance FROM vec_media "
        f"WHERE embedding MATCH ? AND k = {k}"
    )
    rows = db.execute(sql, (json.dumps(query_vector),)).fetchall()
    similarities: dict[int, float] = {}
    for row in rows:
        similarity = 1.0 - float(row["distance"])
        similarities[row["media_id"]] = max(0.0, min(1.0, similarity))
    return similarities


def _normalize(vec: list[float]) -> list[float] | None:
    norm = math.sqrt(sum(x * x for x in vec))
    if norm <= 1e-12:
        return None
    return [x / norm for x in vec]


def _dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def compute_taste_vector(
    weighted_vectors: list[tuple[list[float], float]],
    negative_scale: float = 0.5,
) -> list[float] | None:
    """Build a unit-normalized taste centroid: positive centroid - scale * negative centroid.

    Returns None when there are no positive vectors (or the result collapses to zero).
    """
    pos_items = [(v, w) for v, w in weighted_vectors if w > 0.0 and v]
    if not pos_items:
        return None
    dim = len(pos_items[0][0])
    pos = [0.0] * dim
    pos_w = 0.0
    for vec, weight in pos_items:
        if len(vec) != dim:
            continue
        for i, val in enumerate(vec):
            pos[i] += val * weight
        pos_w += weight
    if pos_w <= 0.0:
        return None
    pos = [x / pos_w for x in pos]

    neg_items = [(v, -w) for v, w in weighted_vectors if w < 0.0 and len(v) == dim]
    if neg_items and negative_scale > 0.0:
        neg = [0.0] * dim
        neg_w = 0.0
        for vec, weight in neg_items:
            for i, val in enumerate(vec):
                neg[i] += val * weight
            neg_w += weight
        if neg_w > 0.0:
            neg = [x / neg_w for x in neg]
            # Scale negative pull proportionally to neg_w/pos_w so a single
            # drop never overpowers dozens of liked works.
            effective_scale = min(0.4, negative_scale * (neg_w / pos_w))
            pos = [p - effective_scale * n for p, n in zip(pos, neg)]

    return _normalize(pos)


def compute_taste_clusters(
    weighted_vectors: list[tuple[list[float], float]],
    max_k: int = 4,
    max_iter: int = 15,
) -> list[list[float]]:
    """Pure-Python spherical k-means over positive weighted vectors.

    Returns unit-normalized cluster centroids (or ``[]`` if there are no positives).
    """
    pos_items: list[tuple[list[float], float]] = []
    dim: int | None = None
    for vec, weight in weighted_vectors:
        if weight <= 0.0 or not vec:
            continue
        if dim is None:
            dim = len(vec)
        elif len(vec) != dim:
            continue
        normed = _normalize(vec)
        if normed is not None:
            pos_items.append((normed, float(weight)))
    if not pos_items or dim is None:
        return []

    k = min(max_k, max(1, len(pos_items) // 12))
    if k <= 1:
        centroid = [0.0] * dim
        for vec, weight in pos_items:
            for i, val in enumerate(vec):
                centroid[i] += val * weight
        normed_c = _normalize(centroid)
        return [normed_c] if normed_c is not None else []

    # Deterministic farthest-point initialization: seed with the highest-weight item.
    first_idx = max(range(len(pos_items)), key=lambda i: (pos_items[i][1], -i))
    chosen_indices = [first_idx]
    centroids = [list(pos_items[first_idx][0])]

    while len(centroids) < k:
        best_idx = -1
        best_min_sim = float("inf")
        for idx, (vec, _) in enumerate(pos_items):
            if idx in chosen_indices:
                continue
            max_sim = max(_dot(vec, c) for c in centroids)
            if max_sim < best_min_sim:
                best_min_sim = max_sim
                best_idx = idx
        if best_idx < 0:
            break
        chosen_indices.append(best_idx)
        centroids.append(list(pos_items[best_idx][0]))

    assignments = [-1] * len(pos_items)
    for _ in range(max_iter):
        changed = False
        new_assignments: list[int] = []
        for idx, (vec, _) in enumerate(pos_items):
            best_c = max(range(len(centroids)), key=lambda ci: (_dot(vec, centroids[ci]), -ci))
            new_assignments.append(best_c)
            if best_c != assignments[idx]:
                changed = True
        assignments = new_assignments
        if not changed:
            break

        sums = [[0.0] * dim for _ in range(len(centroids))]
        weights = [0.0] * len(centroids)
        for (vec, weight), ci in zip(pos_items, assignments):
            weights[ci] += weight
            target = sums[ci]
            for i, val in enumerate(vec):
                target[i] += val * weight
        for ci in range(len(centroids)):
            if weights[ci] > 0.0:
                normed_c = _normalize(sums[ci])
                if normed_c is not None:
                    centroids[ci] = normed_c

    return centroids


def load_taste_vector(db: sqlite3.Connection, media_type: str | None = None) -> list[float] | None:
    keys: list[str] = []
    if media_type == "ANIME":
        keys.append("taste_vector_anime")
    elif media_type == "MANGA":
        keys.append("taste_vector_manga")
    keys.append("taste_vector")
    for key in keys:
        row = db.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        if not row or not row["value"]:
            continue
        try:
            vec = json.loads(row["value"])
            if isinstance(vec, list) and vec:
                return [float(x) for x in vec]
        except (TypeError, ValueError):
            continue
    return None


def load_taste_clusters(
    db: sqlite3.Connection, media_type: str | None = None
) -> list[list[float]]:
    keys: list[str] = []
    if media_type == "ANIME":
        keys.append("taste_clusters_anime")
    elif media_type == "MANGA":
        keys.append("taste_clusters_manga")
    keys.append("taste_clusters")
    for key in keys:
        row = db.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        if not row or not row["value"]:
            continue
        try:
            clusters = json.loads(row["value"])
            if isinstance(clusters, list) and clusters:
                parsed = [
                    [float(x) for x in c]
                    for c in clusters
                    if isinstance(c, list) and c
                ]
                if parsed:
                    return parsed
        except (TypeError, ValueError):
            continue
    return []


def vector_similarities(
    db: sqlite3.Connection,
    query_vector: list[float],
    candidate_ids: list[int] | None = None,
) -> dict[int, float]:
    """Cosine similarity in [0, 1] for candidates against a precomputed unit vector."""
    if candidate_ids is not None and not candidate_ids:
        return {}
    total = db.execute("SELECT COUNT(*) AS n FROM vec_media").fetchone()["n"]
    k = max(1, min(int(total), _MAX_VEC_KNN))
    rows = db.execute(
        f"SELECT media_id, distance FROM vec_media WHERE embedding MATCH ? AND k = {k}",
        (json.dumps(query_vector),),
    ).fetchall()
    allowed = set(candidate_ids) if candidate_ids is not None else None
    similarities: dict[int, float] = {}
    for row in rows:
        mid = int(row["media_id"])
        if allowed is not None and mid not in allowed:
            continue
        similarity = 1.0 - float(row["distance"])
        similarities[mid] = max(0.0, min(1.0, similarity))
    return similarities


def load_vectors_by_ids(
    db: sqlite3.Connection, media_ids: list[int], model: str | None = None
) -> dict[int, list[float]]:
    """Fetch cached unit vectors for the given media IDs (zero ML import cost)."""
    unique_ids = sorted({int(mid) for mid in media_ids})
    if not unique_ids:
        return {}
    placeholders = ",".join("?" * len(unique_ids))
    sql = f"SELECT media_id, vector FROM embedding_cache WHERE media_id IN ({placeholders})"
    params: list[Any] = list(unique_ids)
    if model:
        sql += " AND model = ?"
        params.append(model)
    rows = db.execute(sql, params).fetchall()
    out: dict[int, list[float]] = {}
    for row in rows:
        try:
            vec = json.loads(row["vector"])
            if isinstance(vec, list) and vec:
                out[int(row["media_id"])] = [float(x) for x in vec]
        except (TypeError, ValueError):
            continue
    return out


def cosine_similarities_for_ids(
    db: sqlite3.Connection,
    query_vector: list[float],
    candidate_ids: list[int],
    model: str | None = None,
) -> dict[int, float]:
    """Exact cosine similarity in [0, 1] computed directly on cached unit vectors.

    Avoids sqlite-vec's hard ``k <= 4096`` cap and never clips filtered pools.
    """
    vectors = load_vectors_by_ids(db, candidate_ids, model=model)
    if not vectors or not query_vector:
        return {}
    dim = len(query_vector)
    similarities: dict[int, float] = {}
    for mid, vec in vectors.items():
        if len(vec) != dim:
            continue
        similarities[mid] = max(0.0, min(1.0, _dot(query_vector, vec)))
    return similarities


def max_cluster_similarities(
    db: sqlite3.Connection,
    clusters: list[list[float]],
    candidate_ids: list[int],
    model: str | None = None,
) -> dict[int, float]:
    """Exact max cosine similarity in [0, 1] against a list of unit taste clusters."""
    if not clusters or not candidate_ids:
        return {}
    vectors = load_vectors_by_ids(db, candidate_ids, model=model)
    if not vectors:
        return {}
    similarities: dict[int, float] = {}
    for mid, vec in vectors.items():
        dim = len(vec)
        sims = [_dot(vec, c) for c in clusters if len(c) == dim]
        if sims:
            similarities[mid] = max(0.0, min(1.0, max(sims)))
    return similarities


def mmr_rerank(
    items: list[dict[str, Any]],
    vectors_by_id: dict[int, list[float]],
    root_of: dict[int, int] | None = None,
    *,
    limit: int,
    lambda_param: float = 0.72,
    max_per_franchise: int = 1,
) -> list[dict[str, Any]]:
    """Maximal Marginal Relevance reranking with per-franchise cap.

    Assumes ``items`` are already sorted by ``final_score`` descending and that
    vectors in ``vectors_by_id`` are unit-normalized. Falls back cleanly to
    relevance-only ordering when vectors are missing.
    """
    if not items or limit <= 0:
        return []
    root_of = root_of or {}
    remaining = list(items)
    selected: list[dict[str, Any]] = []
    franchise_counts: dict[int, int] = {}

    while remaining and len(selected) < limit:
        best_idx = -1
        best_mmr = -1e9
        for idx, cand in enumerate(remaining):
            mid = int(cand["media_id"])
            root = root_of.get(mid, mid)
            if max_per_franchise > 0 and franchise_counts.get(root, 0) >= max_per_franchise:
                continue
            relevance = float(cand.get("final_score") or 0.0)
            if not selected or mid not in vectors_by_id:
                mmr_score = lambda_param * relevance if selected else relevance
            else:
                vec = vectors_by_id[mid]
                max_sim = max(
                    (_dot(vec, vectors_by_id[int(s["media_id"])]) for s in selected if int(s["media_id"]) in vectors_by_id),
                    default=0.0,
                )
                max_sim = max(0.0, min(1.0, max_sim))
                mmr_score = lambda_param * relevance - (1.0 - lambda_param) * max_sim
            if mmr_score > best_mmr:
                best_mmr = mmr_score
                best_idx = idx
        if best_idx < 0:
            break
        chosen = remaining.pop(best_idx)
        chosen_id = int(chosen["media_id"])
        chosen_root = root_of.get(chosen_id, chosen_id)
        franchise_counts[chosen_root] = franchise_counts.get(chosen_root, 0) + 1
        selected.append(chosen)

    return selected
