# AGENTS.md — anilist-recommender

Guide for coding agents working in this repository.

## Project overview

`anilist-recommender` is a local CLI that recommends **anime / manga / light novels /
manhwa / manhua** from the user's AniList profile. It combines:

- the profile's own list + AniList's **collaborative recommendation graph**,
- the **relational graph** (sequels, prequels, OVAs, films, cross-media adaptations),
- a **local CPU vector search** (`sqlite-vec`, `sentence-transformers`),
- a **local LLM** that selects the right tool and phrases "why" sentences.

It is **read-only against AniList** (GraphQL queries only) and **runs entirely locally**
for data + inference. No telemetry, no server component.

## Quick start

```bash
nix develop            # reproducible shell (uv, python313, sqlite, curl)
uv sync                # create .venv, install deps (uses uv.lock)
uv run anilist-rec --help
```

Common commands:

```bash
uv run anilist-rec config      # resolved settings + config path
uv run anilist-rec sync        # pull AniList profile + graph + embeddings
uv run anilist-rec profile     # taste profile (+ MMR-diversified Top 10)
uv run anilist-rec triage      # triage PLANNING into Start / Keep / Drop?
uv run anilist-rec ask "..."   # one-shot recommendation
uv run anilist-rec chat        # interactive session (tracks seen_ids)
uv run anilist-rec explain ... # deterministic scoring breakdown, no LLM
uv run anilist-rec sequels     # unseen franchise entries
```

## Repo layout

```
flake.nix                     # Nix package (buildPythonApplication) + devShell
pyproject.toml                # hatchling, deps, ruff (line-length 100)
config.example.toml           # committed template; config.toml is gitignored
README.md                     # user-facing docs (French)
src/anilist_recommender/
  config.py                   # Settings, config-file lookup, env precedence
  graphql_client.py           # AniList GraphQL queries, rate-limit/backoff
  db.py                       # SQLite schema, sqlite-vec, media queries, aliases
  scoring.py                  # affinity weights, graph score, franchise amortization
  embeddings.py               # CPU embeddings + vector search
  agent.py                    # OpenAI-compatible LLM agent, JEV gate, tool calls
  i18n.py                     # fr/en prose strings
  cli.py                      # Typer app (sync/profile/sequels/explain/ask/chat/config)
```

## Architecture notes

- **Config precedence** (highest wins): CLI argument > environment variable >
  `config.toml` > built-in default.
- **Config lookup order**: `$ANILIST_CONFIG` → `./config.toml` → 
  `$XDG_CONFIG_HOME/anilist-recommender/config.toml` (default `~/.config`).
  Note: a `config.toml` in the current directory **shadows** the XDG one.
- **Data dir default**: `$XDG_CACHE_HOME/anilist-recommender`
  (`~/.cache/anilist-recommender`) — the DB, taste profile and embeddings are
  regenerable via `sync`. Override with `data_dir` / `$ANILIST_DATA_DIR`.
- **DB schema version** is `db.SCHEMA_VERSION`; `cli._require_synced` refuses
  commands on a stale schema. **Bump `SCHEMA_VERSION` whenever the schema changes**
  and re-run `sync` (the DB is rebuilt atomically in a single transaction).
- **Sync** is atomic (one transaction) and reuses unchanged embeddings via a cache.
  It must never leave a half-written DB on failure.
- **Embeddings** always run on **CPU** (`device="cpu"`) so the LLM keeps all VRAM.
  The model is a module-level singleton.
- **Scoring**: `GraphScore` is normalized (average-rank for ties) + symmetrically
  amortized per franchise (`1/sqrt(rank)`), with planning decay, Bayesian quality
  factor, and intra-pool normalized vector similarity. Final weights:
  - with semantic query: `0.45 graph / 0.30 similarity / 0.10 planning / 0.15 quality`
  - without query, with `taste_vec`: `0.55 graph / 0.20 taste / 0.10 planning / 0.15 quality`
  - without either: `0.75 graph / 0.15 quality / 0.10 planning`
  - Results are diversified with pure-Python `mmr_rerank` (cap 1 entry per franchise root).
- **`taste_vec` & `relations_cache`**: `sync` embeds both candidates and engaged
  list works (reusing `embedding_cache`), computes franchise-amortized global +
  per-medium (`ANIME` / `MANGA`) taste centroids in `meta`, and caches fetched
  relation edges in `relations_cache` (21-day TTL) across syncs.
- **Discovery exclusions**: all non-`PLANNING` statuses (`CURRENT`, `PAUSED`,
  `REPEATING`, `COMPLETED`, `DROPPED`) are excluded from discovery candidates,
  `sequels`, and `cross-media` targets.
- **Agent**: uses the official `openai` SDK pointed at a local OpenAI-compatible
  endpoint (lazy-imported so non-LLM CLI commands start fast). Three tools
  (`search_new_recommendations`, `find_unseen_franchise_entries`,
  `find_cross_media_adaptations`). Titles/formats/ratings are always rendered by
  code, never invented by the model. A second annotated pass produces the "why"
  sentence (JSON, with fallbacks). `explain` replays the deterministic score
  without any LLM.

## AniList API constraints (measured — do not regress)

- Per-request **complexity cap ≈ 500**; cost is roughly 1 unit per relation edge.
  Batched queries stay well under it (e.g. relations chunks of 32).
- `Media.relations` does **not** accept `perPage` — `"Unknown argument perPage"`.
- The `Page` connection **silently truncates at 50 items** (no error). Keep
  `perPage` / chunk sizes ≤ 50; a fallback cannot catch this.
- Recommendation batches use aliased `Media(id: ...)` (no Page cap) — safe at
  `batch_size = 12` × 15 recommendations.
- Rate limit: ~90 req/min with adaptive throttling (backs off on 429 and reads
  `X-RateLimit-*`). Keep request counts low by batching; do not add per-item calls.
- `synonyms` on `Media` is the source of truth for nicknames; `db.resolve_media_by_alias`
  resolves titles + synonyms case-insensitively (longest match wins).
- Sync must be run with `git status` clean when building the flake: `src = self`
  means **only git-tracked files reach the Nix build**.

## LLM backend (Ollama vs llama-server)

- Defaults are intentionally **Ollama-oriented** so most users work out of the box:
  `llm_base_url = http://localhost:11434/v1`, `llm_model = llama3.1:8b`.
- To use **llama-server / llama.cpp**, set BOTH in `config.toml` (or env):
  `llm_base_url = http://127.0.0.1:8080/v1` and `llm_model` to the **server's model
  alias** (e.g. `unsloth/Llama-3.1-8B-Instruct-GGUF:Q4_K_M`). The alias must match
  `GET /v1/models`; an unknown alias returns HTTP 400 `model ... not found`.
- Env vars: `LLM_BASE_URL` / `LLM_MODEL`. Legacy `OLLAMA_BASE_URL` / `OLLAMA_MODEL`
  are still accepted as a fallback (see `_pick_legacy` in `config.py`).
- All requests use the OpenAI-compatible chat completions API; no Ollama-specific
  `options` / `extra_body` fields (removed — llama-server ignores them silently).
  Use standard top-level `temperature` / `max_tokens`.
- **JEV gate** (`_jev_p_yes`): sends `max_tokens=1`, `logprobs=True`,
  `top_logprobs=5` and softmaxes the Yes/No token probabilities. This relies on the
  model being a **non-reasoning** model whose first token is Y/N (works with
  llama3.1:8b). Reasoning models (e.g. gpt-oss) emit `<|channel|>` first and
  return `reasoning_content`; the gate degrades to 0.50, as does
  `response_format: json_object`. If you switch to a reasoning model, the gate and
  annotation JSON need rework.
- `response_format={"type": "json_object"}` is requested for annotations and
  retried once without it on failure. Code-side JSON parsing has line-by-line and
  collaborative-source fallbacks; never let LLM failure break the list.

## Conventions

- Python **≥3.13**, 4-space indent, ruff line-length 100, type hints on public
  functions, `from __future__ import annotations` where used.
- Prefer standard library + existing deps; do not add heavy frameworks.
- Keep user-facing prose localized via `i18n.t(...)`; titles come from
  `pick_title(media, settings.title_language)`.
- No secrets in code. `config.toml`, `data/`, `.venv/`, `uv.lock` (untracked),
  and Nix `result` artifacts are gitignored.
- Conventional Commits (`feat:`, `fix:`, `refactor:`, `perf:`, `docs:`, `chore:`).
- Do not commit generated Nix build outputs or the local database.

## Testing & validation

- Unit tests live in `tests/` (stdlib `unittest`, no extra deps required):
  - `python3 -m unittest discover -s tests -v` (also wired into `flake.nix` `checkPhase`)
  - `python3 -m py_compile src/anilist_recommender/*.py tests/*.py`
  - `uv run anilist-rec config` (settings resolution)
  - `nix build .#default` (package builds + runs tests; remember `git add` first)
  - targeted live smoke tests against the configured LLM endpoint (`/v1/models`,
    a logprobs request, a `json_object` request, and a `tools` request) when LLM
    behavior is touched.
- When changing the DB schema, bump `SCHEMA_VERSION`, re-sync, and verify
  `_require_synced` behaves.

## Environment quirks (NixOS)

- The Nix package flake uses `src = self` (git tree), so **untracked files are
  excluded** from `nix build` — `git add` new files before building.
- In the sandbox shell, `curl` may be absent; use `python3` + `urllib.request`
  for HTTP probes. Absolute paths like `/run/current-system/sw/bin/python3` may be
  needed.
- `uv sync` requires the flake devShell's `LD_LIBRARY_PATH` for manylinux wheels
  (`torch`, `sqlite-vec`).
- The package is built with `nix build .#default` (binary `anilist-rec`). This repo
  does not install itself into the NixOS system profile; that is configured
  separately in `/etc/nixos/customConfig/flakes.nix` and requires adding
  `anilist-rec` to `environment.systemPackages`.

## Don't do

- Don't change the default LLM to llama-server or another model — defaults stay
  Ollama-oriented; llama-server is opt-in via config.
- Don't raise `perPage`/chunk sizes above 50 (silent truncation) or add per-item
  fan-out that explodes request counts.
- Don't let the LLM invent titles, formats, or scores — everything numeric and
  structured must come from code.
- Don't rely on `response_format`/logprobs for reasoning models without adapting
  the JEV gate and annotation path.
- Don't commit `config.toml`, `data/`, or personal AniList data.
