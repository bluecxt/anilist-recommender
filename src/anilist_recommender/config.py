"""Central configuration for anilist-recommender.

Precedence (highest wins):

    CLI argument > environment variable > config.toml > built-in default

The config file is optional TOML, looked up in this order (first match wins):

    1. ``$ANILIST_CONFIG`` (explicit path)
    2. ``./config.toml`` (current directory)
    3. ``$XDG_CONFIG_HOME/anilist-recommender/config.toml`` (default ``~/.config``)

See ``config.example.toml`` for the available keys.

The data directory defaults to the XDG *cache* directory
(``$XDG_CACHE_HOME/anilist-recommender``, default ``~/.cache``) because the
local database, taste profile and embeddings are fully regenerable (a sync
re-builds them from AniList).
"""

from __future__ import annotations

import os
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path

ANILIST_GRAPHQL_URL = "https://graphql.anilist.co"
CONFIG_FILENAME = "config.toml"

# Dense embedding dimension for the models we support. Used to size the
# sqlite-vec virtual table at sync time.
EMBEDDING_DIMS: dict[str, int] = {
    "intfloat/multilingual-e5-small": 384,
    "intfloat/multilingual-e5-base": 768,
    "intfloat/multilingual-e5-large": 1024,
    "BAAI/bge-m3": 1024,
}

# AniList exposes three title variants; any may be null so we fall back.
TITLE_LANGUAGES = ("english", "romaji", "native")

# Output prose language (labels + LLM 'why' blurbs). Titles use title_language.
OUTPUT_LANGUAGES = ("fr", "en")


def pick_title(media: dict, language: str = "english") -> str:
    """Best-effort title in the requested language, with fallbacks.

    ``english`` → English, ``romaji`` → romanized Japanese, ``native`` → Japanese
    script. Each falls back through the other two before giving up on the id.
    """
    order = {
        "native": ("title_native", "title_romaji", "title_english"),
        "romaji": ("title_romaji", "title_english", "title_native"),
        "english": ("title_english", "title_romaji", "title_native"),
    }.get(language, ("title_english", "title_romaji", "title_native"))
    for key in order:
        value = media.get(key)
        if value:
            return str(value)
    return f"#{media.get('id')}"


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    db_path: Path
    taste_profile_path: Path

    username: str | None

    # OpenAI-compatible LLM endpoint (llama-server / llama.cpp, or Ollama).
    # All VRAM is reserved for the LLM (embeddings always run on CPU).
    llm_base_url: str
    llm_model: str

    # Embeddings always run on CPU (device="cpu") — see embeddings.py.
    embedding_model: str
    embedding_dim: int

    # Collaborative graph budget: how many list entries (ranked by
    # |affinity_weight|) get their `recommendations` pulled from AniList.
    max_graph_sources: int
    request_interval: float

    # Preferred title language for display: "english" | "romaji" | "native".
    title_language: str

    # Output prose language (labels + LLM 'why' blurbs): "fr" | "en".
    language: str

    # Include adult (hentai) titles in search results. Off by default.
    allow_adult: bool

    config_path: Path | None

    @property
    def embedding_query_prefix(self) -> str:
        """`intfloat/e5-*` models expect a `query: ` / `passage: ` prefix."""
        if self.embedding_model.startswith("intfloat/"):
            return "query: "
        return ""

    @property
    def embedding_doc_prefix(self) -> str:
        if self.embedding_model.startswith("intfloat/"):
            return "passage: "
        return ""


def _resolve_embedding_dim(model: str) -> int:
    return EMBEDDING_DIMS.get(model, 384)


def _default_data_dir() -> Path:
    """XDG cache dir: the DB/profile/embeddings are regenerable, not precious."""
    cache_base = Path(
        os.environ.get("XDG_CACHE_HOME", str(Path.home() / ".cache"))
    ).expanduser()
    return cache_base / "anilist-recommender"


def _find_config_file() -> Path | None:
    explicit = os.environ.get("ANILIST_CONFIG")
    if explicit:
        path = Path(explicit).expanduser()
        return path if path.is_file() else None

    cwd_config = Path.cwd() / CONFIG_FILENAME
    if cwd_config.is_file():
        return cwd_config

    xdg_base = Path(os.environ.get("XDG_CONFIG_HOME", str(Path.home() / ".config"))).expanduser()
    xdg_config = xdg_base / "anilist-recommender" / CONFIG_FILENAME
    if xdg_config.is_file():
        return xdg_config
    return None


def _load_config_file(path: Path | None) -> dict:
    if path is None:
        return {}
    try:
        with path.open("rb") as handle:
            return tomllib.load(handle)
    except tomllib.TOMLDecodeError as exc:
        print(
            f"Warning: malformed config file {path} ({exc}) — falling back to defaults.",
            file=sys.stderr,
        )
        return {}
    except OSError as exc:
        print(
            f"Warning: could not read config file {path} ({exc}) — falling back to defaults.",
            file=sys.stderr,
        )
        return {}


def _pick(file_cfg: dict, file_key: str, env_key: str, default):
    if env_key in os.environ:
        return os.environ[env_key]
    if file_key in file_cfg and file_cfg[file_key] is not None:
        return file_cfg[file_key]
    return default


def _pick_legacy(file_cfg: dict, new_key: str, new_env: str, old_key: str, old_env: str, default):
    """Prefer the new key/env; still accept the old Ollama-era ones for back-compat."""
    value = _pick(file_cfg, new_key, new_env, None)
    if value is not None:
        return value
    return _pick(file_cfg, old_key, old_env, default)


def _pick_int(file_cfg: dict, file_key: str, env_key: str, default: int) -> int:
    value = _pick(file_cfg, file_key, env_key, default)
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _pick_float(file_cfg: dict, file_key: str, env_key: str, default: float) -> float:
    value = _pick(file_cfg, file_key, env_key, default)
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _pick_bool(file_cfg: dict, file_key: str, env_key: str, default: bool) -> bool:
    value = _pick(file_cfg, file_key, env_key, default)
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in ("1", "true", "yes", "on")


def get_settings() -> Settings:
    """Build the immutable settings object (env + config file + defaults)."""
    config_path = _find_config_file()
    file_cfg = _load_config_file(config_path)

    data_dir = Path(str(_pick(file_cfg, "data_dir", "ANILIST_DATA_DIR", _default_data_dir()))).expanduser().resolve()
    embedding_model = str(
        _pick(file_cfg, "embedding_model", "EMBEDDING_MODEL", "intfloat/multilingual-e5-small")
    )

    username = _pick(file_cfg, "username", "ANILIST_USERNAME", None)
    username = str(username) if username else None

    title_language = str(
        _pick(file_cfg, "title_language", "ANILIST_TITLE_LANGUAGE", "english")
    ).lower()
    if title_language not in TITLE_LANGUAGES:
        title_language = "english"

    allow_adult = _pick_bool(file_cfg, "allow_adult", "ANILIST_ALLOW_ADULT", False)

    language = str(_pick(file_cfg, "language", "ANILIST_LANGUAGE", "fr")).lower()
    if language not in OUTPUT_LANGUAGES:
        language = "fr"

    return Settings(
        data_dir=data_dir,
        db_path=data_dir / "anilist_local.db",
        taste_profile_path=data_dir / "taste_profile.json",
        username=username,
        llm_base_url=str(
            _pick_legacy(
                file_cfg,
                "llm_base_url", "LLM_BASE_URL",
                "ollama_base_url", "OLLAMA_BASE_URL",
                "http://localhost:11434/v1",
            )
        ),
        llm_model=str(
            _pick_legacy(
                file_cfg,
                "llm_model", "LLM_MODEL",
                "ollama_model", "OLLAMA_MODEL",
                "llama3.1:8b",
            )
        ),
        embedding_model=embedding_model,
        embedding_dim=_resolve_embedding_dim(embedding_model),
        max_graph_sources=_pick_int(file_cfg, "max_graph_sources", "ANILIST_MAX_GRAPH_SOURCES", 60),
        request_interval=_pick_float(file_cfg, "request_interval", "ANILIST_REQUEST_INTERVAL", 0.85),
        title_language=title_language,
        language=language,
        allow_adult=allow_adult,
        config_path=config_path,
    )
