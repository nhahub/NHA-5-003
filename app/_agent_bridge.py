"""
Bridge between SignBridge (`d:\new agent`) and the Phase 7 OCR/Translation/Speech/STT
agent package at `ocr_and_translation_agent/final_project_phase7_local_piper/final_project`.

Why this exists
---------------
Both SignBridge (`d:\new agent\app`) and the Phase 7 agent (`.../final_project/app`)
use `app` as their top-level package name, with zero overlapping submodule names:
  - SignBridge `app/`  : `ocr_utils.py`, `translation_utils.py`, `_agent_bridge.py`
  - Phase 7 `app/`     : `adapters/`, `api/`, `core/`, `graph/`, `services/`

Appending the Phase 7 `app/` directory to `app.__path__` lets Python resolve every
`app.core.*`, `app.graph.*`, `app.services.*`, and `app.api.*` import directly from
the Phase 7 package without editing any internal imports inside that folder.
"""

from __future__ import annotations

import shutil
import sys
import threading
from dataclasses import replace
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
AGENT_ROOT = (
    WORKSPACE_ROOT
    / "ocr_and_translation_agent"
    / "final_project_phase7_local_piper"
    / "final_project"
)

load_dotenv(dotenv_path=WORKSPACE_ROOT / ".env")


def _mount_phase7_package() -> None:
    """Expose Phase 7 `app/*` subpackages and `AGENT_ROOT` on `app.__path__` once."""
    if not AGENT_ROOT.is_dir():
        raise FileNotFoundError(f"Phase 7 agent directory not found: {AGENT_ROOT}")

    agent_app_dir = str(AGENT_ROOT / "app")
    import app as _root_app_pkg  # noqa: PLC0415

    if agent_app_dir not in _root_app_pkg.__path__:
        _root_app_pkg.__path__.append(agent_app_dir)

    agent_root_str = str(AGENT_ROOT)
    if agent_root_str not in sys.path:
        sys.path.append(agent_root_str)


_mount_phase7_package()

from app.core.config import Settings, load_settings  # noqa: E402
from app.graph.orchestrator import MasterOrchestrator  # noqa: E402

_lock = threading.RLock()
_settings: Optional[Settings] = None
_orchestrator: Optional[MasterOrchestrator] = None


def _resolve_ffmpeg(configured: Optional[str]) -> Optional[str]:
    if configured and configured.strip().lower() in ("off", "none", "disabled"):
        return configured
    if configured:
        return configured
    on_path = shutil.which("ffmpeg")
    if on_path:
        return on_path
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def _abs_agent_asset(raw: str) -> str:
    p = Path(raw)
    if p.is_absolute():
        return str(p)
    return str((AGENT_ROOT / p).resolve())


def get_agent_settings() -> Settings:
    """Return cached Phase 7 Settings wired to SignBridge `.env` keys and local assets."""
    global _settings
    with _lock:
        if _settings is None:
            load_dotenv(dotenv_path=WORKSPACE_ROOT / ".env")
            base = load_settings()
            _settings = replace(
                base,
                ffmpeg_path=_resolve_ffmpeg(base.ffmpeg_path),
                storage_dir=WORKSPACE_ROOT / "scratch" / "agent_storage",
                classifier_path=AGENT_ROOT / "models" / "script_classifier.joblib",
                piper_model_ar=_abs_agent_asset(base.piper_model_ar),
                piper_model_en=_abs_agent_asset(base.piper_model_en),
            )
        return _settings


def get_orchestrator() -> MasterOrchestrator:
    """Return lazy singleton Phase 7 `MasterOrchestrator`."""
    global _orchestrator
    settings = get_agent_settings()
    with _lock:
        if _orchestrator is None:
            _orchestrator = MasterOrchestrator.from_settings(settings)
        return _orchestrator
