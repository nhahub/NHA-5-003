"""Smoke test of the Master Orchestrator on the REAL LangGraph package, with fake external services
(no network, no API keys, no OCR models needed):

    python -m scripts.graph_smoke              # real langgraph (what you want to verify)
    python -m scripts.graph_smoke --backend fake   # development test double (no langgraph needed)

Exit code 0 = the graph compiled and the text workflow completed.
"""
from __future__ import annotations

import sys
import tempfile
from dataclasses import replace
from pathlib import Path

from app.core.config import Settings
from app.graph.deps import OrchestratorDeps
from app.graph.orchestrator import MasterOrchestrator
from app.graph.state import ProcessRequest
from app.services.llm import LLMResponse

_MP3_FRAME = bytes([0xFF, 0xF3, 0x44, 0xC0]) + b"\x00" * 92  # structurally valid MPEG-2 Layer III frame


class _FakeLLM:
    def complete(self, **kwargs):
        return LLMResponse("مرحبا، كيف حالك؟", "stop")


class _FakeSpeech:
    name = "fake"

    def synthesize(self, text, language):
        return _MP3_FRAME * 4


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    backend = None
    if "--backend" in argv and argv[argv.index("--backend") + 1] == "fake":
        from tests.fake_langgraph import BACKEND as backend  # development double only
    else:
        try:
            import langgraph
            print("langgraph", getattr(langgraph, "__version__", "(version attribute not available)"))
        except ImportError:
            print("langgraph is not installed: pip install langgraph")
            return 2
    settings = replace(Settings(), storage_dir=Path(tempfile.mkdtemp()), retry_backoff_s=0.0)
    deps = OrchestratorDeps(settings, pipeline_factory=lambda: (_ for _ in ()).throw(RuntimeError("no OCR")),
                            llm_factory=lambda: _FakeLLM(), speech_provider=_FakeSpeech(), sleep=lambda _: None)
    orchestrator = MasterOrchestrator(deps, backend=backend)
    result = orchestrator.run(ProcessRequest(input_type="text", text="Hello, how are you?"))
    steps = [s["name"] for s in result["metadata"]["processing_steps"]]
    print("status:", result["status"], "| language:", result["language"]["code"])
    print("steps:", " -> ".join(steps))
    ok = (result["status"] == "completed" and "run_ocr" not in steps
          and result["results"]["translated_text"] == "مرحبا، كيف حالك؟")
    print("SMOKE TEST", "PASSED" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
