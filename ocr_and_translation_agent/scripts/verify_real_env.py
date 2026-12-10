"""One-command verification on a machine that has the REAL dependencies installed.

    python -m scripts.verify_real_env                 # run every check, print a PASS / FAIL / BLOCKED table
    python -m scripts.verify_real_env --pin-langgraph # ...and pin langgraph==<installed> in requirements.txt,
                                                      #    but ONLY if the real-LangGraph checks passed

Statuses
  PASS     the check ran against the real package/artifact and succeeded
  FAIL     it ran and failed
  BLOCKED  it could not run (package not installed) -- this is NEVER reported as success
Exit code: 0 = everything PASS, 1 = at least one FAIL, 2 = nothing failed but something is BLOCKED.

Nothing here talks to Groq, local Piper TTS, Whisper models or PaddleOCR: those need RUN_LIVE_TESTS=1 (tests/live) and are reported as NOT TESTED.
"""
from __future__ import annotations

import compileall
import contextlib
import importlib.metadata as metadata
import io
import os
import re
import sys
import unittest
from collections import Counter
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]
REAL_LANGGRAPH_SUITE = ["tests.test_graph_workflows.RealLangGraphWorkflowTests",
                        "tests.test_graph_audio.RealLangGraphAudioTests"]  # image/text/sign + audio workflows
REAL_FASTAPI_SUITE = ["tests.test_api_wiring.RealFastApiTests", "tests.test_api_wiring.SchemaTests",
                      "tests.test_legacy_compat.LegacyRealFastApiTests"]
LIVE_SKIP_REASON = "set RUN_LIVE_TESTS=1 to run live tests"
PACKAGES = ["langgraph", "fastapi", "starlette", "pydantic", "httpx", "python-multipart", "scikit-learn",
            "groq", "piper-tts", "faster-whisper", "av", "ctranslate2", "paddleocr", "uvicorn"]


@dataclass
class SuiteResult:
    ran: int = 0
    passed: int = 0
    failed: int = 0
    errors: int = 0
    skipped: int = 0
    skip_reasons: Dict[str, int] = field(default_factory=dict)
    problems: List[str] = field(default_factory=list)


@dataclass
class Step:
    name: str
    status: str  # PASS | FAIL | BLOCKED
    detail: str = ""


def package_version(name: str) -> Optional[str]:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def run_suite(names: Sequence[str]) -> SuiteResult:
    suite = unittest.defaultTestLoader.loadTestsFromNames(list(names))
    result = unittest.TextTestRunner(stream=io.StringIO(), verbosity=0).run(suite)
    out = SuiteResult(ran=result.testsRun, failed=len(result.failures), errors=len(result.errors),
                      skipped=len(result.skipped), skip_reasons=dict(Counter(r for _, r in result.skipped)))
    out.passed = out.ran - out.failed - out.errors - out.skipped
    out.problems = [f"{t.id()}: {[l for l in tb.strip().splitlines() if l.strip()][-1][:160]}"
                    for t, tb in result.failures + result.errors]
    return out


def run_discover() -> SuiteResult:
    suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"), top_level_dir=str(ROOT))
    result = unittest.TextTestRunner(stream=io.StringIO(), verbosity=0).run(suite)
    out = SuiteResult(ran=result.testsRun, failed=len(result.failures), errors=len(result.errors),
                      skipped=len(result.skipped), skip_reasons=dict(Counter(r for _, r in result.skipped)))
    out.passed = out.ran - out.failed - out.errors - out.skipped
    out.problems = [f"{t.id()}: {[l for l in tb.strip().splitlines() if l.strip()][-1][:160]}"
                    for t, tb in result.failures + result.errors]
    return out


def judge_real_suite(name: str, result: SuiteResult) -> Step:
    """A real-package suite only counts as PASS if it actually ran: skipped tests are NOT success."""
    if result.ran == 0:
        return Step(name, "FAIL", "no tests were collected")
    if result.failed or result.errors:
        return Step(name, "FAIL", f"{result.failed} failed, {result.errors} errors: " + " | ".join(result.problems[:3]))
    if result.skipped:
        return Step(name, "FAIL", f"{result.skipped} of {result.ran} tests were SKIPPED {result.skip_reasons}; "
                                  "skipped is not verified")
    return Step(name, "PASS", f"{result.passed} passed, 0 skipped")


def check_classifier(settings=None) -> Step:
    from app.core.config import Settings
    from app.services.ocr.classifier import inspect_classifier
    _, st = inspect_classifier(settings or Settings())
    facts = (f"installed={st.installed_sklearn} trained={st.trained_sklearn}[{st.trained_source}] "
             f"recorded={st.recorded_sklearn} relation={st.version_relation} smoke_ok={st.smoke_prediction_ok} "
             f"sha256_matches_recorded={st.matches_recorded_sha256}")
    good = (st.ok and st.version_relation == "exact" and st.smoke_prediction_ok
            and st.matches_recorded_sha256 is True)
    if good:
        return Step("classifier (scikit-learn exact, smoke prediction, SHA-256)", "PASS", facts)
    return Step("classifier (scikit-learn exact, smoke prediction, SHA-256)", "FAIL",
                facts + (" | " + "; ".join(st.errors) if st.errors else ""))


def check_graph_smoke(version: Optional[str]) -> Step:
    name = "graph_smoke on REAL LangGraph"
    if version is None:
        return Step(name, "BLOCKED", "langgraph is not installed (pip install -r requirements.txt)")
    from scripts import graph_smoke
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        code = graph_smoke.main([])
    tail = " / ".join(l for l in buffer.getvalue().splitlines() if l.strip())[-220:]
    return Step(name, "PASS" if code == 0 else "FAIL", f"langgraph {version}; exit={code}; {tail}")


def pin_requirement(path: Path, package: str, version: str) -> bool:
    """Rewrite the `package` line to `package==version` and replace its stale 'unpinned' note. Returns True if changed."""
    lines = path.read_text(encoding="utf-8").splitlines()
    pattern = re.compile(rf"^{re.escape(package)}(?:\s*[<>=!~]=?\s*[\w.]+)?(\s+#.*)?\s*$", re.I)
    if not any(pattern.match(line) for line in lines):
        return False  # package not listed: leave the file (including its notes) exactly as it is
    out: List[str] = []
    skipping_note = False
    for line in lines:
        if line.startswith("# Unpinned on purpose"):
            skipping_note = True
        if skipping_note:
            if "pip show" in line:
                skipping_note = False
                out.append(f"# Pinned to the version verified by scripts/verify_real_env.py on {date.today().isoformat()}.")
            continue
        match = pattern.match(line)
        if match:
            out.append(f"{package}=={version}" + (match.group(1) or ""))
        else:
            out.append(line)
    new_text = "\n".join(out) + "\n"
    if new_text == path.read_text(encoding="utf-8"):
        return False
    path.write_text(new_text, encoding="utf-8")
    return True


def run_checks(*, versions: Optional[Dict[str, Optional[str]]] = None,
               suite_runner: Callable[[Sequence[str]], SuiteResult] = run_suite,
               discover_runner: Callable[[], SuiteResult] = run_discover) -> List[Step]:
    versions = versions or {p: package_version(p) for p in PACKAGES}
    steps: List[Step] = [check_classifier(), check_graph_smoke(versions.get("langgraph"))]

    if versions.get("langgraph") is None:
        steps.append(Step("Real LangGraph workflow + audio suites", "BLOCKED", "langgraph is not installed"))
    else:
        steps.append(judge_real_suite("Real LangGraph workflow + audio suites", suite_runner(REAL_LANGGRAPH_SUITE)))

    missing = [p for p in ("fastapi", "httpx", "python-multipart", "pydantic") if versions.get(p) is None]
    if missing:
        steps.append(Step("real FastAPI / OpenAPI / Pydantic suites", "BLOCKED", "not installed: " + ", ".join(missing)))
    else:
        steps.append(judge_real_suite("real FastAPI / OpenAPI / Pydantic suites", suite_runner(REAL_FASTAPI_SUITE)))

    full = discover_runner()
    unexpected = {r: n for r, n in full.skip_reasons.items() if r != LIVE_SKIP_REASON}
    if full.failed or full.errors:
        steps.append(Step("full test suite", "FAIL", f"{full.failed} failed, {full.errors} errors: "
                                                     + " | ".join(full.problems[:3])))
    elif unexpected:
        steps.append(Step("full test suite", "FAIL", f"unexpected skips (not just live tests): {unexpected}"))
    else:
        steps.append(Step("full test suite", "PASS",
                          f"{full.ran} run, {full.passed} passed, 0 failed, {full.skipped} skipped (live tests only)"))
    return steps


def compile_all() -> Step:
    skip = re.compile(r"[\\/](\.venv|venv|storage|__pycache__)([\\/]|$)")
    ok = compileall.compile_dir(str(ROOT), quiet=1, rx=skip)
    return Step("compileall", "PASS" if ok else "FAIL", "all Python files compile" if ok else "syntax errors found")


def exit_code(steps: Sequence[Step]) -> int:
    if any(s.status == "FAIL" for s in steps):
        return 1
    return 2 if any(s.status == "BLOCKED" for s in steps) else 0


def maybe_pin(steps: Sequence[Step], versions: Dict[str, Optional[str]], requirements: Path) -> str:
    """Pin langgraph ONLY when the real-LangGraph smoke test and workflow suite both PASSED."""
    real = [s for s in steps if s.name.startswith(("graph_smoke", "Real LangGraph"))]
    version = versions.get("langgraph")
    if not (version and len(real) == 2 and all(s.status == "PASS" for s in real)):
        return "requirements.txt NOT changed: the real-LangGraph checks did not pass"
    changed = pin_requirement(requirements, "langgraph", version)
    return f"requirements.txt: langgraph=={version} " + ("pinned" if changed else "(already pinned)")


def main(argv: Optional[Sequence[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    versions = {p: package_version(p) for p in PACKAGES}
    print(f"python {sys.version.split()[0]}")
    for package, version in versions.items():
        print(f"  {package:<18} {version or 'NOT INSTALLED'}")
    steps = [compile_all()] + run_checks(versions=versions)
    print()
    for step in steps:
        print(f"[{step.status:<7}] {step.name}\n           {step.detail}")
    live = os.environ.get("RUN_LIVE_TESTS") == "1"
    print("\nReal OCR (PaddleOCR) / Groq / local Piper TTS / Whisper: "
          + ("run only through tests/live (RUN_LIVE_TESTS=1) -- see that test output" if live
             else "NOT TESTED (set RUN_LIVE_TESTS=1 and run tests.live.test_live_services)"))
    if "--pin-langgraph" in argv:
        print(maybe_pin(steps, versions, ROOT / "requirements.txt"))
    return exit_code(steps)


if __name__ == "__main__":
    raise SystemExit(main())
