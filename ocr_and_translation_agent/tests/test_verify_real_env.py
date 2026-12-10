import shutil
import tempfile
import unittest
from pathlib import Path

from scripts import verify_real_env as v
from scripts.verify_real_env import SuiteResult, Step

ROOT = Path(__file__).resolve().parents[1]
CLEAN = SuiteResult(ran=28, passed=28)
LIVE_ONLY = SuiteResult(ran=338, passed=298, skipped=40, skip_reasons={v.LIVE_SKIP_REASON: 40})


def tmp_requirements() -> Path:
    path = Path(tempfile.mkdtemp()) / "requirements.txt"
    shutil.copy(ROOT / "requirements.txt", path)
    return path


class PinRequirementTests(unittest.TestCase):
    def test_pins_the_line_and_replaces_the_stale_note_without_touching_other_lines(self):
        path = tmp_requirements()
        before = path.read_text(encoding="utf-8").splitlines()
        self.assertTrue(v.pin_requirement(path, "langgraph", "9.9.9"))
        after = path.read_text(encoding="utf-8").splitlines()
        self.assertEqual([l for l in after if l.startswith("langgraph")], ["langgraph==9.9.9"])
        text = "\n".join(after)
        self.assertNotIn("Unpinned on purpose", text)
        self.assertNotIn("pip show langgraph", text)
        self.assertIn("Pinned to the version verified by scripts/verify_real_env.py", text)
        keep = lambda lines: [l for l in lines if l and not l.startswith("#") and not l.startswith("langgraph")]
        self.assertEqual(keep(before), keep(after))  # every other requirement is untouched
        self.assertIn("scikit-learn==1.9.1", text)

    def test_idempotent_and_repinnable(self):
        path = tmp_requirements()
        v.pin_requirement(path, "langgraph", "1.2.3")
        self.assertFalse(v.pin_requirement(path, "langgraph", "1.2.3"))
        self.assertTrue(v.pin_requirement(path, "langgraph", "1.2.4"))
        self.assertEqual([l for l in path.read_text(encoding="utf-8").splitlines() if l.startswith("langgraph")],
                         ["langgraph==1.2.4"])

    def test_missing_package_changes_nothing(self):
        path = tmp_requirements()
        original = path.read_text(encoding="utf-8")
        self.assertFalse(v.pin_requirement(path, "no-such-package", "1.0"))
        self.assertEqual(path.read_text(encoding="utf-8"), original)


class JudgementTests(unittest.TestCase):
    def test_skipped_tests_are_never_a_pass(self):
        step = v.judge_real_suite("x", SuiteResult(ran=28, passed=0, skipped=28, skip_reasons={"langgraph is not installed": 28}))
        self.assertEqual(step.status, "FAIL")
        self.assertIn("SKIPPED", step.detail)

    def test_failures_errors_and_empty_suites_fail(self):
        self.assertEqual(v.judge_real_suite("x", SuiteResult(ran=5, passed=4, failed=1, problems=["a: boom"])).status, "FAIL")
        self.assertEqual(v.judge_real_suite("x", SuiteResult(ran=5, passed=4, errors=1)).status, "FAIL")
        self.assertEqual(v.judge_real_suite("x", SuiteResult()).status, "FAIL")

    def test_clean_run_passes(self):
        self.assertEqual(v.judge_real_suite("x", CLEAN).status, "PASS")


class RunChecksTests(unittest.TestCase):
    ALL = {"langgraph": "9.9.9", "fastapi": "0.1", "httpx": "0.1", "python-multipart": "0.1", "pydantic": "2.0"}

    def run_checks(self, versions, suite=None, discover=None):
        calls = []

        def suite_runner(names):
            calls.append(list(names))
            return (suite or CLEAN)

        steps = v.run_checks(versions=versions, suite_runner=suite_runner, discover_runner=lambda: discover or LIVE_ONLY)
        return {s.name.split(" (")[0].split(" on ")[0]: s for s in steps}, calls

    def test_missing_packages_are_blocked_not_passed_and_their_suites_are_not_run(self):
        steps, calls = self.run_checks({"langgraph": None, "fastapi": None})
        self.assertEqual(calls, [])
        self.assertEqual(steps["graph_smoke"].status, "BLOCKED")
        self.assertEqual(steps["Real LangGraph workflow + audio suites"].status, "BLOCKED")
        self.assertEqual(steps["real FastAPI / OpenAPI / Pydantic suites"].status, "BLOCKED")
        self.assertEqual(v.exit_code(list(steps.values())) in (1, 2), True)  # never 0

    def test_real_suites_run_the_expected_classes_when_packages_exist(self):
        _, calls = self.run_checks(self.ALL)
        self.assertEqual(calls[0], v.REAL_LANGGRAPH_SUITE)
        self.assertEqual(calls[1], v.REAL_FASTAPI_SUITE)

    def test_skipped_real_suites_fail_even_if_packages_exist(self):
        skipped = SuiteResult(ran=28, skipped=28, skip_reasons={"x": 28})
        steps, _ = self.run_checks(self.ALL, suite=skipped)
        self.assertEqual(steps["Real LangGraph workflow + audio suites"].status, "FAIL")

    def test_full_suite_judgement(self):
        steps, _ = self.run_checks(self.ALL, discover=LIVE_ONLY)
        self.assertEqual(steps["full test suite"].status, "PASS")
        unexpected = SuiteResult(ran=338, passed=300, skipped=38, skip_reasons={"langgraph is not installed": 38})
        steps, _ = self.run_checks(self.ALL, discover=unexpected)
        self.assertEqual(steps["full test suite"].status, "FAIL")
        broken = SuiteResult(ran=338, passed=337, failed=1, problems=["t: boom"])
        steps, _ = self.run_checks(self.ALL, discover=broken)
        self.assertEqual(steps["full test suite"].status, "FAIL")


class ExitCodeAndPinDecisionTests(unittest.TestCase):
    def test_exit_codes(self):
        ok, bad, blocked = Step("a", "PASS"), Step("b", "FAIL"), Step("c", "BLOCKED")
        self.assertEqual((v.exit_code([ok]), v.exit_code([ok, blocked]), v.exit_code([ok, blocked, bad])), (0, 2, 1))

    def test_pins_only_after_real_langgraph_checks_pass(self):
        versions = {"langgraph": "9.9.9"}
        good = [Step("graph_smoke on REAL LangGraph", "PASS"), Step("Real LangGraph workflow + audio suites", "PASS")]
        path = tmp_requirements()
        self.assertIn("pinned", v.maybe_pin(good, versions, path))
        self.assertIn("langgraph==9.9.9", path.read_text(encoding="utf-8"))
        for steps in ([Step("graph_smoke on REAL LangGraph", "PASS"), Step("Real LangGraph workflow + audio suites", "FAIL")],
                      [Step("graph_smoke on REAL LangGraph", "BLOCKED"), Step("Real LangGraph workflow + audio suites", "BLOCKED")],
                      [Step("graph_smoke on REAL LangGraph", "PASS")]):
            path = tmp_requirements()
            before = path.read_text(encoding="utf-8")
            self.assertIn("NOT changed", v.maybe_pin(steps, versions, path))
            self.assertEqual(path.read_text(encoding="utf-8"), before)
        path = tmp_requirements()
        self.assertIn("NOT changed", v.maybe_pin(good, {"langgraph": None}, path))


class HelpersTests(unittest.TestCase):
    def test_package_version_of_a_missing_package_is_none(self):
        self.assertIsNone(v.package_version("definitely-not-an-installed-package-xyz"))

    def test_run_suite_counts_real_results(self):
        result = v.run_suite(["tests.test_fake_langgraph"])
        self.assertGreater(result.ran, 0)
        self.assertEqual((result.failed, result.errors, result.skipped), (0, 0, 0))
        self.assertEqual(result.passed, result.ran)

    def test_run_suite_reports_skips_with_reasons(self):
        result = v.run_suite(["tests.test_graph_workflows.RealLangGraphWorkflowTests"])
        self.assertEqual(result.ran, result.skipped + result.passed + result.failed + result.errors)
        if v.package_version("langgraph") is None:
            self.assertEqual(result.skipped, result.ran)
            self.assertEqual(list(result.skip_reasons), ["langgraph is not installed: real-LangGraph run of this suite skipped"])

    def test_check_graph_smoke_is_blocked_without_langgraph(self):
        self.assertEqual(v.check_graph_smoke(None).status, "BLOCKED")

    def test_classifier_check_reports_the_artifact_facts(self):
        step = v.check_classifier()
        self.assertIn("trained=", step.detail)
        self.assertIn("sha256_matches_recorded=", step.detail)


if __name__ == "__main__":
    unittest.main()
