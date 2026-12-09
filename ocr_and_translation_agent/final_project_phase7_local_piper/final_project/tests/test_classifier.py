import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

from app.core.config import Settings
from app.core.errors import ClassifierIncompatibleError, ClassifierMissingError
from app.services.ocr import classifier as clf_mod
from app.services.ocr.classifier import HogScriptClassifier, inspect_classifier, load_classifier
from app.services.ocr.paddle_adapters import build_default_pipeline
from tests.helpers import make_settings

REAL = Settings().classifier_path


import contextlib


def different_runtime(*avoid: str) -> str:
    """A scikit-learn version string that differs from the REAL installed one and from everything in `avoid`.
    Tests that simulate a 'wrong runtime' must not use a fixed literal: on a machine whose real runtime equals that
    literal the simulation would be a no-op and the test would fail for the wrong reason."""
    import sklearn
    for candidate in ("1.8.0", "1.7.2", "1.6.1", "0.24.2"):
        if candidate != sklearn.__version__ and candidate not in avoid:
            return candidate
    raise AssertionError("no candidate version available")


@contextlib.contextmanager
def simulated_runtime(version: str):
    """Pretend a different scikit-learn is installed. sklearn then reports the artifact's REAL saved version via
    InconsistentVersionWarning while unpickling -- exactly what happens on a machine with the wrong version."""
    import sklearn
    import sklearn.base
    with mock.patch.object(sklearn, "__version__", version), mock.patch.object(sklearn.base, "__version__", version):
        yield


def sample_crop(dir_: Path) -> Path:
    img = np.full((40, 200), 255, np.uint8)
    cv2.putText(img, "Hello 123", (5, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 0, 2)
    path = dir_ / "crop.png"
    cv2.imwrite(str(path), img)
    return path


def fixture_model(path: Path, n_features=3780, classes=("arabic", "latin", "numeric")) -> None:
    """TEST-ONLY tiny model used to exercise failure paths; never used by the application."""
    import joblib
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    import warnings

    rng = np.random.default_rng(0)
    X = rng.normal(size=(3 * len(classes), n_features))
    y = [c for c in classes for _ in range(3)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # SVC(probability=True) is deprecated in sklearn 1.9 (test fixture only)
        joblib.dump(Pipeline([("scaler", StandardScaler()), ("classifier", SVC(probability=True))]).fit(X, y), path)


class MissingClassifierTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.settings = replace(make_settings(), classifier_path=self.tmp / "models" / "script_classifier.joblib")

    def test_missing_file_gives_clear_error_and_creates_nothing(self):
        with self.assertRaises(ClassifierMissingError) as cm:
            load_classifier(self.settings)
        self.assertIn("script_classifier.joblib", cm.exception.detail)
        self.assertEqual(cm.exception.public()["code"], "classifier_missing")
        self.assertNotIn(str(self.tmp), str(cm.exception.public()))
        self.assertFalse(self.settings.classifier_path.exists())  # no fake classifier generated

    def test_pipeline_build_fails_fast_when_missing(self):
        with self.assertRaises(ClassifierMissingError):
            build_default_pipeline(self.settings)

    def test_inspect_reports_instead_of_raising(self):
        _, status = inspect_classifier(self.settings)
        self.assertFalse(status.ok)
        self.assertFalse(status.exists)


class StructureAndVersionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.path = self.tmp / "m.joblib"
        self.settings = replace(make_settings(), classifier_path=self.path)

    def test_corrupt_file_is_rejected(self):
        self.path.write_bytes(b"not a joblib file")
        with self.assertRaises(ClassifierIncompatibleError):
            load_classifier(self.settings)

    def test_wrong_feature_count_rejected(self):
        fixture_model(self.path, n_features=10)
        _, status = inspect_classifier(self.settings)
        self.assertFalse(status.ok)
        self.assertTrue(any("features" in e for e in status.errors))

    def test_unexpected_classes_rejected(self):
        fixture_model(self.path, classes=("arabic", "latin", "numeric", "mixed"))
        _, status = inspect_classifier(self.settings)
        self.assertTrue(any("unexpected classes" in e for e in status.errors))

    def test_version_mismatch_is_error_unless_allowed(self):
        fixture_model(self.path)
        with simulated_runtime(different_runtime()):
            _, status = inspect_classifier(self.settings)
            self.assertEqual(status.version_relation, "mismatch")
            self.assertTrue(any("scikit-learn version mismatch" in e for e in status.errors))
            allowed = replace(self.settings, allow_sklearn_mismatch=True)
            _, status2 = inspect_classifier(allowed)
            self.assertFalse(any("version mismatch" in e for e in status2.errors))
            self.assertTrue(any("version mismatch" in w for w in status2.warnings))

    def test_patch_difference_only_warns(self):
        fixture_model(self.path)
        import sklearn
        major, minor = sklearn.__version__.split(".")[:2]
        with simulated_runtime(f"{major}.{minor}.99"):
            model, status = inspect_classifier(self.settings)
            self.assertEqual(status.version_relation, "patch")
            self.assertTrue(status.warnings)

    def test_valid_fixture_loads(self):
        fixture_model(self.path)
        _, status = inspect_classifier(self.settings)
        self.assertTrue(status.ok, status.errors)


LENIENT = replace(Settings(), allow_sklearn_mismatch=True)  # artifact-fact tests must not depend on the runtime


@unittest.skipUnless(REAL.exists(), f"original classifier not present at {REAL}; restore it to run these tests")
class RealClassifierTests(unittest.TestCase):
    """Run against the ORIGINAL classifier file (never modified)."""

    def test_artifact_facts_and_trustworthy_metadata(self):
        import json
        _, status = inspect_classifier(LENIENT)
        self.assertTrue(status.loadable and status.smoke_prediction_ok, status.errors)
        self.assertEqual(sorted(status.classes), ["arabic", "latin", "numeric"])
        self.assertNotIn("mixed", status.classes)
        self.assertEqual(status.n_features, 3780)
        self.assertIs(status.matches_recorded_sha256, True)  # SHA-256 verification preserved
        recorded = json.loads(Path(REAL).with_suffix(".meta.json").read_text(encoding="utf-8"))["sklearn_version"]
        self.assertEqual(status.recorded_sklearn, recorded)
        self.assertEqual(status.trained_sklearn, recorded)  # artifact-derived == recorded, whatever is installed
        self.assertTrue(status.metadata_consistent)

    def test_installed_scikit_learn_matches_the_trained_version(self):
        """The ONLY environment gate: fails (with the fix) when the installed scikit-learn is not the trained one."""
        _, status = inspect_classifier(Settings())
        self.assertEqual(
            status.version_relation, "exact",
            f"installed scikit-learn {status.installed_sklearn} != trained {status.trained_sklearn}: "
            f"run  pip install scikit-learn=={status.trained_sklearn}")

    @staticmethod
    def recorded_version() -> str:
        import json
        return json.loads(Path(REAL).with_suffix(".meta.json").read_text(encoding="utf-8"))["sklearn_version"]

    def test_prediction_contract(self):
        s = make_settings()
        label, conf = HogScriptClassifier(LENIENT).classify(sample_crop(s.storage_dir))
        self.assertIn(label, {"arabic", "latin", "numeric"})
        self.assertTrue(0.0 <= conf <= 1.0)

    def test_pipeline_initializes_with_restored_classifier(self):
        pipeline = build_default_pipeline(LENIENT)  # PaddleOCR is NOT imported here (lazy)
        self.assertIsNotNone(pipeline.classifier.status)
        self.assertTrue(pipeline.classifier.status.ok)

    def test_original_artifact_under_a_wrong_runtime_reports_the_artifact_version(self):
        """Regression for the 1.8.0-vs-1.9.1 report: the saved version must not be replaced by the runtime's."""
        wrong = different_runtime(self.recorded_version())
        with simulated_runtime(wrong):
            _, status = inspect_classifier(Settings())
            _, lenient = inspect_classifier(LENIENT)
        self.assertEqual((status.installed_sklearn, status.trained_sklearn, status.trained_source),
                         (wrong, status.recorded_sklearn, "load_warning"))
        self.assertNotEqual(status.trained_sklearn, status.installed_sklearn)
        self.assertEqual((status.version_relation, status.ok), ("mismatch", False))
        self.assertTrue(any("scikit-learn version mismatch" in e for e in status.errors))
        self.assertTrue(any("from version" in w for w in status.warnings))  # per-estimator warnings agree
        self.assertIs(status.matches_recorded_sha256, True)
        self.assertTrue(lenient.ok and lenient.version_relation == "mismatch")  # explicit opt-in only


class VersionProvenanceTests(unittest.TestCase):
    """Saved-artifact version vs installed runtime vs recorded metadata (uses tiny TEST-ONLY fixture models)."""

    def setUp(self):
        import sklearn
        self.real_runtime = sklearn.__version__
        self.wrong = different_runtime()  # never equal to the real runtime, whatever machine this runs on
        self.tmp = Path(tempfile.mkdtemp())
        self.path = self.tmp / "m.joblib"
        self.settings = replace(make_settings(), classifier_path=self.path)
        fixture_model(self.path)  # saved under the REAL runtime

    def test_getstate_reports_the_runtime_so_it_cannot_be_the_source_of_the_training_version(self):
        import joblib
        import warnings
        with simulated_runtime(self.wrong):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = joblib.load(self.path)
            self.assertEqual(model.__getstate__()["_sklearn_version"], self.wrong)  # sklearn stamps the runtime
            self.assertNotIn("_sklearn_version", model.__dict__)                # and drops the saved stamp on load
            _, status = inspect_classifier(self.settings)
        self.assertEqual((status.installed_sklearn, status.trained_sklearn, status.trained_source),
                         (self.wrong, self.real_runtime, "load_warning"))

    def test_matching_runtime_is_reported_as_confirmed_equal(self):
        _, status = inspect_classifier(self.settings)
        self.assertEqual((status.trained_sklearn, status.installed_sklearn, status.trained_source),
                         (self.real_runtime, self.real_runtime, "equals_runtime"))
        self.assertTrue(status.ok, status.errors)

    def test_wrong_runtime_blocks_loading_with_an_actionable_message(self):
        with simulated_runtime(self.wrong):
            with self.assertRaises(ClassifierIncompatibleError) as cm:
                load_classifier(self.settings)
        self.assertIn(f"scikit-learn=={self.real_runtime}", cm.exception.detail)
        self.assertEqual(cm.exception.public()["code"], "classifier_incompatible")

    def test_saved_versions_helper_reads_attribute_then_message_and_ignores_unrelated_warnings(self):
        import types
        from app.services.ocr.classifier import saved_versions_from_warnings

        def item(message):
            return types.SimpleNamespace(message=message)

        attr = types.SimpleNamespace(original_sklearn_version="1.9.1")
        text_only = UserWarning("Trying to unpickle estimator SVC from version 1.7.2 when using version 1.9.1. x")
        unrelated = UserWarning("something else entirely")
        self.assertEqual(saved_versions_from_warnings([item(attr), item(text_only), item(unrelated)]), ["1.9.1", "1.7.2"])

    def test_estimators_saved_with_different_versions_is_an_error(self):
        with mock.patch.object(clf_mod, "saved_versions_from_warnings", return_value=["1.9.1", "1.8.0"]):
            _, status = inspect_classifier(self.settings)
        self.assertIsNone(status.trained_sklearn)
        self.assertEqual(status.trained_source, "inconsistent")
        self.assertFalse(status.ok)
        self.assertTrue(any("different scikit-learn versions" in e for e in status.errors))

    def test_metadata_disagreement_warns_and_the_artifact_wins(self):
        import json
        from app.services.ocr.classifier import meta_path, sha256_file
        meta = meta_path(self.settings)
        meta.write_text(json.dumps({"sha256": sha256_file(self.path), "sklearn_version": "1.0.0"}), encoding="utf-8")
        _, status = inspect_classifier(self.settings)
        self.assertEqual((status.trained_sklearn, status.recorded_sklearn, status.metadata_consistent),
                         (self.real_runtime, "1.0.0", False))
        self.assertTrue(any("authoritative" in w for w in status.warnings))
        self.assertTrue(status.ok)  # a wrong note never overrides what the artifact itself proves
        meta.write_text(json.dumps({"sha256": "0" * 64, "sklearn_version": "1.0.0"}), encoding="utf-8")
        _, other = inspect_classifier(self.settings)
        self.assertTrue(any("different file" in w for w in other.warnings))
        self.assertIs(other.matches_recorded_sha256, False)

    def test_write_meta_records_the_artifact_version_not_the_runtime(self):
        import json
        import os
        from scripts import classifier_info
        env = {"CLASSIFIER_PATH": str(self.path), "ALLOW_SKLEARN_MISMATCH": "1"}
        with mock.patch.dict(os.environ, env), simulated_runtime(self.wrong), contextlib.redirect_stdout(io_stringio()):
            code = classifier_info.main(["--write-meta"])
        recorded = json.loads(self.path.with_suffix(".meta.json").read_text(encoding="utf-8"))
        self.assertEqual(code, 0)
        self.assertEqual(recorded["sklearn_version"], self.real_runtime)  # the artifact's version, not self.wrong


def io_stringio():
    import io
    return io.StringIO()


class RequirementsConsistencyTests(unittest.TestCase):
    """Guards against drift between requirements.txt, the recorded classifier metadata and stale comments."""

    def setUp(self):
        import re
        root = Path(__file__).resolve().parents[1]
        self.text = (root / "requirements.txt").read_text(encoding="utf-8")
        match = re.search(r"^scikit-learn==([\d.]+)", self.text, re.M)
        self.assertIsNotNone(match, "scikit-learn must be pinned with == in requirements.txt")
        self.pin = match.group(1)
        self.meta = root / "models" / "script_classifier.meta.json"

    def test_pin_matches_the_version_recorded_for_the_classifier(self):
        import json
        if not self.meta.exists():
            self.skipTest("classifier metadata not present")
        self.assertEqual(self.pin, json.loads(self.meta.read_text(encoding="utf-8"))["sklearn_version"])

    @unittest.skipUnless(REAL.exists(), "original classifier not present")
    def test_pin_matches_the_version_the_real_file_was_trained_with(self):
        _, status = inspect_classifier(Settings())
        self.assertEqual(self.pin, status.trained_sklearn)

    def test_no_stale_phase_comments_and_required_packages_present(self):
        self.assertNotIn("not used yet", self.text)
        self.assertNotIn("from Phase", self.text)
        for package in ("langgraph", "fastapi", "python-multipart", "pydantic", "uvicorn", "groq", "piper-tts", "faster-whisper"):
            self.assertRegex(self.text, rf"(?m)^{package}\b", package)
