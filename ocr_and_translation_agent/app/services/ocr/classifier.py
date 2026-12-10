"""Script-classifier loading and compatibility checks.

The classifier (models/script_classifier.joblib) is an EXISTING trained artifact:
we never retrain it, replace it, or fabricate a stand-in. If it is missing or
incompatible, we raise a clear, specific error.

Saved-model facts (verified from the original file): sklearn Pipeline(StandardScaler, SVC with
probability=True), classes arabic/latin/numeric (NO mixed class), 3780 HOG features (64x128 input),
trained with scikit-learn 1.9.1. See docs/CLASSIFIER.md.

Where the "trained with" version comes from (and where it does NOT):
  * NOT from the loaded object: BaseEstimator.__setstate__ pops the saved version while unpickling, and
    __getstate__ stamps the CURRENT runtime version, so `model.__getstate__()["_sklearn_version"]` always equals
    the installed version (reading it silently disables any mismatch check).
  * FROM sklearn's own load-time check: for every estimator whose saved version differs from the runtime it emits
    an InconsistentVersionWarning carrying `original_sklearn_version` (the saved stamp). No such warning means sklearn
    compared the saved stamps with the runtime and found them equal.
  * models/script_classifier.meta.json is a cross-check only (recorded from the verified file, tied to its SHA-256).
Three different things are therefore reported separately: `trained_sklearn` (artifact), `recorded_sklearn`
(metadata) and `installed_sklearn` (runtime).

Security note: joblib files are pickles; only load a classifier file you trust.
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

from app.core.config import Settings
from app.core.errors import ClassifierIncompatibleError, ClassifierMissingError

logger = logging.getLogger(__name__)

EXPECTED_CLASSES = ("arabic", "latin", "numeric")
HOG_INPUT_SIZE = (64, 128)  # (width, height) used at training time


def installed_sklearn_version() -> str:
    import sklearn

    return sklearn.__version__


def _parse_version(version: Optional[str]) -> Optional[Tuple[int, int, int]]:
    if not version:
        return None
    parts = []
    for piece in version.split(".")[:3]:
        digits = "".join(ch for ch in piece if ch.isdigit())
        parts.append(int(digits) if digits else 0)
    while len(parts) < 3:
        parts.append(0)
    return tuple(parts)  # type: ignore[return-value]


_ORIGINAL_VERSION = re.compile(r"from version (\S+) when using version")


def saved_versions_from_warnings(caught) -> List[str]:
    """Saved-with versions reported by sklearn's InconsistentVersionWarning (one entry per affected estimator)."""
    versions: List[str] = []
    for item in caught:
        message = item.message
        version = getattr(message, "original_sklearn_version", None)
        if version is None:
            match = _ORIGINAL_VERSION.search(str(message))
            version = match.group(1) if match else None
        if version:
            versions.append(str(version))
    return versions


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def meta_path(settings: Settings) -> Path:
    return Path(settings.classifier_path).with_suffix(".meta.json")


@dataclass
class ClassifierStatus:
    path: str
    exists: bool = False
    loadable: bool = False
    installed_sklearn: Optional[str] = None   # RUNTIME version (what is installed now)
    trained_sklearn: Optional[str] = None     # version the ARTIFACT was saved with (see module docstring)
    trained_source: str = "unknown"           # load_warning | equals_runtime | inconsistent | unknown
    recorded_sklearn: Optional[str] = None    # version recorded in models/script_classifier.meta.json
    metadata_consistent: Optional[bool] = None  # recorded == trained (None when either is unknown)
    version_relation: str = "unknown"  # exact | patch | mismatch | unknown  (trained vs installed)
    classes: List[str] = field(default_factory=list)
    n_features: Optional[int] = None
    sha256: Optional[str] = None
    matches_recorded_sha256: Optional[bool] = None
    smoke_prediction_ok: bool = False
    warnings: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.exists and self.loadable and self.smoke_prediction_ok and not self.errors

    def to_dict(self) -> dict:
        d = asdict(self)
        d["ok"] = self.ok
        return d


def _hog():
    import cv2

    return cv2.HOGDescriptor(HOG_INPUT_SIZE, (16, 16), (8, 8), (8, 8), 9)


def inspect_classifier(settings: Settings, *, load: bool = True):
    """Return (model_or_None, ClassifierStatus). Never raises for expected problems; see `.errors`."""
    path = Path(settings.classifier_path)
    status = ClassifierStatus(path=str(path))
    status.installed_sklearn = installed_sklearn_version()

    if not path.is_file():
        status.errors.append(f"classifier file not found at {path}")
        return None, status
    status.exists = True
    status.sha256 = sha256_file(path)

    recorded = meta_path(settings)
    if recorded.is_file():
        try:
            meta = json.loads(recorded.read_text(encoding="utf-8"))
            status.matches_recorded_sha256 = meta.get("sha256") == status.sha256
            status.recorded_sklearn = meta.get("sklearn_version")
            if status.matches_recorded_sha256 is False:
                status.warnings.append("file differs from the recorded original (sha256 mismatch)")
        except (OSError, ValueError):
            status.warnings.append("classifier metadata file is unreadable")

    if not load:
        return None, status

    import joblib

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            model = joblib.load(path)
        except Exception as exc:  # corrupt file, missing sklearn, pickle protocol, ...
            status.errors.append(f"classifier could not be loaded ({type(exc).__name__})")
            return None, status
    for w in caught:
        if "version" in str(w.message).lower():
            status.warnings.append(f"{w.category.__name__}: {str(w.message)[:160]}")
    status.loadable = True

    _determine_trained_version(status, caught)
    _compare_versions(status, settings)

    try:
        step = model.named_steps["classifier"]
        status.classes = [str(c) for c in step.classes_]
        status.n_features = int(step.n_features_in_)
        if not hasattr(model, "predict_proba"):
            raise AttributeError("predict_proba")
    except Exception:
        status.errors.append("unexpected classifier structure (need Pipeline with 'classifier' step "
                             "supporting predict_proba)")
        return model, status
    if set(status.classes) != set(EXPECTED_CLASSES):
        status.errors.append(f"unexpected classes {status.classes}; expected {list(EXPECTED_CLASSES)}")
    expected_features = int(_hog().getDescriptorSize())
    if status.n_features != expected_features:
        status.errors.append(f"classifier expects {status.n_features} features; HOG produces {expected_features}")
    if not status.errors:
        try:
            import numpy as np

            blank = np.full((HOG_INPUT_SIZE[1], HOG_INPUT_SIZE[0]), 255, dtype=np.uint8)
            probs = model.predict_proba(_hog().compute(blank).reshape(1, -1))[0]
            status.smoke_prediction_ok = bool(abs(float(probs.sum()) - 1.0) < 1e-3)
            if not status.smoke_prediction_ok:
                status.errors.append("smoke prediction returned invalid probabilities")
        except Exception as exc:
            status.errors.append(f"smoke prediction failed ({type(exc).__name__})")
    return model, status


def _determine_trained_version(status: ClassifierStatus, caught) -> None:
    """Derive the saved-with version from sklearn's load-time check (never from the loaded object)."""
    saved = sorted(set(saved_versions_from_warnings(caught)))
    if len(saved) == 1:
        status.trained_sklearn, status.trained_source = saved[0], "load_warning"
    elif len(saved) > 1:
        status.trained_sklearn, status.trained_source = None, "inconsistent"
        status.errors.append("estimators inside the classifier were saved with different scikit-learn versions: "
                             + ", ".join(saved))
    else:  # sklearn compared every saved stamp with the runtime and found them equal
        status.trained_sklearn, status.trained_source = status.installed_sklearn, "equals_runtime"
    if status.recorded_sklearn and status.trained_sklearn:
        status.metadata_consistent = status.recorded_sklearn == status.trained_sklearn
        if not status.metadata_consistent:
            trust = ("the artifact is authoritative" if status.matches_recorded_sha256
                     else "the metadata describes a different file")
            status.warnings.append(f"recorded metadata says scikit-learn {status.recorded_sklearn} but the artifact "
                                   f"says {status.trained_sklearn} ({trust})")


def _compare_versions(status: ClassifierStatus, settings: Settings) -> None:
    trained, installed = _parse_version(status.trained_sklearn), _parse_version(status.installed_sklearn)
    if trained is None or installed is None:
        status.version_relation = "unknown"
        status.warnings.append("trained scikit-learn version could not be determined")
    elif trained == installed:
        status.version_relation = "exact"
    elif trained[:2] == installed[:2]:
        status.version_relation = "patch"
        status.warnings.append(f"patch-level scikit-learn difference (trained {status.trained_sklearn}, "
                               f"installed {status.installed_sklearn})")
    else:
        status.version_relation = "mismatch"
        message = (f"scikit-learn version mismatch (trained {status.trained_sklearn}, "
                   f"installed {status.installed_sklearn}); install scikit-learn=={status.trained_sklearn}")
        (status.warnings if settings.allow_sklearn_mismatch else status.errors).append(message)


def load_classifier(settings: Settings):
    """Load the classifier or raise a clear error. Returns (model, status)."""
    model, status = inspect_classifier(settings)
    if not status.exists:
        logger.error("Script classifier missing at %s", settings.classifier_path)
        raise ClassifierMissingError(
            f"Expected the original classifier at {settings.classifier_path}. "
            "Restore the original file (do not retrain); see docs/CLASSIFIER.md.")
    if not status.ok:
        logger.error("Script classifier problem: %s", "; ".join(status.errors))
        raise ClassifierIncompatibleError("; ".join(status.errors))
    for warning in status.warnings:
        logger.warning("Script classifier: %s", warning)
    return model, status


class HogScriptClassifier:
    """Existing joblib pipeline (scaler + SVC) over 64x128 HOG features (logic unchanged)."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._model = None
        self._hog = None
        self.status: Optional[ClassifierStatus] = None

    def load(self) -> ClassifierStatus:
        if self._model is None:
            self._model, self.status = load_classifier(self._settings)
            self._hog = _hog()
        return self.status  # type: ignore[return-value]

    def classify(self, image_path) -> Tuple[str, float]:
        import cv2
        import numpy as np

        self.load()
        from app.services.ocr.imageio import read_image

        image = read_image(image_path, cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError("cannot read crop")
        features = self._hog.compute(cv2.resize(image, HOG_INPUT_SIZE)).reshape(1, -1)
        probs = self._model.predict_proba(features)[0]
        classes = self._model.named_steps["classifier"].classes_
        i = int(np.argmax(probs))
        return str(classes[i]), float(probs[i])
