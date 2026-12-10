"""Check the script classifier:  python -m scripts.classifier_info [--write-meta]

--write-meta records the file's sha256 / sklearn version / classes next to it
(models/script_classifier.meta.json) so a restored file can be verified later.
It never modifies the classifier itself.
"""
from __future__ import annotations

import json
import sys

from app.core.config import load_settings
from app.services.ocr.classifier import inspect_classifier, meta_path


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    settings = load_settings()
    _, status = inspect_classifier(settings)
    print(json.dumps(status.to_dict(), indent=2))
    if "--write-meta" in argv and status.ok:
        meta_path(settings).write_text(json.dumps({
            "sha256": status.sha256, "sklearn_version": status.trained_sklearn,
            "classes": status.classes, "n_features": status.n_features,
            "note": "Recorded from the original classifier. Do not retrain or replace.",
        }, indent=2), encoding="utf-8")
        print(f"wrote {meta_path(settings)}")
    return 0 if status.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
