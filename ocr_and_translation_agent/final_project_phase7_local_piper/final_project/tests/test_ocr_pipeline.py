import unittest
from pathlib import Path

import cv2
import numpy as np

from app.core.errors import InvalidImageError
from app.services.ocr.cropping import crop_regions, validate_image
from app.services.ocr.paddle_adapters import HogScriptClassifier
from app.services.ocr.pipeline import OCRPipeline
from tests.helpers import FakeClassifier, FakeRecognizer, make_settings


def write_image(dir_: Path, name="img.png", w=300, h=200):
    path = dir_ / name
    img = np.full((h, w, 3), 255, np.uint8)
    cv2.rectangle(img, (20, 20), (120, 50), (0, 0, 0), -1)
    cv2.imwrite(str(path), img)
    return path


class FakeDetector:
    def __init__(self, polys):
        self.polys = polys

    def detect(self, path):
        return self.polys


BOX1 = [(20, 20), (120, 20), (120, 50), (20, 50)]
BOX2 = [(150, 100), (250, 100), (250, 130), (150, 130)]


class ImageValidationTests(unittest.TestCase):
    def setUp(self):
        self.s = make_settings()
        self.dir = self.s.storage_dir

    def test_valid_image(self):
        self.assertEqual(validate_image(write_image(self.dir), self.s).shape[:2], (200, 300))

    def test_rejects_bad_extension_missing_corrupt_and_oversize(self):
        txt = self.dir / "a.txt"
        txt.write_text("x")
        for p in (txt, self.dir / "nope.png"):
            with self.assertRaises(InvalidImageError):
                validate_image(p, self.s)
        bad = self.dir / "bad.png"
        bad.write_bytes(b"not an image")
        with self.assertRaises(InvalidImageError):
            validate_image(bad, self.s)
        from dataclasses import replace
        with self.assertRaises(InvalidImageError):
            validate_image(write_image(self.dir, "big.png"), replace(self.s, max_upload_bytes=10))
        with self.assertRaises(InvalidImageError):
            validate_image(write_image(self.dir, "px.png"), replace(self.s, max_image_pixels=100))


class CroppingTests(unittest.TestCase):
    def test_bbox_and_polygon_preserved(self):
        s = make_settings()
        img = validate_image(write_image(s.storage_dir), s)
        regions = crop_regions(img, [BOX1, BOX2], s.storage_dir / "crops")
        self.assertEqual([r.crop_id for r in regions], ["crop_001", "crop_002"])
        self.assertEqual((regions[1].bbox.x_min, regions[1].bbox.y_min, regions[1].bbox.x_max,
                          regions[1].bbox.y_max), (150, 100, 250, 130))
        self.assertTrue(regions[0].image_path.exists())
        self.assertEqual(cv2.imread(str(regions[0].image_path)).shape[:2], (30, 100))

    def test_degenerate_polygon_skipped(self):
        s = make_settings()
        img = validate_image(write_image(s.storage_dir), s)
        self.assertEqual(crop_regions(img, [[(5, 5)] * 4], s.storage_dir / "c"), [])


class PipelineTests(unittest.TestCase):
    def build(self, polys, ar, en, label="latin"):
        s = make_settings()
        p = OCRPipeline(s, FakeDetector(polys), FakeClassifier(label, 0.95),
                        {"arabic": FakeRecognizer(*ar), "english": FakeRecognizer(*en)})
        return s, p

    def test_end_to_end_two_crops_keep_positions(self):
        s, p = self.build([BOX1, BOX2], ("", 0.0), ("Hello", 0.99))
        run = p.run(write_image(s.storage_dir), "req-aaaaaaaa")
        self.assertEqual(len(run.crops), 2)
        self.assertEqual(run.crops[1].bbox.y_min, 100)
        self.assertEqual(run.image_size, (300, 200))
        self.assertEqual(run.warnings, [])

    def test_no_text_detected_warns(self):
        s, p = self.build([], ("", 0), ("", 0))
        run = p.run(write_image(s.storage_dir), "req-aaaaaaaa")
        self.assertEqual((run.crops, run.warnings), ([], ["no_text_detected"]))

    def test_empty_ocr_results_warn(self):
        s, p = self.build([BOX1], ("", 0.0), ("", 0.0))
        run = p.run(write_image(s.storage_dir), "req-aaaaaaaa")
        self.assertIn("ocr_returned_no_text", run.warnings)

    def test_invalid_image_raises(self):
        s, p = self.build([BOX1], ("", 0), ("", 0))
        with self.assertRaises(InvalidImageError):
            p.run(s.storage_dir / "missing.png", "req-aaaaaaaa")


class RealClassifierTests(unittest.TestCase):
    """Loads the real joblib (needs scikit-learn); verifies the adapter contract only, not accuracy."""

    def test_real_classifier_contract(self):
        s = make_settings()
        if not Path(s.classifier_path).exists():
            self.skipTest("classifier file not present")
        path = write_image(s.storage_dir)
        label, conf = HogScriptClassifier(s).classify(path)
        self.assertIn(label, {"arabic", "latin", "numeric"})
        self.assertTrue(0.0 <= conf <= 1.0)


if __name__ == "__main__":
    unittest.main()


class NonAsciiPathTests(unittest.TestCase):
    """cv2.imread/imwrite fail on non-ASCII Windows paths; our I/O must not."""

    def setUp(self):
        import tempfile
        from dataclasses import replace
        self.root = Path(tempfile.mkdtemp()) / "مجلد_المشروع"
        self.root.mkdir()
        self.settings = replace(make_settings(), storage_dir=self.root / "storage")

    def test_roundtrip_and_pipeline_inside_a_non_ascii_directory(self):
        from app.services.ocr.imageio import read_image, write_png
        img = np.full((200, 300, 3), 255, np.uint8)
        path = self.root / "صورة.png"
        self.assertTrue(write_png(path, img))
        self.assertEqual(read_image(path).shape, (200, 300, 3))
        pipe = OCRPipeline(self.settings, FakeDetector([BOX1]), FakeClassifier("latin", 0.95),
                           {"arabic": FakeRecognizer("", 0), "english": FakeRecognizer("Hi", 0.99)})
        run = pipe.run(path, "req-aaaaaaaa")
        self.assertEqual(run.crops[0].text, "Hi")
        self.assertTrue(run.crops[0].image_path.exists())

    def test_empty_and_corrupt_files_still_rejected(self):
        for name, data in (("e.png", b""), ("c.png", b"garbage")):
            p = self.root / name
            p.write_bytes(data)
            with self.assertRaises(InvalidImageError):
                validate_image(p, self.settings)
