import io
import os
import tempfile
import time
import unittest
from pathlib import Path

import cv2
import numpy as np

from app.core.errors import InvalidImageError, InvalidInputError
from app.core.storage import (clean_temporary, create_request, delete_expired, delete_request,
                              find_expired_requests, request_dir, save_upload, write_json_atomic,
                              write_text_atomic)
from app.services.ocr.pipeline import OCRPipeline
from app.services.ocr.service import process_image
from app.services.text.reconstruction import reconstruct_text
from app.services.text.store import save_reconstruction
from tests.helpers import FakeClassifier, FakeRecognizer, ScriptedLLM, make_crop, make_settings
from tests.test_ocr_pipeline import BOX1, BOX2, FakeDetector

PNG = cv2.imencode(".png", np.full((20, 40, 3), 255, np.uint8))[1].tobytes()


class RequestIsolationTests(unittest.TestCase):
    def test_create_request_unique_and_never_reuses(self):
        s = make_settings()
        ids = {create_request(s) for _ in range(30)}
        self.assertEqual(len(ids), 30)
        rid = next(iter(ids))
        with self.assertRaises(FileExistsError):
            create_request(s, rid)

    def test_same_relative_path_in_two_requests_never_collides(self):
        s = make_settings()
        a, b = create_request(s), create_request(s)
        pa = write_text_atomic(s, a, "text/final_text.txt", "A")
        pb = write_text_atomic(s, b, "text/final_text.txt", "B")
        self.assertNotEqual(pa, pb)
        self.assertEqual((pa.read_text(), pb.read_text()), ("A", "B"))

    def test_path_traversal_rejected(self):
        s = make_settings()
        rid = create_request(s)
        for bad in ("../x.txt", "/abs/x.txt", "text/../../x.txt", ""):
            with self.assertRaises(InvalidInputError):
                write_text_atomic(s, rid, bad, "x")
        with self.assertRaises(InvalidInputError):
            request_dir(s, rid, "..", "other")


class UploadTests(unittest.TestCase):
    def setUp(self):
        self.s = make_settings()
        self.rid = create_request(self.s)

    def test_saved_in_uploads_with_unique_sanitized_name_and_no_overwrite(self):
        a = save_upload(self.s, self.rid, "My Photo (1).png", PNG)
        b = save_upload(self.s, self.rid, "My Photo (1).png", PNG)
        self.assertNotEqual(a, b)
        self.assertEqual(a.parent.name, "uploads")
        self.assertRegex(a.name, r"^[0-9a-f]{8}-My_Photo__1_\.png$")
        self.assertEqual(a.read_bytes(), PNG)

    def test_traversal_filename_is_neutralised(self):
        p = save_upload(self.s, self.rid, "../../etc/evil.png", PNG)
        self.assertEqual(p.parent.name, "uploads")
        self.assertNotIn("..", p.name)

    def test_accepts_file_like_objects(self):
        self.assertTrue(save_upload(self.s, self.rid, "a.png", io.BytesIO(PNG)).exists())

    def test_rejects_bad_extension_content_and_empty(self):
        for name, data in [("a.exe", PNG), ("a.png", b"MZ not an image"), ("a.png", b""), ("a", PNG)]:
            with self.assertRaises(InvalidImageError, msg=name):
                save_upload(self.s, self.rid, name, data)
        self.assertEqual(list((self.s.storage_dir / self.rid / "uploads").iterdir()), [])

    def test_oversize_rejected_and_partial_file_removed(self):
        from dataclasses import replace
        small = replace(self.s, max_upload_bytes=50)
        with self.assertRaises(InvalidImageError):
            save_upload(small, self.rid, "a.png", PNG + b"x" * 100)
        self.assertEqual(list((self.s.storage_dir / self.rid / "uploads").iterdir()), [])


class SeparationAndPersistenceTests(unittest.TestCase):
    def test_ocr_results_final_text_and_audio_are_stored_separately(self):
        s = make_settings()
        rid = create_request(s)
        up = save_upload(s, rid, "scan.png", PNG)
        pipe = OCRPipeline(s, FakeDetector([BOX1, BOX2]), FakeClassifier("latin", 0.95),
                           {"arabic": FakeRecognizer("", 0.0), "english": FakeRecognizer("Hello", 0.99)})
        img = np.full((200, 300, 3), 255, np.uint8)
        cv2.imwrite(str(up.with_suffix(".png")), img)  # a real, larger image so BOX polygons fit
        run = process_image(up, rid, pipeline=pipe, settings=s)
        base = s.storage_dir / rid
        self.assertTrue((base / "ocr" / "ocr_results.json").is_file())
        self.assertFalse((base / "text").exists())  # no final text yet: kept separate
        result = reconstruct_text([c for c in run.crops], ScriptedLLM("Hello\n\nHello"), s)
        paths = save_reconstruction(s, rid, result)
        self.assertEqual(Path(paths["raw_ocr"]).parent.name, "text")
        self.assertEqual(Path(paths["raw_ocr"]).read_text(), result.raw_text)
        self.assertEqual(Path(paths["final_text"]).read_text(), result.text)
        self.assertNotEqual(base / "ocr", base / "text")
        self.assertEqual(len(run.crops), 2)
        import json
        saved = json.loads((base / "ocr" / "ocr_results.json").read_text(encoding="utf-8"))
        self.assertEqual(len(saved["crops"]), 2)
        self.assertEqual(saved["crops"][1]["bbox"]["y_min"], 100)

    def test_audio_language_directories_are_separate(self):
        s = make_settings()
        rid = create_request(s)
        self.assertNotEqual(request_dir(s, rid, "audio", "en"), request_dir(s, rid, "audio", "ar"))

    def test_persist_false_writes_nothing(self):
        s = make_settings()
        rid = create_request(s)
        up = Path(s.storage_dir) / "img.png"
        cv2.imwrite(str(up), np.full((200, 300, 3), 255, np.uint8))
        pipe = OCRPipeline(s, FakeDetector([BOX1]), FakeClassifier("latin", 0.95),
                           {"arabic": FakeRecognizer("", 0), "english": FakeRecognizer("Hi", 0.99)})
        process_image(up, rid, pipeline=pipe, settings=s, persist=False)
        self.assertFalse((s.storage_dir / rid / "ocr" / "ocr_results.json").exists())

    def test_atomic_write_leaves_no_temp_files(self):
        s = make_settings()
        rid = create_request(s)
        write_json_atomic(s, rid, "text/x.json", {"a": "مرحبا"})
        self.assertEqual([p.name for p in (s.storage_dir / rid / "text").iterdir()], ["x.json"])


class CleanupTests(unittest.TestCase):
    def build(self):
        s = make_settings()
        rid = create_request(s)
        base = s.storage_dir / rid
        for rel in ("uploads/a.png", "crops/crop_001.png", "ocr/ocr_results.json", "text/final_text.txt",
                    "audio/en/en-1.mp3", "audio/ar/ar-1.mp3"):
            p = base / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"x")
        return s, rid, base

    def test_clean_temporary_removes_only_crops(self):
        s, rid, base = self.build()
        removed = clean_temporary(s, rid)
        self.assertEqual([p.name for p in removed], ["crops"])
        self.assertFalse((base / "crops").exists())
        for keep in ("uploads/a.png", "ocr/ocr_results.json", "text/final_text.txt",
                     "audio/en/en-1.mp3", "audio/ar/ar-1.mp3"):
            self.assertTrue((base / keep).exists(), keep)

    def test_clean_temporary_on_unknown_request_is_noop(self):
        self.assertEqual(clean_temporary(make_settings(), "req-doesnotexist"), [])

    def test_delete_request_is_explicit_and_scoped(self):
        s, rid, base = self.build()
        other = create_request(s)
        (s.storage_dir / other / "keep.txt").write_text("k")
        self.assertTrue(delete_request(s, rid))
        self.assertFalse(base.exists())
        self.assertTrue((s.storage_dir / other / "keep.txt").exists())
        self.assertFalse(delete_request(s, rid))
        with self.assertRaises(InvalidInputError):
            delete_request(s, "../..")

    @unittest.skipIf(os.name == "nt", "symlink creation needs privileges on Windows")
    def test_symlinked_request_dir_is_never_followed(self):
        s = make_settings()
        outside = Path(tempfile.mkdtemp())
        (outside / "precious.txt").write_text("keep me")
        s.storage_dir.mkdir(parents=True, exist_ok=True)
        (s.storage_dir / "req-symlink01").symlink_to(outside, target_is_directory=True)
        self.assertFalse(delete_request(s, "req-symlink01"))
        self.assertEqual(clean_temporary(s, "req-symlink01"), [])
        self.assertTrue((outside / "precious.txt").exists())

    def test_expiry_defaults_to_dry_run_and_only_touches_old_requests(self):
        s, old_id, old_base = self.build()
        new_id = create_request(s)
        (s.storage_dir / new_id / "f.txt").write_text("fresh")
        past = time.time() - 10 * 86400
        for root, dirs, files in os.walk(old_base):
            for name in dirs + files:
                os.utime(os.path.join(root, name), (past, past))
        os.utime(old_base, (past, past))
        self.assertEqual([r for r, _ in find_expired_requests(s, 86400)], [old_id])
        self.assertEqual(delete_expired(s, 86400), [old_id])  # dry run by default
        self.assertTrue(old_base.exists())
        self.assertEqual(delete_expired(s, 86400, dry_run=False), [old_id])
        self.assertFalse(old_base.exists())
        self.assertTrue((s.storage_dir / new_id / "f.txt").exists())


if __name__ == "__main__":
    unittest.main()
