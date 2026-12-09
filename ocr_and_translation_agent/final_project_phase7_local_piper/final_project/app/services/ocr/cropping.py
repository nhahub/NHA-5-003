from __future__ import annotations

from pathlib import Path
from typing import List, Sequence

import cv2
import numpy as np

from app.core.config import Settings
from app.core.errors import InvalidImageError
from app.services.ocr.imageio import read_image, write_png
from app.services.ocr.models import BBox, CropRegion, Point


def order_points(points) -> np.ndarray:
    pts = np.array(points, dtype=np.float32)
    sums = pts.sum(axis=1)
    diffs = np.diff(pts, axis=1)
    return np.array([pts[np.argmin(sums)], pts[np.argmin(diffs)],
                     pts[np.argmax(sums)], pts[np.argmax(diffs)]], dtype=np.float32)


def perspective_crop(image: np.ndarray, points):
    pts = order_points(points)
    tl, tr, br, bl = pts
    width = int(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl)))
    height = int(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr)))
    if width <= 0 or height <= 0:
        return None
    dst = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], dtype=np.float32)
    matrix = cv2.getPerspectiveTransform(pts, dst)
    return cv2.warpPerspective(image, matrix, (width, height))


def validate_image(path, settings: Settings) -> np.ndarray:
    """Return the decoded image or raise InvalidImageError (type, size, decodability, pixel count)."""
    path = Path(path)
    if path.suffix.lower() not in settings.allowed_image_extensions:
        raise InvalidImageError("unsupported extension", code="unsupported_image_type")
    if not path.is_file():
        raise InvalidImageError("file missing")
    if path.stat().st_size > settings.max_upload_bytes:
        raise InvalidImageError("file too large", code="file_too_large")
    try:
        image = read_image(path)
    except OSError:
        raise InvalidImageError("unreadable") from None
    if image is None:
        raise InvalidImageError("not decodable")
    h, w = image.shape[:2]
    if h * w > settings.max_image_pixels:
        raise InvalidImageError("too many pixels")
    return image


def crop_regions(image: np.ndarray, polygons: Sequence[Sequence[Point]], out_dir) -> List[CropRegion]:
    """Crop each polygon, keeping its polygon, bounding box and detector index."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    regions: List[CropRegion] = []
    for index, polygon in enumerate(polygons):
        crop = perspective_crop(image, polygon)
        if crop is None:
            continue
        crop_id = f"crop_{len(regions) + 1:03d}"
        path = out_dir / f"{crop_id}.png"
        if not write_png(path, crop):
            raise OSError("could not save crop")
        poly = tuple((float(x), float(y)) for x, y in polygon)
        regions.append(CropRegion(crop_id, index, poly, BBox.from_polygon(poly), path))
    return regions
