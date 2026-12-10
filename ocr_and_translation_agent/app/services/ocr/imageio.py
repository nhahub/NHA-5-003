"""Image I/O that works with non-ASCII paths on Windows (cv2.imread/imwrite silently fail there)."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def read_image(path, flags: int = cv2.IMREAD_COLOR):
    """Decode an image file; returns None when it is empty or not a decodable image."""
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, flags)


def write_png(path, image) -> bool:
    ok, buffer = cv2.imencode(".png", image)
    if not ok:
        return False
    buffer.tofile(str(Path(path)))
    return True
