"""Measure the effects of tile layout with change suppression disabled.

The first frame uses the full RGB packet. At every subsequent matching shape,
transmit a standard tile packet with all change flags set, followed by all
tiles in raster order. This includes zero padding and the packed bitmap.
"""
import hashlib
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

from codec import FULL, TILE, decode, packet, tile_view


def summarize_layout(task, paths, expected_sha256=None):
    """Return aggregate sizes for an ordered list of PNG files."""
    del task  # Same API as the task-seeded permutation control
    paths = list(paths)
    checks = (
        list(expected_sha256) if expected_sha256 is not None else [None] * len(paths)
    )
    if len(checks) != len(paths):
        raise ValueError("Number of source digests differs from frame count")
    previous = None
    total = verified = 0
    for index, (path, expected) in enumerate(zip(paths, checks)):
        source = Path(path).read_bytes()
        if expected is not None and hashlib.sha256(source).hexdigest() != expected:
            raise ValueError(f"Source digest differs at frame {index}")
        with Image.open(BytesIO(source)) as image:
            if image.format != "PNG":
                raise ValueError(f"Expected PNG at frame {index}")
            frame = np.asarray(image.convert("RGB"))
        if previous is None or frame.shape != previous.shape:
            record = packet(FULL, frame, frame.tobytes())
        else:
            grid = tile_view(frame)
            mask = np.ones(grid.shape[:2], dtype=bool)
            bitmap = np.packbits(mask, bitorder="big").tobytes()
            record = packet(TILE, frame, bitmap + grid.tobytes(order="C"))
        previous = decode(record, previous)
        if not np.array_equal(previous, frame):
            raise RuntimeError(f"RGB mismatch at frame {index}")
        verified += 1
        total += len(record)
    return dict(frames=len(paths), layout_bytes=total, verified_frames=verified)
