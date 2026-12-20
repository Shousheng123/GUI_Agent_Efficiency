"""Ablation over fixed square tile widths for lossless RGB replay.

Tile side is a session parameter shared by sender and receiver. Every
condition uses the original 13-byte packet header and zlib configuration.
The first frame and each resolution change use a full RGB record.
"""
import hashlib
from io import BytesIO
from pathlib import Path
import zlib

import numpy as np
from PIL import Image

from codec import FULL, TILE, HEADER, decode, packet

SIDES = (8, 16, 32, 64, 128, 256)


def grid(array, side):
    h, w = array.shape[:2]
    if h % side or w % side:
        pad = ((0, -h % side), (0, -w % side)) + ((0, 0),) * (array.ndim - 2)
        array = np.pad(array, pad)
        h, w = array.shape[:2]
    shape = (h // side, side, w // side, side) + array.shape[2:]
    return array.reshape(shape).swapaxes(1, 2)


def decode_tile(record, previous, side):
    """Decode a tile record using only its bytes, tile width and previous RGB."""
    mode, w, h, size = HEADER.unpack_from(record)
    if mode != TILE or len(record) != HEADER.size + size:
        raise ValueError("Invalid tile packet")
    if previous.shape != (h, w, 3):
        raise ValueError("Incompatible reference")
    plain = zlib.decompress(record[HEADER.size :])
    nh, nw = (h + side - 1) // side, (w + side - 1) // side
    n = (nh * nw + 7) // 8
    mask = (
        np.unpackbits(
            np.frombuffer(plain, dtype=np.uint8, count=n), count=nh * nw, bitorder="big"
        )
        .reshape(nh, nw)
        .astype(bool)
    )
    values = np.frombuffer(plain, dtype=np.uint8, offset=n)
    blocks = values.reshape(int(mask.sum()), side, side, 3)
    result = np.empty((nh * side, nw * side, 3), dtype=np.uint8)
    result[:h, :w] = previous
    grid(result, side)[mask] = blocks
    return result[:h, :w]


def summarize_sizes(task, paths, expected_sha256=None):
    """Return verified RGB frame counts and aggregate packet bytes by tile side."""
    del task
    paths = list(paths)
    checks = (
        list(expected_sha256) if expected_sha256 is not None else [None] * len(paths)
    )
    if len(checks) != len(paths):
        raise ValueError("Number of source digests differs from frame count")
    totals = {f"tile_{side}_bytes": 0 for side in SIDES}
    previous = None
    verified = 0
    for index, (path, expected) in enumerate(zip(paths, checks)):
        source = Path(path).read_bytes()
        if expected is not None and hashlib.sha256(source).hexdigest() != expected:
            raise ValueError(f"Source digest differs at frame {index}")
        with Image.open(BytesIO(source)) as image:
            if image.format != "PNG":
                raise ValueError(f"Expected PNG at frame {index}")
            frame = np.asarray(image.convert("RGB"))
        if previous is None or previous.shape != frame.shape:
            record = packet(FULL, frame, frame.tobytes())
            if not np.array_equal(decode(record), frame):
                raise RuntimeError(f"Full RGB mismatch at frame {index}")
            for key in totals:
                totals[key] += len(record)
        else:
            delta = np.bitwise_xor(previous, frame)
            changed = (delta[..., 0] | delta[..., 1] | delta[..., 2]) != 0
            # A doubled tile is dirty if any of its four children are dirty.
            mask, prior_side = changed, 1
            for side in SIDES:
                mask = grid(mask, side // prior_side).any(axis=(2, 3))
                prior_side = side
                bitmap = np.packbits(mask, bitorder="big").tobytes()
                values = grid(frame, side)[mask].tobytes()
                record = packet(TILE, frame, bitmap + values)
                if not np.array_equal(decode_tile(record, previous, side), frame):
                    raise RuntimeError(f"RGB mismatch at frame {index}, side {side}")
                totals[f"tile_{side}_bytes"] += len(record)
        # The shared reference is valid for every width by exact equality.
        previous = frame
        verified += 1
    return dict(frames=len(paths), verified_frames=verified, **totals)
