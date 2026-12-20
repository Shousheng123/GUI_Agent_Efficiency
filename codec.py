"""Lossless RGB packet codecs and an episode-level replay experiment.

An ordered list of local PNG files is the only required input. The experiment
compares independent records, exact repeat suppression, framewise XOR and
changed tiles, plus the packet-by-packet minimum. All packets use the same
13-byte framing and require at most one decoded reference frame. This is a
research implementation for trusted inputs. Nothing is transmitted.
"""
import hashlib
from io import BytesIO
from pathlib import Path
import struct
import zlib

import numpy as np
from PIL import Image


FULL, XOR, TILE, REPEAT = range(4)
METHODS = ("full", "xor", "tile", "repeat")
HEADER = struct.Struct(">BIII")  # mode, width, height, payload length
SIDE = 32
LEVEL = 6


def tile_view(image):
    """Return a grid of row-major tiles, padding the right and bottom with zero."""
    h, w = image.shape[:2]
    if h % SIDE or w % SIDE:
        pad = ((0, -h % SIDE), (0, -w % SIDE)) + ((0, 0),) * (image.ndim - 2)
        image = np.pad(image, pad)
    h, w = image.shape[:2]
    shape = (h // SIDE, SIDE, w // SIDE, SIDE) + image.shape[2:]
    return image.reshape(shape).swapaxes(1, 2)


def packet(mode, frame, plain):
    """Build one record. An exact repeat has an empty payload."""
    payload = zlib.compress(plain, LEVEL) if mode != REPEAT else b""
    h, w, _ = frame.shape
    return HEADER.pack(mode, w, h, len(payload)) + payload


def encode(frame, previous=None):
    """Return candidate records and numeric transition diagnostics for HWC uint8 RGB."""
    if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
        raise ValueError("Expected an RGB byte array")
    records = {FULL: packet(FULL, frame, frame.tobytes())}
    counts = dict(
        transitions=0,
        equal_pairs=0,
        transition_pixels=0,
        changed_pixels=0,
        tiles=0,
        changed_tiles=0,
    )
    if previous is None or previous.shape != frame.shape:
        return records, counts

    delta = np.bitwise_xor(previous, frame)
    changed = (delta[..., 0] | delta[..., 1] | delta[..., 2]) != 0
    mask = tile_view(changed).any(axis=(2, 3))
    bitmap = np.packbits(mask, bitorder="big").tobytes()
    records[XOR] = packet(XOR, frame, delta.tobytes())
    records[TILE] = packet(TILE, frame, bitmap + tile_view(frame)[mask].tobytes())
    pixels = int(np.count_nonzero(changed))
    if not pixels:
        records[REPEAT] = packet(REPEAT, frame, b"")
    counts.update(
        transitions=1,
        equal_pairs=int(not pixels),
        transition_pixels=changed.size,
        changed_pixels=pixels,
        tiles=mask.size,
        changed_tiles=int(mask.sum()),
    )
    return records, counts


def decode(record, previous=None):
    """Read a record using only the transmitted bytes and last decoded frame."""
    mode, w, h, size = HEADER.unpack_from(record)
    if len(record) != HEADER.size + size or mode not in range(len(METHODS)):
        raise ValueError("Invalid header")
    if mode != FULL and (previous is None or previous.shape != (h, w, 3)):
        raise ValueError("Missing or incompatible reference frame")
    if mode == REPEAT:
        if size:
            raise ValueError("Unexpected repeat payload")
        return previous.copy()
    plain = zlib.decompress(record[HEADER.size :])
    if mode == TILE:
        nh, nw = (h + SIDE - 1) // SIDE, (w + SIDE - 1) // SIDE
        nmask = (nh * nw + 7) // 8
        mask = (
            np.unpackbits(
                np.frombuffer(plain, dtype=np.uint8, count=nmask),
                count=nh * nw,
                bitorder="big",
            )
            .reshape(nh, nw)
            .astype(bool)
        )
        values = np.frombuffer(plain, dtype=np.uint8, offset=nmask)
        blocks = values.reshape(int(mask.sum()), SIDE, SIDE, 3)
        result = np.empty((nh * SIDE, nw * SIDE, 3), dtype=np.uint8)
        result[:h, :w] = previous
        tile_view(result)[mask] = blocks
        return result[:h, :w]
    array = np.frombuffer(plain, dtype=np.uint8).reshape(h, w, 3)
    return np.bitwise_xor(previous, array) if mode == XOR else array


def summarize_episode(paths, expected_sha256=None):
    """Replay one ordered episode. Optionally verify source SHA-256 for each PNG.

    Every encoder, including the independent full raster, falls back to a
    full record at episode start and at a resolution change. The first_bytes
    field includes just the first full record. Transition counts exclude such
    resets. png_bytes sums source file sizes, before any packet framing.
    """
    paths = list(paths)
    checks = (
        list(expected_sha256) if expected_sha256 is not None else [None] * len(paths)
    )
    if len(checks) != len(paths):
        raise ValueError("Number of source digests differs from frame count")
    totals = dict(
        frames=0,
        transitions=0,
        equal_pairs=0,
        transition_pixels=0,
        changed_pixels=0,
        tiles=0,
        changed_tiles=0,
        png_bytes=0,
        full_bytes=0,
        repeat_bytes=0,
        xor_bytes=0,
        tile_bytes=0,
        adaptive_bytes=0,
        first_bytes=0,
        adaptive_full=0,
        adaptive_xor=0,
        adaptive_tile=0,
        adaptive_repeat=0,
        verified_frames=0,
        adaptive_k5_bytes=0,
        adaptive_k10_bytes=0,
    )
    previous = None
    for index, (path, expected) in enumerate(zip(paths, checks)):
        source = Path(path).read_bytes()
        if expected is not None and hashlib.sha256(source).hexdigest() != expected:
            raise ValueError(f"Source digest differs at frame {index}")
        totals["png_bytes"] += len(source)
        with Image.open(BytesIO(source)) as image:
            if image.format != "PNG":
                raise ValueError(f"Expected PNG at frame {index}")
            frame = np.asarray(image.convert("RGB"))
        records, counts = encode(frame, previous)
        # By induction each decoder's prior output equals this shared reference.
        # Check every packet, including ones the adaptive selector discarded.
        for mode, record in records.items():
            reconstruction = decode(record, previous)
            if not np.array_equal(reconstruction, frame):
                raise RuntimeError(f"RGB mismatch at frame {index}, mode {mode}")
        totals["verified_frames"] += 1
        totals["frames"] += 1
        for key, value in counts.items():
            totals[key] += value
        for mode, name in enumerate(METHODS):
            totals[name + "_bytes"] += len(records.get(mode, records[FULL]))
        selected = min(records, key=lambda mode: (len(records[mode]), mode))
        totals["adaptive_bytes"] += len(records[selected])
        totals["adaptive_" + METHODS[selected]] += 1
        for k in (5, 10):
            totals[f"adaptive_k{k}_bytes"] += len(
                records[selected if index % k else FULL]
            )
        if index == 0:
            totals["first_bytes"] = len(records[FULL])
        previous = frame
    return totals


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", help="PNG paths in temporal order")
    print(json.dumps(summarize_episode(parser.parse_args().paths), indent=2))
