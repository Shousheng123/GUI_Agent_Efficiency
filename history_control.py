"""Reference any earlier exact RGB image within an episode."""
import hashlib
import struct
from io import BytesIO
from pathlib import Path
import numpy as np
from PIL import Image
from codec import FULL, HEADER, decode, packet

HISTORY = 4


def summarize_history(paths, expected_sha256=None):
    paths = list(paths)
    digests = (
        list(expected_sha256) if expected_sha256 is not None else [None] * len(paths)
    )
    if len(paths) != len(digests):
        raise ValueError("Wrong digest count")
    known = {}
    decoded = []
    repeat = total = 0
    for path, digest in zip(paths, digests):
        raw = Path(path).read_bytes()
        if digest is not None and hashlib.sha256(raw).hexdigest() != digest:
            raise RuntimeError("Unexpected file digest")
        with Image.open(BytesIO(raw)) as im:
            x = np.asarray(im.convert("RGB"))
        h, w, _ = x.shape
        ident = (h, w, hashlib.sha256(x.tobytes()).digest())
        if ident in known:
            packet_bytes = HEADER.pack(HISTORY, w, h, 4) + struct.pack(
                ">I", known[ident]
            )
            repeat += 1
        else:
            known[ident] = len(decoded)
            packet_bytes = packet(FULL, x, x.tobytes())
        mode, _, _, _ = HEADER.unpack_from(packet_bytes)
        if mode == HISTORY:
            index = struct.unpack(">I", packet_bytes[HEADER.size :])[0]
            y = decoded[index]
        else:
            y = decode(packet_bytes)
        if not np.array_equal(x, y):
            raise RuntimeError("History reconstruction mismatch")
        decoded.append(y)
        total += len(packet_bytes)
    return dict(
        frames=len(paths),
        verified_frames=len(decoded),
        history_hits=repeat,
        history_bytes=total,
    )
