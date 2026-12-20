"""Measure source-screen changes. No images or text are written to disk."""
from pathlib import Path
import numpy as np
from PIL import Image


def rgb(path):
    with Image.open(Path(path)) as im:
        return np.array(im.convert("RGB"))


def features(a, b):
    """Native RGB differences. Use actual areas of partial tiles on edges."""
    assert a.shape == b.shape and a.dtype == b.dtype == np.uint8 and a.shape[2] == 3
    changed = (a != b).any(2)
    h, w = changed.shape
    out = dict(equal=int(not changed.any()), changed=changed.mean())
    # max channel difference per pixel
    out["visible"] = (np.abs(a.astype("int16") - b).max(2) > 16).mean()
    for side in (16, 32, 64):
        pad = np.pad(changed, ((0, (-h) % side), (0, (-w) % side)))
        cells = pad.reshape(pad.shape[0] // side, side, -1, side).any((1, 3))
        dirty = np.repeat(np.repeat(cells, side, axis=0), side, axis=1)[:h, :w]
        out["dirty" + str(side)] = dirty.mean()
        assert (changed & ~dirty).sum() == 0
    return out
