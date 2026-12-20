"""Regression tests of the paired sample, metering and lossless replay."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
from PIL import Image
import reproduce as r
from codec import summarize_episode
from size_control import summarize_sizes
from history_control import summarize_history
from vision import features


class Tests(unittest.TestCase):
    def test_tiles_and_history(self):
        rng = np.random.default_rng(81)
        a = rng.integers(0, 256, (39, 65, 3), dtype=np.uint8)
        b = a.copy()
        b[-1, -1, 1] ^= 255
        self.assertEqual(features(a, b)["visible"], 1 / (39 * 65))
        self.assertEqual(features(a, b)["dirty32"], 7 / (39 * 65))
        with tempfile.TemporaryDirectory() as folder:
            seq = []
            for i, image in enumerate([a, b, b, a, a[:18], a]):
                path = Path(folder) / f"{i}.png"
                Image.fromarray(image).save(path)
                seq.append(path)
            base = summarize_episode(seq)
            self.assertEqual(
                base["tile_bytes"], summarize_sizes(1, seq)["tile_32_bytes"]
            )
            h = summarize_history(seq)
            self.assertEqual((h["history_hits"], h["verified_frames"]), (3, 6))

    def test_meter(self):
        z = r.read("web")
        z = r.pair(z, z.reported.notna() & (z.native == 1))
        a, b = r.sides(z)
        self.assertEqual((len(a), sum(a.success), sum(b.success)), (56, 46, 44))
        self.assertEqual(sum((a.act < b.act) & (a.reported > b.reported)), 30)
        self.assertTrue(((a.reported - a.cache) < b.reported).all())
        self.assertAlmostEqual(a.act.sum() / a.success.sum(), 335 / 46)

    def test_replay(self):
        for tag, n in [("web", 1161), ("desktop", 5694)]:
            x = r.checked_codec(tag)
            self.assertEqual(x.frames.sum(), n)
            self.assertTrue((x.tile_bytes >= x.adaptive_bytes).all())

    def test_preserve_task_pairs(self):
        q = np.array(["a", "b", "a", "c", "c", "b", "c"])
        i = r.draw(q)
        for label in ("a", "b", "c"):
            self.assertTrue(((q[i] == label).sum(1) == sum(q == label)).all())


if __name__ == "__main__":
    unittest.main()
