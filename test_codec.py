"""Unit and replay checks on synthetic RGB images, including non-square edges."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np
from PIL import Image

from codec import HEADER, REPEAT, encode, decode, summarize_episode


class TestCodec(unittest.TestCase):
    def test_roundtrip(self):
        rng = np.random.default_rng(8675309)
        previous = None
        for shape in [
            (1, 1, 3),
            (31, 64, 3),
            (32, 32, 3),
            (99, 127, 3),
            (1080, 1920, 3),
        ]:
            base = rng.integers(0, 256, size=shape, dtype="uint8")
            other = np.bitwise_xor(base, 75)
            edge = base.copy()
            edge[-1, -1, 0] ^= 1
            for current in [base, edge, edge, other]:
                candidates, counts = encode(current, previous)
                for data in candidates.values():
                    self.assertTrue(np.array_equal(current, decode(data, previous)))
                if previous is not None and previous.shape == current.shape:
                    self.assertEqual(
                        counts["changed_pixels"],
                        np.count_nonzero((previous != current).any(axis=2)),
                    )
                    self.assertEqual(REPEAT in candidates, not counts["changed_pixels"])
                else:
                    self.assertEqual(len(candidates), 1)
                previous = current

    def test_episode(self):
        with TemporaryDirectory() as tmp:
            frame = np.zeros((97, 63, 3), dtype=np.uint8)
            first, second = Path(tmp) / "a.png", Path(tmp) / "b.png"
            Image.fromarray(frame).save(first)
            frame[32, 1] += 3
            Image.fromarray(frame).save(second)
            paths = [first, first, second]
            valid = [sha256(f.read_bytes()).hexdigest() for f in paths]
            s = summarize_episode(paths, valid)
            self.assertEqual(s["verified_frames"], 3)
            self.assertEqual(s["transitions"], 2)
            self.assertEqual(s["equal_pairs"], 1)
            self.assertEqual(s["changed_pixels"], 1)
            self.assertEqual(s["changed_tiles"], 1)
            self.assertEqual(
                s["full_bytes"] - s["repeat_bytes"], s["first_bytes"] - HEADER.size
            )
            self.assertLessEqual(
                s["adaptive_bytes"],
                min(s[k + "_bytes"] for k in ("xor", "full", "tile", "repeat")),
            )
            with self.assertRaises(ValueError):
                summarize_episode(paths, valid[::-1])


if __name__ == "__main__":
    unittest.main()
