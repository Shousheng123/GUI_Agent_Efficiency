"""Offline checks for temporal and tile-layout control conditions."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np
from PIL import Image

from codec import summarize_episode
from layout_control import summarize_layout
from order_control import permuted_indices, summarize_permutation


class TestControls(unittest.TestCase):
    def test_layout(self):
        with TemporaryDirectory() as tmp:
            paths = [Path(tmp) / f"{i}.png" for i in range(2)]
            for i, path in enumerate(paths):
                Image.fromarray(np.full((75, 49, 3), i, dtype=np.uint8)).save(path)
            reference = summarize_episode(paths)
            self.assertEqual(reference["tiles"], 6)
            self.assertEqual(reference["changed_tiles"], 6)
            self.assertEqual(
                reference["tile_bytes"], summarize_layout(7, paths)["layout_bytes"]
            )
            same = [paths[0], paths[0]]
            self.assertGreater(
                summarize_layout(7, same)["layout_bytes"],
                summarize_episode(same)["tile_bytes"],
            )

    def test_order(self):
        with TemporaryDirectory() as tmp:
            paths = [Path(tmp) / f"{i}.png" for i in range(11)]
            for i, path in enumerate(paths):
                Image.fromarray(np.full((27, 34, 3), i, dtype=np.uint8)).save(path)
            reference = summarize_episode(paths)
            order = permuted_indices(len(paths), 7)
            self.assertEqual(order[0], 0)
            self.assertEqual(sorted(order), list(range(len(paths))))
            expected = summarize_episode([paths[i] for i in order])
            control = summarize_permutation(7, paths)
            self.assertGreater(control.pop("moved_frames"), 0)
            self.assertEqual(expected, control)
            for k in ["png_bytes", "full_bytes", "first_bytes", "frames"]:
                self.assertEqual(reference[k], control[k])


if __name__ == "__main__":
    unittest.main()
