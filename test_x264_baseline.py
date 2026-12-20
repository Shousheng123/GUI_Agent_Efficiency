"""Synthetic tests for the optional H.264 replay. Set FFMPEG to select a binary."""
import hashlib
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from x264_baseline import summarize_x264


class TestX264(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.a = Path(directory.name) / "a.png"
        self.b = Path(directory.name) / "b.png"
        image = Image.new("RGBA", (97, 83), (55, 33, 62, 12))
        image.save(self.a)
        image.putpixel((96, 82), (0, 255, 127, 0))
        image.save(self.b)

    def test_reject_inputs(self):
        with self.assertRaises(ValueError):
            summarize_x264([])
        with self.assertRaises(ValueError):
            summarize_x264([self.a], [])
        with self.assertRaisesRegex(ValueError, "digest"):
            summarize_x264([self.a], ["0" * 64])
        Image.new("RGB", (96, 83)).save(self.b)
        with self.assertRaisesRegex(ValueError, "resolution"):
            summarize_x264([self.a, self.b])

    def test_detect_drop_and_order(self):
        with Image.open(self.a) as a, Image.open(self.b) as b:
            first, second = a.convert("RGB").tobytes(), b.convert("RGB").tobytes()
        for bad_output, error in ((first, "count"), (second + first, "frame 0")):
            outputs = [(b"encoded", 0.1), (bad_output, 0.1)]
            with patch("x264_baseline._run", side_effect=outputs):
                with self.assertRaisesRegex(RuntimeError, error):
                    summarize_x264([self.a, self.b])

    def test_rgb_round_trip(self):
        ffmpeg = os.getenv("FFMPEG") or shutil.which("ffmpeg")
        if not ffmpeg:
            self.skipTest("Set FFMPEG to an FFmpeg build with libx264rgb")
        encoders = subprocess.check_output([ffmpeg, "-hide_banner", "-encoders"])
        if b"libx264rgb" not in encoders:
            self.skipTest("libx264rgb is unavailable")
        paths = [self.a, self.a, self.b, self.a]
        hashes = [hashlib.sha256(p.read_bytes()).hexdigest() for p in paths]
        measured = summarize_x264(paths, hashes, ffmpeg)
        self.assertEqual(measured["verified_frames"], len(paths))
        self.assertEqual(measured["frames"], len(paths))
        self.assertEqual(measured["png_bytes"], sum(p.stat().st_size for p in paths))
        first = summarize_x264(paths[:1], ffmpeg=ffmpeg)
        self.assertGreater(first["x264_bytes"], 0)
        self.assertGreater(measured["x264_bytes"], first["x264_bytes"])


if __name__ == "__main__":
    unittest.main()
