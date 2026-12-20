"""Measure one lossless H.264/AVC stream from ordered, fixed-size PNGs.

Usage: python x264_baseline.py [--ffmpeg EXECUTABLE] frame1.png frame2.png ...
Use short local episodes. Compressed and uncompressed data stay in memory.
"""
import argparse
import hashlib
import json
import os
import subprocess
from io import BytesIO
from pathlib import Path
from time import perf_counter

from PIL import Image


def commands(ffmpeg, width, height):
    """One reference, one coding thread and no lookahead or frame reordering."""
    common = [os.fspath(ffmpeg), "-hide_banner", "-loglevel", "error", "-nostdin",
              "-xerror", "-filter_threads", "1", "-threads:v", "1"]
    encode = common + [
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-video_size", f"{width}x{height}",
        "-framerate", "30", "-i", "pipe:0", "-c:v", "libx264rgb",
        "-preset", "medium", "-tune", "zerolatency", "-crf", "0",
        "-refs", "1", "-bf", "0", "-g", "250", "-threads:v", "1",
        "-pix_fmt", "rgb24", "-fps_mode", "passthrough", "-f", "h264", "pipe:1",
    ]
    decode = common + [
        "-f", "h264", "-i", "pipe:0", "-c:v", "rawvideo", "-pix_fmt", "rgb24",
        "-threads:v", "1", "-fps_mode", "passthrough", "-f", "rawvideo", "pipe:1",
    ]
    return encode, decode


def _run(command, source):
    start = perf_counter()
    result = subprocess.run(command, input=source, capture_output=True)
    elapsed = perf_counter() - start
    if result.returncode:
        raise RuntimeError(result.stderr.decode(errors="replace"))
    return result.stdout, elapsed


def summarize_x264(paths, expected_sha256=None, ffmpeg="ffmpeg"):
    """Count all Annex B bytes, including stream headers and the first frame.

    RGB means Pillow convert("RGB"), excluding alpha and PNG metadata. Timings
    include process launch and pipe I/O. PNG loading and post-decode comparison
    are outside those timers. Every episode starts a new encoder and decoder.
    """
    paths = list(paths)
    checks = list(expected_sha256) if expected_sha256 is not None else [None] * len(paths)
    if not paths or len(checks) != len(paths):
        raise ValueError("Expected a nonempty episode with one optional hash per PNG")
    png_bytes = 0
    size = None
    raw = bytearray()
    for i, (path, check) in enumerate(zip(paths, checks)):
        source = Path(path).read_bytes()
        if check is not None and hashlib.sha256(source).hexdigest() != check:
            raise ValueError(f"Source digest mismatch at frame {i}")
        png_bytes += len(source)
        with Image.open(BytesIO(source)) as image:
            if image.format != "PNG" or (size is not None and image.size != size):
                raise ValueError(f"Expected a fixed-resolution PNG at frame {i}")
            size = image.size
            raw.extend(image.convert("RGB").tobytes())
    encoder, decoder = commands(ffmpeg, *size)
    stream, encode_s = _run(encoder, raw)
    decoded, decode_s = _run(decoder, stream)
    if len(decoded) != len(raw):
        raise RuntimeError("Decoded byte count differs from the input")
    frame_bytes = size[0] * size[1] * 3
    for i in range(len(paths)):
        start = i * frame_bytes
        end = start + frame_bytes
        if decoded[start:end] != raw[start:end]:
            raise RuntimeError(f"RGB mismatch at frame {i}")
    return dict(frames=len(paths), verified_frames=len(paths), png_bytes=png_bytes,
                x264_bytes=len(stream), encode_s=round(encode_s, 6),
                decode_s=round(decode_s, 6))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("paths", nargs="+")
    args = parser.parse_args()
    print(json.dumps(summarize_x264(args.paths, ffmpeg=args.ffmpeg), indent=2))
