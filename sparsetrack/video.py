"""Access to movie files through ffmpeg: their keyframes (the default), or every k-th frame.

ffmpeg is the machine's own where there is one, else the one that comes with the ``imageio-ffmpeg`` package (a single
file, which the packaged app carries). That one has no ffprobe, so a movie can also be probed with ffmpeg alone
(``_probe_ffmpeg``): the same numbers, read from its ``showinfo`` filter."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np


def _find_ffmpeg() -> str:
    """The ffmpeg to use: the packaged app always its own, else the machine's, else the Python package's."""
    own = None
    try:
        import imageio_ffmpeg
        own = imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, RuntimeError):
        pass
    if getattr(sys, "frozen", False) and own:
        return own
    return shutil.which("ffmpeg") or own or "ffmpeg"


FFMPEG = _find_ffmpeg()
FFPROBE = None if getattr(sys, "frozen", False) else shutil.which("ffprobe")
# no console window flashing up for every call on Windows
QUIET = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}


@dataclass(frozen=True)
class MovieInfo:
    path: str
    width: int
    height: int
    n_frames: int
    fps: float
    keyframes: tuple[int, ...]  # source-frame index of every keyframe, ascending

    @property
    def keyframe_interval(self) -> int | None:
        gaps = np.diff(self.keyframes)
        if len(gaps) and np.all(gaps == gaps[0]):
            return int(gaps[0])
        return None


def keyframe_indices(timestamps: list[str], fps: float) -> tuple[int, ...]:
    """Convert ffprobe keyframe timestamps (seconds) to source-frame indices.

    Accepts raw ffprobe CSV lines, which can carry trailing separators ("0.857143,").
    """
    fields = [t.split(",")[0].strip() for t in timestamps]
    frames = [int(round(float(t) * fps)) for t in fields if t and t != "N/A"]
    if any(b <= a for a, b in zip(frames, frames[1:])):
        raise ValueError("keyframe timestamps are not strictly increasing")
    return tuple(frames)


def probe(path: str | Path) -> MovieInfo:
    path = str(path)
    if FFPROBE is None:
        return _probe_ffmpeg(path)
    stream = json.loads(subprocess.run(
        [FFPROBE, "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height,nb_frames,r_frame_rate", "-of", "json", path],
        capture_output=True, text=True, check=True).stdout)["streams"][0]
    num, den = stream["r_frame_rate"].split("/")
    fps = float(num) / float(den)
    stamps = subprocess.run(
        [FFPROBE, "-v", "error", "-select_streams", "v:0", "-skip_frame", "nokey",
         "-show_entries", "frame=best_effort_timestamp_time", "-of", "csv=p=0", path],
        capture_output=True, text=True, check=True).stdout.split()
    keyframes = keyframe_indices(stamps, fps)
    n_frames = int(stream.get("nb_frames") or 0) or (keyframes[-1] + 1)
    return MovieInfo(path, int(stream["width"]), int(stream["height"]), n_frames, fps, keyframes)


def count_frames(path: str | Path) -> int | None:
    """The number of frames in a movie's video stream (its packets counted by ffmpeg, nothing decoded)."""
    out = subprocess.run([FFMPEG, "-hide_banner", "-nostdin", "-i", str(path), "-map", "0:v:0", "-c", "copy",
                          "-f", "null", "-"], capture_output=True, encoding="utf-8", errors="replace", **QUIET).stderr
    found = re.findall(r"frame=\s*(\d+)", out)
    return int(found[-1]) if found and int(found[-1]) > 0 else None


def _probe_ffmpeg(path: str) -> MovieInfo:
    """``probe`` without ffprobe: every keyframe through ffmpeg's showinfo filter, which prints the stream's time base
    and frame rate, and each frame's time stamp (a whole number of time-base units) and size."""
    run = subprocess.run([FFMPEG, "-hide_banner", "-nostdin", "-skip_frame", "nokey", "-copyts", "-i", path,
                          "-map", "0:v:0", "-vf", "showinfo", "-fps_mode", "passthrough", "-f", "null", "-"],
                         capture_output=True, encoding="utf-8", errors="replace", **QUIET)
    head = re.search(r"config in time_base: (\d+)/(\d+), frame_rate: (\d+)/(\d+)", run.stderr)
    frames = re.findall(r"\] n:\s*\d+ pts:\s*(-?\d+|NOPTS) .*? s:(\d+)x(\d+) ", run.stderr)
    if head is None or not frames:
        last = next((x.strip() for x in reversed(run.stderr.splitlines()) if x.strip()), "no video in it")
        raise RuntimeError(f"this movie could not be read: {last}")
    tb, fps = int(head[1]) / int(head[2]), int(head[3]) / int(head[4])
    keyframes = keyframe_indices([repr(int(pts) * tb) for pts, _, _ in frames if pts != "NOPTS"], fps)
    n_frames = count_frames(path) or (keyframes[-1] + 1)
    return MovieInfo(path, int(frames[0][1]), int(frames[0][2]), n_frames, fps, keyframes)


def iter_keyframes(info: MovieInfo, crop: tuple[int, int, int, int] | None = None
                   ) -> Iterator[tuple[int, np.ndarray]]:
    """Yield (source_frame, grey uint8 image) for every keyframe, in order.

    ``crop`` is (x, y, width, height) in source pixels.
    """
    width, height = info.width, info.height
    filters: list[str] = []
    if crop is not None:
        x, y, width, height = crop
        filters = ["-vf", f"crop={width}:{height}:{x}:{y}"]
    cmd = [FFMPEG, "-v", "error", "-skip_frame", "nokey", "-i", info.path, *filters,
           "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "gray", "-"]
    size = width * height
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, **QUIET)
    decoded = 0
    try:
        for frame in info.keyframes:
            buf = proc.stdout.read(size)
            if len(buf) < size:
                break
            decoded += 1
            yield frame, np.frombuffer(buf, np.uint8).reshape(height, width)
    finally:
        proc.kill()
        proc.wait()
    if decoded != len(info.keyframes):
        raise RuntimeError(f"decoded {decoded} of {len(info.keyframes)} keyframes from {info.path}")


def iter_frames(info: MovieInfo, every: int = 1, crop: tuple[int, int, int, int] | None = None
                ) -> Iterator[tuple[int, np.ndarray]]:
    """Yield (source_frame, grey uint8 image) for every ``every``-th frame (0, every, 2 * every, ...), in order:
    decoded in full, not only the keyframes (in an x264 movie the other frames are predicted from the keyframes,
    with the encoder's quantisation; how much they add is for the movie to say)."""
    every = max(1, int(every))
    width, height = info.width, info.height
    vf = []
    if crop is not None:
        x, y, width, height = crop
        vf.append(f"crop={width}:{height}:{x}:{y}")
    if every > 1:
        vf.insert(0, f"select=not(mod(n\\,{every}))")
    cmd = [FFMPEG, "-v", "error", "-i", info.path, *(["-vf", ",".join(vf)] if vf else []),
           "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "gray", "-"]
    size = width * height
    expected = -(-info.n_frames // every)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, **QUIET)
    decoded = 0
    try:
        while decoded < expected:
            buf = proc.stdout.read(size)
            if len(buf) < size:
                break
            yield decoded * every, np.frombuffer(buf, np.uint8).reshape(height, width)
            decoded += 1
    finally:
        proc.kill()
        proc.wait()
    if decoded < expected - 1:  # the container's frame count can be one off its stream's
        raise RuntimeError(f"decoded {decoded} of {expected} frames from {info.path}")
