"""High-resolution frame extraction, teacher-erasure compositing, and deduplication."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from detector import PersonSegmenter, SlideSegment, VideoInfo
from exporter import format_filename_ts


@dataclass
class ExtractedSlide:
    segment: SlideSegment
    image_path: Path
    composited: bool


def extract_frame_at(video_path: Path, timestamp: float, info: VideoInfo) -> np.ndarray | None:
    """Seek and extract one full-resolution RGB frame using ffmpeg."""
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-ss",
        f"{max(0.0, timestamp):.3f}",
        "-i",
        str(video_path),
        "-frames:v",
        "1",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=False)
    expected = info.width * info.height * 3
    if len(proc.stdout) < expected:
        return None
    return np.frombuffer(proc.stdout[:expected], dtype=np.uint8).reshape(
        (info.height, info.width, 3)
    ).copy()


def composite_without_teacher(
    frames: list[np.ndarray],
    segmenter: PersonSegmenter,
) -> tuple[np.ndarray, bool]:
    """Reconstruct a clean board image by filling occluded regions from other tail frames.

    Returns `(image_rgb, used_composite)`. Falls back to the single cleanest frame if
    compositing would leave a partial torso/head artifact (`remaining_occluded >= 0.03`).
    """
    if len(frames) == 1:
        return frames[0], False

    masks: list[np.ndarray] = []
    ratios: list[float] = []
    for frame in frames:
        _, dilated, ratio = segmenter.segment(frame)
        masks.append(dilated)
        ratios.append(ratio)

    # Pick the frame with least teacher coverage as base (prefer later frame on ties)
    base_idx = min(range(len(frames)), key=lambda i: (round(ratios[i], 3), -i))
    result = frames[base_idx].copy()
    occluded = masks[base_idx].copy()

    # Fill occluded pixels from the most recent unoccluded frame first so late notes stay intact
    for idx in range(len(frames) - 1, -1, -1):
        if idx == base_idx or not occluded.any():
            continue
        usable = occluded & (~masks[idx])
        if usable.any():
            result[usable] = frames[idx][usable]
            occluded &= ~usable

    remaining_occ = float(occluded.mean())
    if remaining_occ < 0.03 and ratios[base_idx] > 0.05:
        return result, True
    return frames[base_idx], False


def is_near_duplicate(prev_rgb: np.ndarray, curr_rgb: np.ndarray, threshold: float = 0.965) -> bool:
    """Detect if two final slides are visually identical (e.g. accidental micro-reset)."""
    a = cv2.cvtColor(cv2.resize(prev_rgb, (320, 180)), cv2.COLOR_RGB2GRAY)
    b = cv2.cvtColor(cv2.resize(curr_rgb, (320, 180)), cv2.COLOR_RGB2GRAY)

    # Ignore top/bottom 6% bars (clock/toolbar)
    h = a.shape[0]
    a_roi = a[int(h * 0.06) : int(h * 0.93), :]
    b_roi = b[int(h * 0.06) : int(h * 0.93), :]

    a_blur = cv2.GaussianBlur(a_roi, (25, 25), 0)
    b_blur = cv2.GaussianBlur(b_roi, (25, 25), 0)
    ink_a = cv2.absdiff(a_roi, a_blur) > 14
    ink_b = cv2.absdiff(b_roi, b_blur) > 14

    union = int((ink_a | ink_b).sum())
    if union == 0:
        return True
    iou = int((ink_a & ink_b).sum()) / union
    luma_sim = 1.0 - float(np.abs(a_roi.astype(np.float32) - b_roi.astype(np.float32)).mean()) / 255.0
    return iou >= threshold and luma_sim >= 0.985


def extract_all_slides(
    video_path: Path,
    info: VideoInfo,
    segments: list[SlideSegment],
    slides_dir: Path,
    *,
    composite_mode: str = "auto",
    max_body_ratio: float = 0.10,
    progress_cb: Callable[[int, int], None] | None = None,
) -> list[ExtractedSlide]:
    """Extract full-res slide images, optionally compositing out the teacher, and deduplicate."""
    slides_dir.mkdir(parents=True, exist_ok=True)
    # Remove old extracted slides in this folder if re-running cleanly
    for old in slides_dir.glob("slide_*.png"):
        old.unlink()

    extracted: list[ExtractedSlide] = []
    prev_rgb: np.ndarray | None = None

    dilate_px = max(25, int(info.width * 0.035))
    with PersonSegmenter(threshold=0.22, dilate_px=dilate_px) as segmenter:
        total = len(segments)
        for idx, seg in enumerate(segments, start=1):
            should_composite = (
                composite_mode == "always"
                or (composite_mode == "auto" and seg.best_body_ratio > max_body_ratio and len(seg.candidate_times) > 1)
            )

            used_composite = False
            final_rgb: np.ndarray | None = None

            if should_composite:
                cand_frames = [
                    f for t in seg.candidate_times if (f := extract_frame_at(video_path, t, info)) is not None
                ]
                if cand_frames:
                    final_rgb, used_composite = composite_without_teacher(cand_frames, segmenter)
            if final_rgb is None:
                final_rgb = extract_frame_at(video_path, seg.best_time, info)

            if final_rgb is not None:
                if prev_rgb is not None and is_near_duplicate(prev_rgb, final_rgb):
                    # Keep the newer (more complete) version by replacing previous file
                    if extracted:
                        out_path = extracted[-1].image_path
                        cv2.imwrite(str(out_path), cv2.cvtColor(final_rgb, cv2.COLOR_RGB2BGR))
                        extracted[-1] = ExtractedSlide(
                            segment=seg, image_path=out_path, composited=used_composite
                        )
                        prev_rgb = final_rgb
                else:
                    slide_num = len(extracted) + 1
                    ts_tag = format_filename_ts(seg.best_time)
                    out_path = slides_dir / f"slide_{slide_num:03d}_{ts_tag}.png"
                    cv2.imwrite(str(out_path), cv2.cvtColor(final_rgb, cv2.COLOR_RGB2BGR))
                    extracted.append(
                        ExtractedSlide(segment=seg, image_path=out_path, composited=used_composite)
                    )
                    prev_rgb = final_rgb

            if progress_cb is not None:
                progress_cb(idx, total)

    return extracted
