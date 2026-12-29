"""Timeline scanning, person-vs-board separation, and slide boundary detection."""

from __future__ import annotations

import os
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2
import mediapipe as mp
import numpy as np


@dataclass
class VideoInfo:
    width: int
    height: int
    duration: float
    fps: float


@dataclass
class FrameRecord:
    timestamp: float
    body_ratio: float
    clean_ink_count: int
    occluded_ink_ratio: float


@dataclass
class SlideSegment:
    index: int
    start_time: float
    end_time: float
    best_time: float
    best_body_ratio: float
    peak_ink_ratio: float
    candidate_times: list[float] = field(default_factory=list)


def probe_video(video_path: Path) -> VideoInfo:
    """Read video resolution, FPS, and duration using `ffmpeg -i`."""
    proc = subprocess.run(
        ["ffmpeg", "-hide_banner", "-i", str(video_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    stderr = proc.stderr

    dur_match = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", stderr)
    if not dur_match:
        raise RuntimeError(f"Could not read video duration from {video_path}")
    h, m, s = int(dur_match.group(1)), int(dur_match.group(2)), float(dur_match.group(3))
    duration = h * 3600 + m * 60 + s

    vid_match = re.search(r"Video:.*?,\s*(\d{3,5})x(\d{3,5})\b", stderr)
    if not vid_match:
        raise RuntimeError(f"Could not read video dimensions from {video_path}")
    width, height = int(vid_match.group(1)), int(vid_match.group(2))

    fps_match = re.search(r"(\d+(?:\.\d+)?)\s*fps\b", stderr)
    fps = float(fps_match.group(1)) if fps_match else 25.0

    return VideoInfo(width=width, height=height, duration=duration, fps=fps)


class PersonSegmenter:
    """Lightweight human-body segmenter using MediaPipe SelfieSegmentation."""

    def __init__(self, threshold: float = 0.28, dilate_px: int = 23) -> None:
        self.threshold = threshold
        self._dilate_kernel = np.ones((dilate_px, dilate_px), dtype=np.uint8)
        self._seg = mp.solutions.selfie_segmentation.SelfieSegmentation(model_selection=1)

    def __enter__(self) -> "PersonSegmenter":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def close(self) -> None:
        if self._seg is not None:
            self._seg.close()
            self._seg = None

    def segment(self, rgb_frame: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        """Return `(raw_person_mask, dilated_person_mask, body_ratio)` for an RGB frame."""
        res = self._seg.process(rgb_frame)
        raw_mask = (res.segmentation_mask > self.threshold).astype(np.uint8)
        dilated = cv2.dilate(raw_mask, self._dilate_kernel, iterations=1)
        body_ratio = float(raw_mask.mean())
        return raw_mask.astype(bool), dilated.astype(bool), body_ratio


def compute_board_ink_mask(gray: np.ndarray, roi_slice: slice) -> np.ndarray:
    """Extract high-frequency ink/text/diagram strokes without slow lighting gradients."""
    blurred = cv2.GaussianBlur(gray, (25, 25), 0)
    local_contrast = cv2.absdiff(gray, blurred)
    ink = local_contrast > 14
    # Ignore top/bottom toolbar margins during transition scoring
    masked = np.zeros_like(ink, dtype=bool)
    masked[roi_slice, :] = ink[roi_slice, :]
    return masked


def _pick_candidates(
    records: list[FrameRecord],
    max_body_ratio: float,
    num_composite_frames: int = 9,
) -> tuple[float, float, list[float]]:
    """Pick the best timestamp and diverse tail timestamps for compositing."""
    if not records:
        return 0.0, 1.0, []

    peak_ink = max(r.clean_ink_count for r in records)
    ink_cutoff = int(peak_ink * 0.92)
    completed = [r for r in records if r.clean_ink_count >= ink_cutoff]
    if not completed:
        completed = records[-min(len(records), 10) :]

    # Primary choice: frames where teacher is >= (1 - max_body_ratio) out of frame
    clean_enough = [r for r in completed if r.body_ratio <= max_body_ratio]
    if clean_enough:
        best = min(
            clean_enough,
            key=lambda r: (round(r.occluded_ink_ratio, 3), round(r.body_ratio, 3), -r.timestamp),
        )
    else:
        best = min(
            completed,
            key=lambda r: (round(r.occluded_ink_ratio, 3), round(r.body_ratio, 3), -r.timestamp),
        )

    # Pick evenly spaced frames across the completed window (always including best & last)
    if len(completed) <= num_composite_frames:
        cand_times = [r.timestamp for r in completed]
    else:
        indices = np.linspace(0, len(completed) - 1, num_composite_frames, dtype=int)
        cand_times = sorted({completed[i].timestamp for i in indices} | {best.timestamp, completed[-1].timestamp})

    return best.timestamp, best.body_ratio, cand_times


def detect_slides(
    video_path: Path,
    *,
    sample_fps: float = 1.0,
    analysis_width: int = 640,
    max_body_ratio: float = 0.10,
    min_slide_sec: float = 5.0,
    min_ink_density: float = 0.0015,
    ink_loss_threshold: float = 0.45,
    progress_cb: Callable[[float, float, int], None] | None = None,
) -> tuple[VideoInfo, list[SlideSegment]]:
    """Stream video via ffmpeg and detect completed slide segments."""
    info = probe_video(video_path)
    analysis_height = int(round(info.height * (analysis_width / info.width)))
    analysis_height += analysis_height % 2  # ensure even height for ffmpeg

    roi_top = int(analysis_height * 0.06)
    roi_bottom = int(analysis_height * 0.93)
    roi_slice = slice(roi_top, roi_bottom)
    roi_area = max(1, (roi_bottom - roi_top) * analysis_width)
    min_ink_pixels = max(80, int(roi_area * min_ink_density))

    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(video_path),
        "-vf",
        f"fps={sample_fps},scale={analysis_width}:{analysis_height}",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "pipe:1",
    ]

    frame_bytes = analysis_width * analysis_height * 3
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    segments: list[SlideSegment] = []
    slide_start = 0.0
    records: list[FrameRecord] = []

    clean_ink: np.ndarray | None = None
    clean_gray: np.ndarray | None = None
    prev_curr_ink: np.ndarray | None = None
    prev_unoccluded: np.ndarray | None = None
    pending_reset_count = 0
    pending_reset_time = 0.0

    frame_idx = 0
    step_sec = 1.0 / sample_fps

    try:
        with PersonSegmenter() as segmenter:
            assert proc.stdout is not None
            while True:
                buf = proc.stdout.read(frame_bytes)
                if len(buf) < frame_bytes:
                    break

                t = frame_idx * step_sec
                frame_idx += 1

                rgb = np.frombuffer(buf, dtype=np.uint8).reshape((analysis_height, analysis_width, 3))
                gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
                curr_ink = compute_board_ink_mask(gray, roi_slice)
                _, person_dilated, body_ratio = segmenter.segment(rgb)

                unoccluded = ~person_dilated
                if clean_ink is None:
                    clean_ink = np.zeros_like(curr_ink, dtype=bool)
                    clean_gray = gray.copy()
                    prev_curr_ink = curr_ink.copy()
                    prev_unoccluded = unoccluded.copy()
                    slide_start = t
                    records = []
                    if progress_cb is not None:
                        progress_cb(min(t, info.duration), info.duration, len(segments))
                    continue

                # Check if static board content abruptly changed outside the teacher's body
                unocc_frac = float(unoccluded[roi_slice, :].mean())
                visible_prev_ink = clean_ink & unoccluded
                prev_visible_count = int(visible_prev_ink.sum())
                lost_ink_count = int((visible_prev_ink & ~curr_ink).sum())
                lost_ratio = lost_ink_count / max(prev_visible_count, min_ink_pixels)

                # Also detect slide-background switches (e.g. PPT slide -> PPT slide)
                unocc_roi = unoccluded[roi_slice, :]
                if unocc_roi.any():
                    luma_diff = float(
                        np.abs(
                            clean_gray[roi_slice, :][unocc_roi].astype(np.int16)
                            - gray[roi_slice, :][unocc_roi].astype(np.int16)
                        ).mean()
                    )
                else:
                    luma_diff = 0.0

                union_ink = int((visible_prev_ink | (curr_ink & unoccluded)).sum())
                inter_ink = int((visible_prev_ink & curr_ink).sum())
                ink_iou = inter_ink / max(1, union_ink)

                is_reset = unocc_frac >= 0.45 and (
                    (prev_visible_count >= min_ink_pixels and lost_ratio >= ink_loss_threshold)
                    or (luma_diff >= 22.0 and ink_iou < 0.35 and prev_visible_count >= min_ink_pixels // 2)
                )

                if is_reset and (t - slide_start) >= min_slide_sec:
                    if pending_reset_count == 0:
                        pending_reset_time = max(slide_start, t - step_sec)
                    pending_reset_count += 1
                else:
                    pending_reset_count = 0
                    # Only bake ink that persisted across >=2 consecutive unoccluded frames
                    # so moving hands/sleeves never enter clean_ink
                    assert prev_curr_ink is not None and prev_unoccluded is not None
                    both_unocc = unoccluded & prev_unoccluded
                    stable_curr = curr_ink & prev_curr_ink
                    clean_ink[both_unocc] = stable_curr[both_unocc]
                    clean_gray[both_unocc] = gray[both_unocc]

                    clean_ink_count = int(clean_ink.sum())
                    occluded_ink = int((clean_ink & person_dilated).sum())
                    occluded_ratio = occluded_ink / max(1, clean_ink_count)
                    records.append(
                        FrameRecord(
                            timestamp=t,
                            body_ratio=body_ratio,
                            clean_ink_count=clean_ink_count,
                            occluded_ink_ratio=occluded_ratio,
                        )
                    )

                prev_curr_ink = curr_ink
                prev_unoccluded = unoccluded

                # Confirm slide boundary after 3 consecutive reset frames (avoids brief flashes/arm waves)
                if pending_reset_count >= 3:
                    peak_ink = max((r.clean_ink_count for r in records), default=0)
                    if peak_ink >= min_ink_pixels and records:
                        best_t, best_body, cands = _pick_candidates(records, max_body_ratio)
                        segments.append(
                            SlideSegment(
                                index=len(segments) + 1,
                                start_time=slide_start,
                                end_time=pending_reset_time,
                                best_time=best_t,
                                best_body_ratio=best_body,
                                peak_ink_ratio=peak_ink / roi_area,
                                candidate_times=cands,
                            )
                        )
                    # Start tracking new slide from current frame
                    clean_ink = np.zeros_like(curr_ink, dtype=bool)
                    clean_gray = gray.copy()
                    slide_start = t
                    pending_reset_count = 0
                    records = []

                if progress_cb is not None:
                    progress_cb(min(t, info.duration), info.duration, len(segments))

    finally:
        if proc.stdout:
            proc.stdout.close()
        if proc.stderr:
            proc.stderr.close()
        proc.wait()

    # Final open slide at EOF
    if records:
        peak_ink = max(r.clean_ink_count for r in records)
        if peak_ink >= min_ink_pixels and (info.duration - slide_start) >= min_slide_sec:
            best_t, best_body, cands = _pick_candidates(records, max_body_ratio)
            segments.append(
                SlideSegment(
                    index=len(segments) + 1,
                    start_time=slide_start,
                    end_time=info.duration,
                    best_time=best_t,
                    best_body_ratio=best_body,
                    peak_ink_ratio=peak_ink / roi_area,
                    candidate_times=cands,
                )
            )

    return info, segments
