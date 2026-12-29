"""Automated tests for yt-lecture-notes (synthetic slides, compositing, PDF/PPTX, CLI)."""

from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import pikepdf
from pptx import Presentation

from detector import detect_slides
from exporter import repack_slides
from extractor import extract_all_slides
from yt_lecture_notes import main as cli_main


def _make_synthetic_lecture(video_path: Path) -> None:
    """Create a 24-second synthetic smartboard lecture with 3 slides at 10 fps."""
    w, h, fps = 640, 360, 10
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{w}x{h}",
        "-r",
        str(fps),
        "-i",
        "pipe:0",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        str(video_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None

    bg = np.full((h, w, 3), (45, 48, 42), dtype=np.uint8)

    for sec in range(24):
        for _ in range(fps):
            frame = bg.copy()
            if sec < 8:
                # Slide 1: progressive writing, completed by sec 4
                cv2.putText(frame, "SLIDE 1: MUGHAL EMPIRE", (50, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 230, 80), 2)
                if sec >= 2:
                    cv2.putText(frame, "1. Land Revenue System", (60, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (240, 240, 240), 2)
                if sec >= 4:
                    cv2.putText(frame, "2. Jagirdari & Mansabdari", (60, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (240, 240, 240), 2)
            elif sec < 16:
                # Slide 2: completely different layout
                cv2.putText(frame, "SLIDE 2: BHAKTI MOVEMENT", (50, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (120, 220, 255), 2)
                cv2.rectangle(frame, (60, 120), (340, 240), (255, 255, 255), 2)
                if sec >= 11:
                    cv2.putText(frame, "Kabir & Nanak", (90, 185), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 200, 120), 2)
            else:
                # Slide 3: final slide
                cv2.putText(frame, "SLIDE 3: VIJAYANAGARA", (50, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (180, 255, 160), 2)
                cv2.putText(frame, "Krishnadevaraya (1509-29)", (60, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (240, 240, 240), 2)

            proc.stdin.write(frame.tobytes())

    proc.stdin.close()
    proc.wait()
    if proc.returncode != 0:
        raise RuntimeError("Failed to synthesize test video with ffmpeg")


class LectureNotesTests(unittest.TestCase):
    def test_synthetic_end_to_end_and_repack(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            vid = root / "003. sample_lecture.mp4"
            _make_synthetic_lecture(vid)

            rc = cli_main([str(vid), "-o", str(root), "--fps", "1.0"])
            self.assertEqual(rc, 0)

            pdf_path = root / "003. sample_lecture.pdf"
            pptx_path = root / "003. sample_lecture.pptx"
            slides_dir = root / "003. sample_lecture_slides"

            self.assertTrue(pdf_path.exists())
            self.assertTrue(pptx_path.exists())
            self.assertTrue(slides_dir.exists())

            with pikepdf.Pdf.open(str(pdf_path)) as pdf:
                self.assertEqual(len(pdf.pages), 3)

            prs = Presentation(str(pptx_path))
            self.assertEqual(len(prs.slides), 3)

            # Test --repack after deleting 1 slide
            pngs = sorted(slides_dir.glob("slide_*.png"))
            self.assertEqual(len(pngs), 3)
            pngs[1].unlink()

            repacked = repack_slides(slides_dir, root / "repacked", formats=("pdf", "pptx"))
            with pikepdf.Pdf.open(str(repacked["pdf"])) as pdf2:
                self.assertEqual(len(pdf2.pages), 2)
            self.assertEqual(len(Presentation(str(repacked["pptx"])).slides), 2)


if __name__ == "__main__":
    unittest.main()
