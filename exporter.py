"""Export extracted slide images to PNG, lossless PDF, and 16:9 PPTX."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Sequence

import img2pdf
from PIL import Image
from pptx import Presentation
from pptx.util import Inches


def format_timestamp(seconds: float) -> str:
    """Format seconds as HH:MM:SS."""
    total = max(0, int(round(seconds)))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def format_filename_ts(seconds: float) -> str:
    """Format seconds as 00h00m00s for safe filenames."""
    total = max(0, int(round(seconds)))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}h{m:02d}m{s:02d}s"


def export_pdf(image_paths: Sequence[Path], output_pdf: Path) -> Path:
    """Assemble slide images into a lossless PDF using img2pdf."""
    if not image_paths:
        raise ValueError("No slide images to export to PDF.")

    output_pdf.parent.mkdir(parents=True, exist_ok=True)
    # img2pdf supports PNG/JPEG directly without re-encoding image data
    # Convert only if an image has an alpha channel (RGBA)
    temp_rgb_paths: list[Path] = []
    sources: list[str] = []
    try:
        for p in image_paths:
            with Image.open(p) as im:
                if im.mode in ("RGBA", "LA", "P"):
                    rgb_path = p.with_suffix(".rgb_tmp.jpg")
                    im.convert("RGB").save(rgb_path, quality=95)
                    temp_rgb_paths.append(rgb_path)
                    sources.append(str(rgb_path))
                else:
                    sources.append(str(p))
        with open(output_pdf, "wb") as f:
            f.write(img2pdf.convert(sources))
    finally:
        for tmp in temp_rgb_paths:
            tmp.unlink(missing_ok=True)

    return output_pdf


def export_pptx(
    image_paths: Sequence[Path],
    output_pptx: Path,
    slide_notes: Sequence[str] | None = None,
) -> Path:
    """Assemble slide images into a 16:9 widescreen PowerPoint deck."""
    if not image_paths:
        raise ValueError("No slide images to export to PPTX.")

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank_layout = prs.slide_layouts[6]

    slide_w = prs.slide_width
    slide_h = prs.slide_height

    for idx, img_path in enumerate(image_paths):
        slide = prs.slides.add_slide(blank_layout)
        with Image.open(img_path) as im:
            iw, ih = im.size

        img_aspect = iw / ih
        slide_aspect = float(slide_w) / float(slide_h)
        if img_aspect >= slide_aspect:
            w = slide_w
            h = int(slide_w / img_aspect)
            left = 0
            top = int((slide_h - h) / 2)
        else:
            h = slide_h
            w = int(slide_h * img_aspect)
            top = 0
            left = int((slide_w - w) / 2)

        slide.shapes.add_picture(str(img_path), left, top, width=w, height=h)

        if slide_notes and idx < len(slide_notes) and slide_notes[idx]:
            notes_frame = slide.notes_slide.notes_text_frame
            notes_frame.text = slide_notes[idx]

    output_pptx.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(output_pptx))
    return output_pptx


def collect_slide_images(slides_dir: Path) -> list[Path]:
    """Collect PNG/JPG slide images in natural sorted order."""
    exts = {".png", ".jpg", ".jpeg", ".webp"}
    files = [p for p in slides_dir.iterdir() if p.is_file() and p.suffix.lower() in exts]
    return sorted(
        files,
        key=lambda p: [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", p.stem)],
    )


def repack_slides(
    slides_dir: Path,
    output_stem: Path,
    formats: Sequence[str] = ("pdf", "pptx"),
) -> dict[str, Path]:
    """Rebuild PDF and/or PPTX from a curated directory of slide images."""
    images = collect_slide_images(slides_dir)
    if not images:
        raise FileNotFoundError(f"No slide images found in {slides_dir}")

    outputs: dict[str, Path] = {}
    notes = [f"Source image: {p.name}" for p in images]
    if "pdf" in formats:
        outputs["pdf"] = export_pdf(images, Path(f"{output_stem}.pdf"))
    if "pptx" in formats:
        outputs["pptx"] = export_pptx(images, Path(f"{output_stem}.pptx"), slide_notes=notes)
    return outputs
