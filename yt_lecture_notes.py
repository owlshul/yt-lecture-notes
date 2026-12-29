#!/usr/bin/env python3
"""Standalone CLI & TUI tool to extract clean PDF/PPTX notes from lecture videos."""

from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path
from typing import Sequence

from rich.console import Console

from detector import detect_slides
from exporter import export_pdf, export_pptx, format_timestamp, repack_slides
from extractor import extract_all_slides
from tui import make_progress, print_summary_table, run_tui

URL_RE = re.compile(r"^https?://", re.IGNORECASE)


def download_youtube_video(url: str, output_dir: Path, console: Console) -> Path:
    """Download a YouTube lecture video (up to 1080p) using yt-dlp."""
    import yt_dlp

    output_dir.mkdir(parents=True, exist_ok=True)
    out_tmpl = str(output_dir / "%(title)s.%(ext)s")
    ydl_opts = {
        "format": "bv*[height<=1080][ext=mp4]+ba[ext=m4a]/bv*[height<=1080]+ba/b[height<=1080]/best",
        "merge_output_format": "mp4",
        "outtmpl": out_tmpl,
        "noplaylist": True,
        "quiet": False,
    }
    console.print(f"[cyan]Downloading YouTube lecture via yt-dlp...[/cyan] {url}")
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        filename = Path(ydl.prepare_filename(info))
        if filename.with_suffix(".mp4").exists():
            filename = filename.with_suffix(".mp4")
        return filename


def run_pipeline(
    *,
    source: str,
    output_dir: Path | None = None,
    formats: Sequence[str] = ("pdf", "pptx"),
    composite_mode: str = "auto",
    sample_fps: float = 1.0,
    max_body_ratio: float = 0.10,
    min_slide_sec: float = 5.0,
    ink_loss_threshold: float = 0.45,
    console: Console | None = None,
) -> dict[str, object]:
    """Execute Pass 1 (detect), Pass 2 (extract/composite), and Pass 3 (export)."""
    console = console or Console()
    t_total_start = time.perf_counter()

    if URL_RE.match(source):
        target_dir = output_dir or (Path.home() / "Downloads" / "Video")
        video_path = download_youtube_video(source, target_dir, console)
    else:
        video_path = Path(source).expanduser().resolve()
        if not video_path.exists():
            raise FileNotFoundError(f"Video not found: {video_path}")
        target_dir = output_dir or video_path.parent

    target_dir.mkdir(parents=True, exist_ok=True)
    stem = video_path.stem
    slides_dir = target_dir / f"{stem}_slides"

    timings: dict[str, float] = {}

    with make_progress(console) as progress:
        scan_task = progress.add_task("Scanning timeline & separating foreground...", total=100)

        def _on_scan(curr_t: float, dur: float, n_slides: int) -> None:
            pct = min(100.0, (curr_t / max(1e-6, dur)) * 100.0)
            progress.update(
                scan_task,
                completed=pct,
                description=f"Scanning timeline ({n_slides} slides found)...",
            )

        t0 = time.perf_counter()
        info, segments = detect_slides(
            video_path,
            sample_fps=sample_fps,
            max_body_ratio=max_body_ratio,
            min_slide_sec=min_slide_sec,
            ink_loss_threshold=ink_loss_threshold,
            progress_cb=_on_scan,
        )
        progress.update(scan_task, completed=100)
        timings["scan"] = time.perf_counter() - t0

        if not segments:
            console.print("[yellow]No completed slides were detected in this video.[/yellow]")
            return {"slides": [], "outputs": {}, "timings": timings}

        ext_task = progress.add_task("Extracting & compositing final slides...", total=len(segments))

        def _on_extract(done: int, total: int) -> None:
            progress.update(ext_task, completed=done, total=total)

        t1 = time.perf_counter()
        extracted = extract_all_slides(
            video_path,
            info,
            segments,
            slides_dir,
            composite_mode=composite_mode,
            max_body_ratio=max_body_ratio,
            progress_cb=_on_extract,
        )
        timings["extract"] = time.perf_counter() - t1

        exp_task = progress.add_task("Exporting PDF / PPTX...", total=len(formats))
        t2 = time.perf_counter()
        image_paths = [e.image_path for e in extracted]
        notes = [
            f"Slide {i + 1} | Captured at {format_timestamp(e.segment.best_time)} "
            f"(Segment {format_timestamp(e.segment.start_time)} - {format_timestamp(e.segment.end_time)})"
            for i, e in enumerate(extracted)
        ]

        outputs: dict[str, Path] = {}
        out_stem = target_dir / stem
        if "pdf" in formats:
            outputs["pdf"] = export_pdf(image_paths, Path(f"{out_stem}.pdf"))
            progress.advance(exp_task)
        if "pptx" in formats:
            outputs["pptx"] = export_pptx(image_paths, Path(f"{out_stem}.pptx"), slide_notes=notes)
            progress.advance(exp_task)
        timings["export"] = time.perf_counter() - t2

    timings["total"] = time.perf_counter() - t_total_start
    composited_count = sum(1 for e in extracted if e.composited)

    print_summary_table(
        console,
        video_name=video_path.name,
        duration_str=format_timestamp(info.duration),
        slide_count=len(extracted),
        composited_count=composited_count,
        outputs=outputs,
        slides_dir=slides_dir,
        timings=timings,
    )
    return {
        "slides": extracted,
        "outputs": outputs,
        "slides_dir": slides_dir,
        "timings": timings,
    }


def _repack_cli(slides_dir: Path, formats: Sequence[str], console: Console) -> None:
    if not slides_dir.exists():
        console.print(f"[red]Slides folder not found:[/red] {slides_dir}")
        return
    base_name = slides_dir.name[:-7] if slides_dir.name.endswith("_slides") else slides_dir.name
    out_stem = slides_dir.parent / base_name
    outputs = repack_slides(slides_dir, out_stem, formats=formats)
    for fmt, p in outputs.items():
        console.print(f"[green]Rebuilt {fmt.upper()}:[/green] {p}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lecture-notes",
        description="Extract completed lecture board/slide screenshots to PDF & PPTX. Run with no args for TUI.",
    )
    parser.add_argument(
        "source",
        nargs="?",
        default=None,
        help="Local video path or YouTube URL. Omit to launch interactive TUI.",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory (defaults to alongside the video file).",
    )
    parser.add_argument(
        "--formats",
        nargs="+",
        choices=["pdf", "pptx"],
        default=["pdf", "pptx"],
        help="Output formats to generate (default: pdf pptx).",
    )
    parser.add_argument(
        "--composite",
        choices=["auto", "always", "never"],
        default="auto",
        help="Teacher erasure compositing mode (default: auto).",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=1.0,
        help="Timeline scan rate in frames/sec (default: 1.0).",
    )
    parser.add_argument(
        "--max-body",
        type=float,
        default=0.10,
        help="Preferred max teacher body area ratio, e.g. 0.10 = 90%% out of frame (default: 0.10).",
    )
    parser.add_argument(
        "--min-slide-sec",
        type=float,
        default=5.0,
        help="Minimum slide duration in seconds (default: 5.0).",
    )
    parser.add_argument(
        "--ink-loss",
        type=float,
        default=0.45,
        help="Fraction of static board ink lost outside teacher mask to trigger a new slide (default: 0.45).",
    )
    parser.add_argument(
        "--repack",
        type=Path,
        default=None,
        help="Rebuild PDF/PPTX from an existing *_slides folder after manual cleanup.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    console = Console()

    if args.repack is not None:
        _repack_cli(args.repack.expanduser().resolve(), args.formats, console)
        return 0

    if args.source is None:
        return run_tui(run_pipeline, _repack_cli)

    run_pipeline(
        source=args.source,
        output_dir=args.output_dir.expanduser().resolve() if args.output_dir else None,
        formats=args.formats,
        composite_mode=args.composite,
        sample_fps=args.fps,
        max_body_ratio=args.max_body,
        min_slide_sec=args.min_slide_sec,
        ink_loss_threshold=args.ink_loss,
        console=console,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
