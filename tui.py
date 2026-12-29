"""Interactive Terminal UI (TUI) for standalone lecture slide extraction."""

from __future__ import annotations

from pathlib import Path

import questionary
from rich.console import Console
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
)
from rich.table import Table

VIDEO_EXTS = {".mkv", ".mp4", ".mov", ".webm", ".m4v", ".avi"}
DEFAULT_VIDEO_DIR = Path.home() / "Downloads" / "Video"


def find_recent_videos(search_dir: Path = DEFAULT_VIDEO_DIR, limit: int = 20) -> list[Path]:
    """Return recent video files from `~/Downloads/Video` sorted newest first."""
    if not search_dir.exists():
        return []
    vids = [p for p in search_dir.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTS]
    return sorted(vids, key=lambda p: p.stat().st_mtime, reverse=True)[:limit]


def find_slide_dirs(search_dir: Path = DEFAULT_VIDEO_DIR) -> list[Path]:
    """Return `*_slides` folders for quick `--repack`."""
    if not search_dir.exists():
        return []
    dirs = [p for p in search_dir.iterdir() if p.is_dir() and p.name.endswith("_slides")]
    return sorted(dirs, key=lambda p: p.stat().st_mtime, reverse=True)


def run_tui(run_pipeline_fn, repack_fn) -> int:
    """Launch the interactive TUI workflow."""
    console = Console()
    console.print(
        Panel.fit(
            "[bold cyan]yt-lecture-notes[/bold cyan]\n"
            "[dim]Extract final lecture slides to PDF & PPTX with teacher-body separation[/dim]",
            border_style="cyan",
        )
    )

    while True:
        action = questionary.select(
            "What would you like to do?",
            choices=[
                "Pick a lecture video from ~/Downloads/Video",
                "Enter a local video file path",
                "Download & process a YouTube lecture URL",
                "Repack an existing *_slides folder into PDF / PPTX",
                "Exit",
            ],
        ).ask()

        if action is None or action == "Exit":
            return 0

        if action == "Repack an existing *_slides folder into PDF / PPTX":
            slide_dirs = find_slide_dirs()
            if slide_dirs:
                choices = [str(d) for d in slide_dirs] + ["Enter custom folder path..."]
                picked = questionary.select("Select a slides folder:", choices=choices).ask()
                if picked is None:
                    continue
                if picked == "Enter custom folder path...":
                    picked = questionary.path("Slides folder path:", only_directories=True).ask()
            else:
                picked = questionary.path("Slides folder path:", only_directories=True).ask()

            if not picked:
                continue
            slides_dir = Path(picked).expanduser().resolve()
            fmt_choice = questionary.select(
                "Output format:",
                choices=["PDF + PPTX", "PDF only", "PPTX only"],
            ).ask()
            if fmt_choice is None:
                continue
            formats = _parse_fmt_choice(fmt_choice)
            repack_fn(slides_dir, formats, console)
            continue

        source: str | None = None
        default_out_dir: Path = DEFAULT_VIDEO_DIR

        if action == "Pick a lecture video from ~/Downloads/Video":
            videos = find_recent_videos()
            if not videos:
                console.print("[yellow]No video files found in ~/Downloads/Video.[/yellow]")
                continue
            picked = questionary.select(
                "Select a lecture video:",
                choices=[f"{v.name}" for v in videos] + ["Back"],
            ).ask()
            if picked is None or picked == "Back":
                continue
            chosen = next(v for v in videos if v.name == picked)
            source = str(chosen)
            default_out_dir = chosen.parent

        elif action == "Enter a local video file path":
            raw_path = questionary.path("Path to lecture video:").ask()
            if not raw_path:
                continue
            p = Path(raw_path.strip().strip("'\"")).expanduser().resolve()
            if not p.exists():
                console.print(f"[red]File not found:[/red] {p}")
                continue
            source = str(p)
            default_out_dir = p.parent

        elif action == "Download & process a YouTube lecture URL":
            url = questionary.text("Paste YouTube URL:").ask()
            if not url or not url.strip():
                continue
            source = url.strip()
            default_out_dir = DEFAULT_VIDEO_DIR

        assert source is not None

        fmt_choice = questionary.select(
            "Output format:",
            choices=["PDF + PPTX", "PDF only", "PPTX only"],
        ).ask()
        if fmt_choice is None:
            continue
        formats = _parse_fmt_choice(fmt_choice)

        comp_choice = questionary.select(
            "Teacher body handling:",
            choices=[
                "auto — Prefer >=90% out of frame; erase teacher via composite if needed (Recommended)",
                "never — Pure single-frame screenshots only (no compositing)",
                "always — Always composite tail frames to erase teacher",
            ],
        ).ask()
        if comp_choice is None:
            continue
        composite_mode = comp_choice.split(" ", 1)[0]

        out_dir_str = questionary.text(
            "Output folder (default alongside video):",
            default=str(default_out_dir),
        ).ask()
        if out_dir_str is None:
            continue
        out_dir = Path(out_dir_str.strip().strip("'\"")).expanduser().resolve()

        sample_fps_str = questionary.text(
            "Timeline scan rate in FPS (1.0 is fast & accurate for 3h+ lectures):",
            default="1.0",
        ).ask()
        if sample_fps_str is None:
            continue
        try:
            sample_fps = max(0.25, float(sample_fps_str))
        except ValueError:
            sample_fps = 1.0

        run_pipeline_fn(
            source=source,
            output_dir=out_dir,
            formats=formats,
            composite_mode=composite_mode,
            sample_fps=sample_fps,
            max_body_ratio=0.10,
            console=console,
        )

        again = questionary.confirm("Process another lecture?", default=False).ask()
        if not again:
            return 0


def _parse_fmt_choice(choice: str) -> tuple[str, ...]:
    if choice == "PDF only":
        return ("pdf",)
    if choice == "PPTX only":
        return ("pptx",)
    return ("pdf", "pptx")


def make_progress(console: Console) -> Progress:
    """Create a rich Progress instance for multi-pass lecture processing."""
    return Progress(
        SpinnerColumn(),
        TextColumn("[bold blue]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        console=console,
    )


def print_summary_table(
    console: Console,
    *,
    video_name: str,
    duration_str: str,
    slide_count: int,
    composited_count: int,
    outputs: dict[str, Path],
    slides_dir: Path,
    timings: dict[str, float],
) -> None:
    """Render a clean summary panel with output paths and exact timings."""
    table = Table(title=f"Lecture Notes Summary — {video_name}", show_header=False, box=None)
    table.add_column("Key", style="bold cyan")
    table.add_column("Value")

    table.add_row("Video duration", duration_str)
    table.add_row("Final slides", f"{slide_count} ({composited_count} teacher-erased composites)")
    table.add_row("Slides folder", str(slides_dir))
    for fmt, path in outputs.items():
        size_mb = path.stat().st_size / (1024 * 1024)
        table.add_row(fmt.upper(), f"{path} ({size_mb:.1f} MB)")

    table.add_row("Pass 1 (Scan + Seg)", f"{timings.get('scan', 0.0):.1f}s")
    table.add_row("Pass 2 (Extract/Comp)", f"{timings.get('extract', 0.0):.1f}s")
    table.add_row("Pass 3 (Export)", f"{timings.get('export', 0.0):.1f}s")
    table.add_row("[bold green]Total Elapsed[/bold green]", f"[bold green]{timings.get('total', 0.0):.1f}s[/bold green]")

    console.print(Panel(table, border_style="green"))
