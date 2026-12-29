# yt-lecture-notes

Standalone CLI & TUI tool that scans long YouTube or local lecture videos, separates the instructor's body from static smartboard/slide text, captures completed slides right before transitions, and exports clean **PDF**, **PPTX**, and **PNG** slides.

## Quick Start (TUI)

Run from anywhere in your terminal:

```bash
lecture-notes
```

This opens an interactive menu where you can:
1. Pick a video from `~/Downloads/Video`
2. Paste any local video path or YouTube URL
3. Repack an existing `*_slides` folder after deleting any unwanted PNGs

## Direct CLI Usage

```bash
# Process a local lecture (saves PDF, PPTX, and *_slides/ alongside the video)
lecture-notes "/path/to/lecture.mkv"

# PDF only
lecture-notes "/path/to/lecture.mkv" --formats pdf

# From YouTube
lecture-notes "https://www.youtube.com/watch?v=..."

# Rebuild PDF/PPTX after manually editing/deleting slides in *_slides/
lecture-notes --repack "/path/to/lecture_slides"
```

## How It Works

1. **Person vs. Board Separation:** Uses MediaPipe `SelfieSegmentation` to isolate the instructor's silhouette without masking out handwritten chalk/stylus ink or typed slide text.
2. **Slide Boundary Detection:** Compares static board ink outside the dilated person mask at `1 fps` (`640×360` ffmpeg pipe) to detect when the instructor switches slides or clears the board.
3. **Final-State & Unoccluded Selection (`<= 10%` body):** Picks the completed frame closest to the slide switch where the instructor is >=90% out of frame. In `auto` composite mode, if the instructor stayed in front of the board, it stitches unoccluded board regions from the slide's final frames to erase the instructor while keeping all text intact.
