# Annotated media

Runs write `<stem>_annotated.webm` using VP8, with `mp4v` `.mp4` fallback if WebM writing
cannot open. Images use `<stem>_annotated.jpg`. Download fallback MP4 files for playback in
VLC/Media Player when a browser cannot preview them.

Boxes and the count panel show per-frame model evidence; video summaries separately report
stable track estimates. Plate labels are running readings at each frame, while final reports
may use later observations. Candidate labels require human review.

The app isolates outputs under `output/app/<job_id>/`. CLI commands accept `--output-dir`;
use a new folder to preserve earlier outputs. Generated media is excluded from source control.
Saigon-derived annotations retain the attribution/licence described in
[input/README.md](../input/README.md).

