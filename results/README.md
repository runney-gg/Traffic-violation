# Generated reports and sample evidence

For each run, `<stem>_summary.json` records input/media metadata, inference settings, model paths,
counts, model scores, timings and final head/plate assessments.
`<stem>_detections.csv` contains one row per reported box in source-image pixels and zero-based
source frames. `<stem>_heads.csv` exposes per-head track class agreement and candidate status.

Plate recognition also writes `<stem>_plates.csv` and original PNG evidence crops under
`<stem>_plates/`. Compare every reading to the crop. A `consistent` status measures repeated
agreement, not correctness. CSV/JSON final text can differ from earlier running video text.

`sample/` preserves existing example screenshots. Saigon derivatives are credited under
[input/README.md](../input/README.md); the Bangalore sample has unresolved provenance.
These are unlabelled examples, not measured accuracy results. Older reports may use earlier
schemas/settings and are retained as historical outputs.

New app runs use separate UUID job folders in `results/app/`. CLI commands accept
`--results-dir` to preserve prior reports. Evaluation tools default to `results/evaluation/`;
there are no independent labelled evaluation results supplied in this repository.

