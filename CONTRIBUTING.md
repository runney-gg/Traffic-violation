# Contributing and preparing a submission

Record only work actually completed. Use real contributor names with their consent; do not
invent authors, commit history, training runs or evaluation results. Git records commits in the
repository, but the files alone cannot establish who originally contributed a change.

For local development, follow [README.md](README.md) to create the Python environment.
Keep source changes focused and preserve existing inputs/results. Put verification outputs
in a separate folder under `output/` and `results/`.

Before handing over a change:

- Run `.\.venv\Scripts\python.exe -m unittest discover -s tests` and the README compilation check.
- Add regression coverage for functional fixes, using clear synthetic/mocked inputs where appropriate.
- Exercise changed inference/media behavior with local models where available, and record unavailable backends.
- Label performance claims with their dataset, split and protocol; software tests are not accuracy results.
- Reconcile implementation, CLI/app labels and documentation.
- Exclude caches, environments, secrets, generated outputs and third-party weights from source archives.
- Credit model/media sources and retain their terms; see `models/README.md` and `input/README.md`.

If using a Git repository, create a branch, commit only real changes and request review with the
problem, resulting behavior and validation. Inspect staged files before publishing. Do not
redistribute weights with unclear terms just because they are downloadable.

For the presentation, use [docs/PRESENTATION_GUIDE.md](docs/PRESENTATION_GUIDE.md), rehearse on
the actual laptop and keep a prepared output as backup.

