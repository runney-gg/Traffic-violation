# Submission review verification

Reviewed on **2026-11-15 (Asia/Katmandu)** using the existing Windows x64 environment,
Python 3.13.5 and the versions recorded in `requirements-verified.txt`.
Original inputs, earlier outputs and earlier reports were preserved. New check artifacts are in
`output/submission_review/` and `results/submission_review/`, excluded from source control.
This workspace has no `.git` metadata, so no commit/diff or authorship verification was possible.
This record predates the helmet changes on 2026-11-16; the later 151-test result is in
[HELMET_ACCURACY.md](HELMET_ACCURACY.md).

## Changes completed

- Reject swapped or incompatible road/head models and confidence overrides for unused labels.
- Correct the evaluation IoU sweep so a box exactly at 0.85 is not rejected through floating-point drift.
- Classify long head tracks with insufficient class/link agreement as conflicting evidence instead of
  short-lived tracks. Actual track lifetime uses all distinct head observations.
- Keep annotation labels within image edges where the label fits the frame.
- Show the settings used for each app result, flag changed controls, keep results tied to the upload,
  and show original plate crops with frame/box context. ZIP and media download payloads are checked.
- Handle malformed image previews and expected CLI/app failures with actionable messages. Image preview
  uses OpenCV-decoded pixels, avoiding an upstream PIL optional-codec installation attempt on corrupt data.
- Reconcile setup, model provenance/terms, counting, evaluation and presentation documentation.
  Record the observed dependency versions and require Streamlit 1.49+ for the table-width API.

## Software checks

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m compileall -q app.py run_detection.py src evaluation tests
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe run_detection.py --help
.\.venv\Scripts\python.exe evaluation/evaluate_helmet_model.py --help
.\.venv\Scripts\python.exe evaluation/evaluate_plates.py --help
```

**119 tests passed**; compilation passed; `pip check` reported no broken requirements.
The final suite log is `results/submission_review/tests.log`. Tests primarily use synthetic boxes,
controlled OCR responses or mocked model outputs. Four Streamlit AppTest regressions cover input/run
identity, changed settings, original-crop/media ZIP payloads, model-loading errors and corrupt images.
Additional regressions cover stage mappings, exact IoU boundaries, head exclusion counts and reset isolation.
These are software correctness checks, not model-accuracy measurements.

## Real-model checks

| Check | Observed result |
|---|---|
| CLI image, plates disabled | `saigon_frame_1200.jpg` processed; annotated JPEG and JSON/detection/head CSVs created |
| General plate pipeline | Local YOLO and cached ONNX detector/general OCR processed that image; four plate tracks exported with original evidence crops; all readings remained `review` |
| Short video with general OCR | First 0.5 s of Saigon, step 5: 15 source frames decoded, three processed/output frames at 6 FPS; saved VP8 WebM decoded successfully |
| Same detector, repeated video | Detection CSV rows (including IDs) and plate reading state matched across both runs after reset; image-to-video reset was also exercised |
| CLI video, plates disabled | First 1 s, step 5: six processed frames; annotated video and reports created with progress completion |
| Indian TrOCR backend | Cached weights loaded offline on CPU and processed one existing original 38 x 35 plate crop; backend execution passed, text correctness was not labelled |
| Streamlit server | Started on `127.0.0.1:8501`; health endpoint returned `ok` |
| Streamlit real-model AppTest | Image/general OCR: six metrics, five downloads and stale-settings warning. Video/plates disabled: six processed frames, four downloads and 100% progress; old image results hidden. Uploader supplied local fixture bytes rather than a browser file chooser |
| Frame extraction | Two frames extracted to a separate verification folder |

Commands for the CLI checks:

```powershell
.\.venv\Scripts\python.exe run_detection.py input/saigon_frame_1200.jpg --no-plates --output-dir output/submission_review/cli_image --results-dir results/submission_review/cli_image
.\.venv\Scripts\python.exe run_detection.py input/saigon_traffic.webm --max-seconds 1 --frame-step 5 --no-plates --output-dir output/submission_review/cli_video --results-dir results/submission_review/cli_video
.\.venv\Scripts\python.exe evaluation/extract_frames.py input/saigon_traffic.webm --count 2 --output output/submission_review/extracted_frames
```

The local orchestration scripts are `output/submission_review/run_checks.py` and
`output/submission_review/check_streamlit.py`. Machine-readable records are
`results/submission_review/real_model_checks.json`, `streamlit_checks.json` and `indian_ocr_check.json`.
JPEG annotations and a frame decoded from the generated WebM were visually inspected: boxes, scores,
source-sized coordinates, the frame count panel and running plate text were present. Dense traffic still
produces overlapping labels. Original crops remain necessary to judge OCR; generated text was not used as truth.

## Limits of this verification

- No suitable independent labels were found. Project precision, recall, mAP, association correctness,
  identity/count accuracy and OCR/end-to-end registration accuracy remain **unmeasured**.
- Windows Application Control blocks the installed `lap` DLL. Real video runs used `box_tracker`.
  Native ByteTrack was covered through controlled tests, not exercised with real inference here.
- General ONNX and Indian TrOCR CPU execution were exercised. GPU execution, a fresh installation,
  first-time model downloading, other operating systems and the real `mp4v` codec fallback were not verified.
- Live browser automation could not create a tab because the browser tool failed. Browser rendering,
  video playback and actual browser download clicks were not visually verified. AppTest exercised real
  app orchestration and rendered download controls; unit tests inspected actual ZIP/media bytes.
- Indian TrOCR was smoke-tested on one unlabelled crop; it was not run as a complete Indian video study.
- The Bangalore sample lacks a recorded source/licence. It is preserved locally and excluded from the
  clean source package until its provenance can be established. See [input notes](../input/README.md).

Use [the presentation guide](PRESENTATION_GUIDE.md) for a rehearsable five-minute demonstration and
[ACCURACY.md](ACCURACY.md) for the independent labelling and evaluation protocol.

## Clean source package

`output/submission_review/submission_source.zip` contains an explicit allowlist of application/evaluation
source, tests, documentation, dependency files, Streamlit configuration, the README report figures and
credited Saigon sample screenshots. It excludes environments, caches, secrets, weights, videos, generated jobs and the uncredited
Bangalore sample. A file list and SHA-256 are in `results/submission_review/source_archive_manifest.txt`.
Weights/media setup is still required on another machine; the archive is a source submission, not a bundled
offline runtime. The original local files have not been removed.
