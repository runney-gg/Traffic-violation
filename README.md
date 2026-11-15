# Traffic Violation Detection Using YOLO and OpenCV

A university computer-vision project for traffic images and videos. It detects road objects,
helmet/no-helmet heads and Latin number plates, links heads to possible motorcycle riders,
and exports annotated media and evidence reports through a CLI or Streamlit interface.

**Outputs are candidates for human review, not confirmed violations or legal evidence.**
There is no independent labelled accuracy test set in this repository. Model scores, repeated
agreement and passing software tests do not establish precision, recall or registration accuracy.
See [accuracy and evaluation](docs/ACCURACY.md) and the [five-minute demonstration guide](docs/PRESENTATION_GUIDE.md).

## Project report at a glance

| Item | Description |
|---|---|
| Problem | Turn traffic images and videos into reviewable evidence about road users, helmet use and visible number plates. |
| Input | A still image or a decoded video; video frames may be sampled at a chosen interval. |
| Main methods | Two pretrained YOLO11 detectors, a separate YOLOv9 plate detector, geometric association, multi-object tracking and OCR with temporal agreement checks. |
| Output | Annotated media, per-frame detections, head and plate assessments, original plate crops and a machine-readable summary. |
| Intended use | A decision-support prototype for a human reviewer; it does not determine legal liability. |
| Evaluation status | Software behavior and real-model execution have been checked. Independent, labelled end-to-end accuracy has **not** been measured. |

### Contents

- [Background and objectives](#background-and-objectives)
- [System architecture](#system-architecture)
- [Methodology](#methodology)
- [Visual results and interpretation](#visual-results-and-interpretation)
- [Evaluation and limitations](#evaluation-and-limitations)
- [Conclusion](#conclusion)
- [Pipeline and counting policy](#pipeline-and-counting-policy)
- [Setup and demonstration](#windows--powershell-setup)
- [Outputs](#outputs)
- [Model and media attribution](#model-and-media-attribution)

## Background and objectives

Traffic monitoring by camera produces far more footage than a person can inspect frame by frame. A useful computer-vision system must locate road users in a crowded scene, identify helmet evidence around small and partly hidden heads, and retain the image evidence behind any proposed plate reading. A box around a head alone is insufficient to decide whether that person is riding a motorcycle. Similarly, a text string from OCR alone is insufficient to identify a registration: the crop may be blurred, the detector may have selected the wrong vehicle, or the OCR model may repeat the same error across frames.

This project addresses that workflow as an **evidence extraction and review** task. It processes a traffic image or video, overlays detections, links candidate heads to rider or motorcycle regions, follows objects across processed video frames, and exports enough metadata for a reviewer to inspect why a candidate was produced. The application supports the command line and a Streamlit interface. It is designed for prerecorded files, not as a certified live enforcement system. It does not measure speed or detect signal, lane or parking violations.

The concrete objectives are:

1. Detect motorcycles, riders, people and other relevant vehicle classes in source-image coordinates.
2. Detect `helmet` and `no_helmet` heads, resolve duplicate or conflicting head predictions, and identify *possible* motorcycle-rider associations.
3. Separate repeated box detections from estimates of unique objects in video, while preserving conflicting and short-lived evidence.
4. Detect visible plates, read supported Latin characters, and save original crops plus alternate OCR readings.
5. Make settings, track IDs, counts, warnings and media artifacts available for reproducible human review.

The local demonstration uses an unlabelled 720p derivative of **Saigon traffic** by **Karel Bilek**. Its source and CC BY-SA 4.0 attribution are in [input/README.md](input/README.md). This clip illustrates output behavior; it is not an independent accuracy dataset. The repository does not include newly trained weights. The road, head and plate models are third-party pretrained models, with their sources and terms documented in [models/README.md](models/README.md).

## System architecture

![Figure 1: image and video analysis pipeline, from OpenCV frames through road, head and plate models to reviewable reports](docs/report/images/pipeline.png)

**Figure 1.** The frame is analysed by separate object, head and plate branches. Road and head observations are joined through geometry, and video adds tracking and temporal evidence. Plate OCR has a separate identity and consensus path. This figure can be regenerated with `python docs/report/generate_figures.py` when Matplotlib is installed.

| Layer | Implementation | Role |
|---|---|---|
| Media and annotations | OpenCV | Decode images/video as BGR arrays, sample frames, draw source-pixel boxes and write annotated media. |
| Road objects | Pretrained YOLO11s via Ultralytics | Detect 15 road classes; the application retains relevant motorcycles, riders, people and vehicle classes. |
| Head status | Pretrained YOLO11 via Ultralytics | Produce `helmet` or `no_helmet` head boxes and scores independently of the road model. |
| Video identity | Ultralytics ByteTrack when `lap` loads; project `BoxTracker` otherwise | Assign road and head IDs across processed frames. The actual backend is written to the report. |
| Plate location | YOLOv9 plate model through Open Image Models and ONNX Runtime | Detect plate boxes over the frame, overlapping tiles and selected vehicle crops. |
| Plate text | Fast Plate OCR; optional Indian TrOCR | Read supported Latin letters and digits from plate crops; compare readings over time. |
| Reporting and UI | Python CSV/JSON writer, Streamlit | Present annotated media, totals, evidence and downloads. |

YOLO is a single-stage object detector: one inference pass predicts candidate box coordinates and class scores from image features. The library applies non-maximum suppression (NMS) to overlapping predictions, then this application validates and filters the returned boxes. The road detector and head detector are separate because whole-body road-user detection and small-head helmet classification operate at different spatial scales. The default inference image sizes are 960 for road objects and 1920 for heads. Those sizes control model preprocessing; saved coordinates are mapped back to the original frame. A larger head input can preserve small-head detail but increases computation and does not guarantee better accuracy.

The project combines library inference with its own validation, geometric linking, fallback tracking, head conflict resolution, plate search strategy, temporal decisions and report generation. It neither trains nor fine-tunes the supplied weights.

## Methodology

### 1. Input decoding and frame sampling

`src/video_analyzer.py` reads images and video through OpenCV. Images produce one observation at frame index `0` and have no tracking history. For video, `frame_step=N` processes source frames `0, N, 2N, ...` and sets output playback to input FPS divided by `N`. `max_seconds` limits the decoded source interval. The report records the reported and decoded frame counts, source and output FPS, duration, codec and stop reason. If source FPS is unavailable, the code uses a documented 25 FPS fallback. Sampling reduces processing cost but also reduces the observations available to stabilize a track.

Each processed frame is checked for a nonempty, three-channel `uint8` BGR array. The two YOLO branches run on the same source frame, and the plate branch runs if enabled. Boxes are clipped and validated against the source dimensions. Frame numbers and boxes exported to CSV refer to the **original** source frame and pixels, not the resized model input.

### 2. Road and helmet detections

The road model emits exact model labels such as `motorcycle`, `rider`, `person`, `car`, `bus`, `truck`, `autorickshaw`, `bicycle` and `vehicle fallback`. The application groups several vehicle labels into a summary `vehicle` category; animals, signs and traffic lights do not enter traffic counts. The head model emits `helmet` and `no_helmet` boxes. Default minimum scores are 0.35 for road objects, 0.45 for helmets and 0.50 for no-helmet heads. The no-helmet threshold is deliberately more conservative because a false candidate is consequential. These are configurable operating thresholds, **not** measured probabilities of correctness.

The Ultralytics call uses NMS IoU 0.50 and `max_det=1000`. Intersection over Union is

```text
IoU(A, B) = area(A ∩ B) / area(A ∪ B)
```

where `A` and `B` are boxes. After inference, the code rejects malformed scores, class IDs and boxes and applies each class threshold independently. Helmet predictions are then compared across the two head classes. Stronger overlapping predictions win; centered nested boxes can also be duplicates even at low IoU. Opposing predictions tied within `1e-6` become one yellow `helmet_uncertain` observation. Such a tie contributes to a track's uncertainty and cannot count as a no-helmet observation. The sequence matters: thresholding precedes cross-class suppression, so an ineligible head prediction cannot erase an eligible one. See [`src/head_postprocessing.py`](src/head_postprocessing.py).

### 3. Linking a head to a road user

Helmet status is attached to a head box, while riding status comes from the road scene. [`src/helmet_detector.py`](src/helmet_detector.py) therefore tests the head centre against the **upper portion** of a rider box. If no rider matches, it tests whether the head is above a detected motorcycle within a size-dependent region. It avoids a motorcycle match when a pedestrian's upper-body box explains the head; visible bicycle evidence can reject an otherwise ambiguous rider association. Among multiple candidate rider boxes, the smaller containing box is preferred; among motorcycle candidates, the horizontally closer normalized centre is preferred.

The exported `association_source` is `rider`, `motorcycle` or empty, and available rider/vehicle track IDs are retained. The boolean `on_motorcycle` means this geometric rule matched. It does **not** establish the person's actual activity or a traffic-law offence. Overlapping riders, nearby pedestrians, occlusion and missed road boxes can cause both false links and missed links.

### 4. Video tracking and head decisions

When the native `lap` dependency loads, Ultralytics ByteTrack is requested for road detections. Resolved head observations are passed to a separate native head tracker so competing helmet labels do not create competing IDs. Weak, noncompeting head detections may help retain an ID but do not vote for helmet status. If `lap` cannot load, the project uses a box tracker with one-to-one assignment. Its match score combines predicted-position IoU and normalized centre distance, with gates for implausible size changes and a maximum gap of eight processed frames. A Hungarian assignment finds a global set of matches rather than greedily attaching each detection. The fallback has no appearance re-identification, so crossings and long occlusions can fragment IDs.

Road, head and plate IDs are separate namespaces and all trackers reset for each image or video run. Per-frame detections count **boxes**. Video `unique_objects` counts a track only after it appears in at least three distinct processed frames. For heads, the report additionally counts `helmet`, `no_helmet` and ambiguous observations per ID. A stable head class requires at least three agreeing frames and agreement of at least 0.67 over all observations of that head. A no-helmet rider *candidate* also needs at least three geometrically linked no-helmet observations and the same 0.67 share. Short clips can therefore have many visible boxes but few qualifying IDs. An ID switch can still double-count an object, while missed or untracked detections can undercount it. These are track estimates, not line-crossing traffic totals.

### 5. Plate detection, OCR and evidence

The optional plate branch searches the entire frame, four overlapping tiles and up to six selected vehicle crops per processed frame. Overlapping tiles help retain plates near a tile edge; vehicle crops provide extra scale for small plates. Candidates from those searches are mapped into source coordinates and deduplicated using IoU or substantial overlap with the smaller box. The grouping refuses to merge boxes known to belong to different vehicles. A plate is assigned to a tracked vehicle only when its centre lies within the vehicle and at least 80% of its area overlaps that vehicle. Plate tracks then use predicted location, box size and a one-to-one assignment; conflicting known vehicle IDs cannot share a plate track.

For each plate, the general OCR reader sees the original crop and a CLAHE contrast-enhanced version. The enhanced text replaces the original only when it is present and sufficiently stronger. Small crop margins and a limited number of alternate detector boxes may be tried, but **only one selected text can vote per plate per frame**. Original, unmodified pixels are retained as evidence even if enhanced pixels helped recognition. The general reader supports Latin letters and digits with ten character slots; the optional India-trained TrOCR reader is selected explicitly and uses general OCR as fallback. Unsupported glyphs and incomplete internal padding do not become fabricated shorter registrations. Neither backend reads Devanagari or other non-Latin scripts.

The plate tracker ignores repeated source-frame indices and exact duplicate recent frames or crops as independent text votes. It reports the leading text, alternatives, readable and detected frame counts, source reader, mean OCR score and best original crop. `consistent` requires at least three agreeing readings, at least 0.67 agreement among readable observations, and mean OCR score at least 0.70. The Indian reader also requires a common Indian format *hint*; where both OCR readers return text, at least 0.67 of comparisons must agree. A format hint is not a registration-database check. Repeated OCR errors can still pass every rule, so all text remains reviewable evidence rather than verified identity. See [`src/plate_reader.py`](src/plate_reader.py).

### 6. Annotation and report generation

[`src/detection_visualizer.py`](src/detection_visualizer.py) draws category-coloured boxes, IDs, scores, running plate text and a **per-frame** count panel. [`src/report_generator.py`](src/report_generator.py) writes a JSON summary plus detection, head and plate CSV files. The JSON contains the source metadata, settings, model paths, actual tracker backend, counts, per-track assessments and timing. The detection CSV preserves every reported box and its original coordinates. The final plate CSV can differ from earlier running text shown on video because later frames can change the leading reading.

## Visual results and interpretation

![Figure 2: annotated Saigon traffic frame with road-object and helmet boxes](docs/report/images/saigon-smoke-frame.jpg)

**Figure 2.** An annotated frame from the credited Saigon demonstration footage. The top-left panel counts boxes **in this frame**. Dense traffic and small distant objects make some labels overlap and create visibly hard detection cases. This is sample output, not a labelled correctness example.

![Figure 3: count of detections versus qualifying track IDs in a three-frame development run](docs/report/images/smoke-counts.png)

**Figure 3.** A recorded 0.5-second development smoke test processed three frames with plates disabled and the native ByteTrack backend. It produced 24 motorcycle boxes but only two motorcycle IDs meeting the three-frame rule; 13 rider boxes became three qualifying rider IDs. These numbers use different counting units and should not be compared as precision or recall. The plotted values come from [`docs/report/data/saigon-smoke-summary.json`](docs/report/data/saigon-smoke-summary.json). Later Windows review runs used the fallback tracker when `lap` was blocked; their IDs are not assumed to match this chart.

![Figure 4: OCR text agreement and model scores for four review-status plate tracks](docs/report/images/plate-evidence.png)

**Figure 4.** Four selected, unlabelled rows transcribed from a local plate-results screenshot. Some OCR model scores are high, yet every displayed plate remains `review` because temporal text agreement is below the 0.67 policy threshold. The chart is generated from [`docs/report/data/team-plate-observations.csv`](docs/report/data/team-plate-observations.csv). The strings and scores are model outputs, not ground-truth registrations.

![Figure 5: annotated Saigon still image with detected plate boxes and tentative OCR labels](docs/report/images/saigon-image-plates.jpg)

**Figure 5.** A still image from the credited Saigon footage processed with general OCR. The four yellow plate boxes include tentative strings and unreadable outputs, all for review. The annotation is crowded because several road users overlap. Inspect the raw plate crops in a generated `results/<stem>_plates/` folder before using any reading; the visual labels are not verified registrations.

## Evaluation and limitations

### What was checked

The project includes unit and regression tests for input validation, head conflict handling, association, tracking, plate votes, report schemas, evaluation math and Streamlit behavior. The most recent helmet-change verification records **151 passing tests** plus a successful compilation check; see [HELMET_ACCURACY.md](docs/HELMET_ACCURACY.md). Earlier [submission verification](docs/VERIFICATION.md) records real-model image and video runs, output decoding and CSV/JSON inspection. It processed an image with general OCR and produced four plate tracks, all marked `review`; a short video with OCR decoded 15 source frames and wrote three annotated frames at 6 FPS. These checks demonstrate execution and report generation, not correctness against labelled truth. Different recorded runs used different settings and tracking backends, so their counts must not be pooled.

### What remains unmeasured

There is no independent labelled test set for this project's camera footage. Accordingly, this README claims **no project precision, recall, F1, mAP, tracking identity accuracy, rider-association accuracy, unique-count error or plate-reading accuracy**. A model's confidence is an internal score, not a calibrated probability. Upstream detector benchmark scores come from other datasets and cannot be transferred to this combined pipeline. The Saigon demonstration may overlap unknown upstream training material; it is not a certified unseen test. Night scenes, rain, distant heads, reflective helmets, occlusions, plate blur and unsupported scripts are likely stress cases requiring dedicated evaluation.

For a defensible future measurement, split recordings by camera/session or whole video before selecting frames; label representative positive, negative and hard cases; tune thresholds on validation only; freeze the settings; then evaluate a held-out test set. Match predicted boxes to labelled boxes at declared IoU thresholds to obtain detection precision/recall and AP. Separately label head-to-rider links and identities across clips to measure association errors, ID switches and count errors. Label readable and unreadable plates to measure box recall, reading coverage, exact-text accuracy and character error rate; count missed plates in end-to-end recall. The supplied [`evaluation/`](evaluation) scripts and [evaluation protocol](docs/ACCURACY.md) describe the expected formats and commands. Image-box metrics alone do not validate tracking or a candidate-violation decision.

| Evaluation target | Suggested measurement | Status in this repository |
|---|---|---|
| Road and head boxes | Precision = TP / (TP + FP), recall = TP / (TP + FN), F1, AP50 and AP50:95 at declared IoU thresholds | No independent labelled result |
| Head-to-rider association | Correct and incorrect links against independently labelled riding status | No independent labelled result |
| Video identity and counts | ID switches, missed tracks and absolute count error per complete clip | No independent labelled result |
| Plate localization and text | Plate-box precision/recall, readable-plate coverage, exact text accuracy and character error rate | No independent labelled result |
| Software behavior | Regression tests, compile check and real-model smoke runs | Checked; see the verification records |

## Conclusion

The prototype turns traffic media into annotated frames and structured evidence using separate road, head and plate models. Its principal engineering contribution is the integration: head conflict handling and geometric association, track-aware counting, plate search and text consensus, plus original evidence crops and reproducible reports. The included figures show that it runs and that box counts, track counts and OCR agreement have different meanings. A labelled, camera-specific test set is the next required step before anyone can claim detection accuracy or use candidate outputs for operational decisions.

## Pipeline and counting policy

```text
Image / decoded video frame (OpenCV, BGR)
  +-- Road YOLO11s: vehicles, motorcycles, riders, people
  +-- Helmet YOLO11: helmet / no_helmet head boxes
  |     -> geometric head-to-rider / motorcycle association
  +-- Plate detector: full frame, overlapping tiles, vehicle crops
        -> crop OCR -> independent plate tracking -> text consensus
Video: road/head tracking -> per-frame annotations -> final track assessments
Image: one observation without tracking
  -> annotated .webm / .mp4 / .jpg + JSON + detection/head/plate CSVs
```

The two YOLO models are pretrained third-party weights; this project does not train or fine-tune
them. Application code integrates inference, geometry, tracking fallback, temporal assessments,
media handling, reporting, evaluation tools and the interface. Ultralytics supplies YOLO inference
and ByteTrack; OpenCV supplies media I/O and drawing. Plate detection/OCR use Fast ALPR,
Open Image Models, Fast Plate OCR and optional Transformers TrOCR. See [model sources and terms](models/README.md).

- **Per-frame detections** count boxes. One motorcycle detected in 100 frames contributes 100 detections.
- **Video unique counts** estimate objects from track IDs seen in at least three distinct processed
  frames. Missing IDs, occlusion and ID switches cause undercounts or double counts. They are not
  line-crossing counts. Motorcycle and other-vehicle IDs are combined once in the vehicle total,
  even if a track changes vehicle class; per-category totals need not add to that total.
- **Helmet video counts** also need at least three agreeing frames and a 0.67 agreement share
  across all observations of that head track. A head track cannot enter both stable helmet classes.
  Duplicate head predictions are resolved before tracking. Tied opposing predictions appear as yellow
  `helmet_uncertain` boxes and reduce class agreement instead of voting for either class.
- **No-helmet rider candidates** additionally need that many no-helmet observations geometrically
  linked to a rider or motorcycle. Upper-body and above-motorcycle geometry excludes leg/wheel
  regions; detected pedestrian/bicycle evidence can exclude an association. This is a heuristic.
- **Images** have no temporal support. Counts are detections; every candidate needs review.
- **Tracking:** ByteTrack is requested explicitly when its native dependency loads. If `lap`
  cannot import, a project motion-and-overlap box tracker uses global one-to-one assignment,
  predicted positions and expiry. It has no appearance recognition. The actual backend is
  recorded as `bytetrack` or `box_tracker` in video reports. All trackers and OCR evidence reset
  for each analysis; road, head and plate IDs are separate namespaces.

Defaults are road score 0.35, helmet 0.45, no-helmet 0.50, road image size 960,
helmet image size 1920, NMS IoU 0.50 and a cap of 1,000 detections per model.
The higher helmet resolution preserves more small-head detail, with slower inference;
use `--helmet-imgsz 1280` or the app's camera calibration control for the previous speed setting.
Coordinates in exported detections refer to source-image pixels, not resized model inputs.
These settings are operating choices, not calibrated accuracy guarantees.

## Plate readings and uncertainty

General Latin OCR is enabled by default. It has ten character slots and supports Latin letters
and digits. Select **Indian research model** / `--indian-ocr` explicitly for Indian footage;
its TrOCR weights have non-commercial research/education-only terms and use general OCR as
fallback. Neither backend supports Devanagari or other non-Latin plate scripts.

One selected reading per plate per frame can vote. Repeated frame indices and exact duplicate
recent frames/crops do not add independent votes. `consistent` requires at least three agreeing
readings, a share of at least 0.67 of readable observations and mean OCR score at least 0.70.
Indian OCR additionally requires a common state/RTO or BH-series format hint. When both
readers supply text, at least 0.67 of comparisons must agree. A format hint neither checks
registration validity nor corrects characters. All single-image readings remain under review.

Repeated mistakes can satisfy every agreement rule. Inspect the **original crop**, alternatives,
readable/detected frame counts and reader disagreement before interpreting a registration.
Video annotations show the running reading available at that frame; final CSV/JSON readings
can use later observations and may differ. Tiny, blurred, occluded, reflective and two-line
plates are particularly difficult. Plate analysis uses several passes and can be slow on CPU.

## Windows / PowerShell setup

The reviewed environment is **64-bit Python 3.13.5 on Windows 11**. Other Python/OS combinations
have not been verified for this submission. CPU operation is supported; a GPU is optional.
Allow several GB for PyTorch, model weights, environment and generated media.

Run from this project directory:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -c requirements-verified.txt
.\.venv\Scripts\python.exe -m pip check
```

`requirements.txt` declares compatible application dependencies. `requirements-verified.txt`
records exact versions observed in the reviewed environment, including transitive dependencies;
it is a reproducibility snapshot, not proof of a fresh installation on another machine.
Omit `-c requirements-verified.txt` to resolve current versions within the declared bounds,
then rerun tests and smoke checks. No Node/npm installation is needed for this Python application.

Using the explicit interpreter avoids activation-policy and PATH issues. Optional activation is
`.\.venv\Scripts\Activate.ps1`; after activation, `python` can replace the explicit interpreter.
If `py` is unavailable, install Python 3.13 x64 or use its full executable path to create the venv.

Place `road_objects_yolo11s.pt` and `helmet_yolo11.pt` in `models/`, following
[download and checksum instructions](models/README.md). Plate models download to project-local
folders on first use; Indian OCR downloads only when selected. Cache the required models before
an offline presentation. Preserve all model configuration/tokenizer files with their weights.

## Launch and sample commands

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open <http://localhost:8501>. Choose Image or Video, upload an asset, choose settings and press
**Start detection**. Results retain the settings used for that run; changed settings apply only
after another run. Each job uses separate `input/app/`, `output/app/` and `results/app/` folders.
Uploads and results remain on disk after the browser session ends.

The [Saigon sample](input/README.md) is available locally in this workspace or can be downloaded
from its credited source. A sample photograph may be extracted with the evaluation frame tool.
Use separate output folders to preserve earlier results:

```powershell
.\.venv\Scripts\python.exe run_detection.py input/saigon_frame_1200.jpg --no-plates --output-dir output/demo_image --results-dir results/demo_image
.\.venv\Scripts\python.exe run_detection.py input/saigon_traffic.webm --max-seconds 1 --frame-step 5 --no-plates --output-dir output/demo_video --results-dir results/demo_video
.\.venv\Scripts\python.exe run_detection.py input/saigon_frame_1200.jpg --general-ocr --output-dir output/demo_plates --results-dir results/demo_plates
.\.venv\Scripts\python.exe run_detection.py --help
```

The photograph is a convenience asset in this workspace; source-only submissions can recreate
frames with `evaluation/extract_frames.py`. For Indian footage, substitute your own image/video
and `--indian-ocr`. For calibration, use `--road-conf`, `--helmet-conf`, `--no-helmet-conf`,
`--road-imgsz`, `--helmet-imgsz`, `--nms-iou`, `--max-det` and repeated `--class-conf NAME=VALUE`.
Quote class names containing spaces, e.g. `--class-conf "vehicle fallback=0.40"`.

Video sampling processes source frames 0, N, 2N, ... and writes at input FPS / N. The final sampled
interval may extend playback by less than one sampling interval. Decoded and output durations,
FPS fallback and early end-of-stream metadata are recorded. Unknown frame counts do not stop
decoding; progress may remain at its initial value until processing completes.

## Outputs

| Output | Meaning |
|---|---|
| `output/<stem>_annotated.webm` | VP8 annotated video; `.mp4` with `mp4v` if WebM writing fails |
| `output/<stem>_annotated.jpg` | Annotated still image |
| `results/<stem>_summary.json` | Source, settings/model paths, media metadata, counts, scores, timings, final assessments |
| `results/<stem>_detections.csv` | Every reported box, zero-based source frame, score, ID, association and running plate text |
| `results/<stem>_heads.csv` | Per-head track agreement, conflicting evidence and candidate status |
| `results/<stem>_plates.csv` | Final plate readings, alternatives, OCR scores/agreement and crop paths |
| `results/<stem>_plates/` | Original evidence crops saved as PNG |

The app offers annotated-media, JSON and CSV downloads plus a ZIP of original plate crops.
`detection_fps` times inference/association/OCR; `overall_fps` also includes media I/O and drawing,
but excludes initial model loading, report export and browser downloads. Neither promises live
real-time operation. Existing sample assets/reports are demonstrations, not labelled benchmarks.

## Validation and evaluation

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests
.\.venv\Scripts\python.exe -m compileall -q app.py run_detection.py src evaluation tests
```

Tests use synthetic detections/mocked model outputs to verify software behavior. Real-model smoke
checks and backend limitations are documented separately in [ACCURACY.md](docs/ACCURACY.md).
There are no project precision/recall/mAP results without independent labels. Upstream model
metrics are from different datasets and do not establish performance of this combined pipeline.
The Saigon video has no independent labels here, and overlap with upstream training data has
not been ruled out. It is a demonstration clip, not a certified unseen test.

For your own labelled evaluation, see [the complete protocol](docs/ACCURACY.md). Split by
camera/session/video before selecting frames; tune on validation data, freeze settings and evaluate
held-out data. Image detection metrics do not evaluate rider association, tracking or unique counts.

## Model and media attribution

The road and helmet `.pt` weights originate from [Sachin Nair's TraffiSense project](https://github.com/Sachin196267/traffic-violation-system); [its model notes](https://github.com/Sachin196267/traffic-violation-system/blob/main/MODELS.md) describe the upstream tasks. The plate detector comes through [Open Image Models](https://github.com/ankandrew/open-image-models), general OCR through [Fast Plate OCR](https://github.com/ankandrew/fast-plate-ocr), and the optional India-trained reader through [its Hugging Face model card](https://huggingface.co/subash1652007/indian-plate-ocr). [models/README.md](models/README.md) gives exact local filenames, hashes, acquisition steps and usage terms. This project implements the integration and evidence workflow; it does not claim authorship of those models or of ByteTrack.

Figures 2 and 5 are annotated derivatives of [*Saigon traffic* by Karel Bilek on Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Saigon_traffic-oVbn3HeLDA0.webm), licensed CC BY-SA 4.0. Figure 3 charts results from that clip. Figure 1 is a project diagram and Figure 4 plots selected, unlabelled OCR outputs. Generated sample media is for illustration and carries no ground-truth accuracy claim. The application source has its own [AGPL-3.0 licence](LICENSE); third-party weights and media retain their own terms.

## Troubleshooting and submission contents

| Symptom | Action |
|---|---|
| Missing `.pt` model | Follow `models/README.md`; verify filename and SHA-256 |
| First OCR run cannot download | Connect once and retry; or use `--no-plates` / uncheck plate recognition |
| Indian OCR unavailable or unsuitable | Choose General model; it supports Latin letters/digits only |
| `lap` native extension blocked | The box tracker is used automatically; report the actual backend |
| Slow CPU demo | Use an image first; disable plates or use a short clip with frame step 5 |
| Video does not preview | Download the `mp4v` fallback and open it in VLC/Media Player |
| Media cannot open / output cannot save | Check the file is decodable, output directory is writable and disk space is available |

Keep source, tests, documentation, dependency files and credited useful sample screenshots.
Exclude `.venv*`, `.python`, `node_modules`, caches, secrets, downloaded weights, full videos and
generated job/verification folders from a source archive. `.gitignore` provides these exclusions;
it does not apply automatically when manually zipping the whole directory. Existing inputs/results
are preserved locally. The Git repository records the commits used to assemble the project;
the files alone do not establish who originally wrote them. Record only real contributor names
and work in your submission.

The application code is distributed under [AGPL-3.0](LICENSE). Third-party model weights and media
retain their own terms; public availability does not by itself grant redistribution permission.
See [models/README.md](models/README.md) and [input/README.md](input/README.md).

