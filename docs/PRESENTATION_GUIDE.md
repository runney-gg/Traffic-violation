# Five-minute presentation and demonstration

## Prepare before class

From the project directory, run the tests and cache the two YOLO models plus any selected OCR
models. Start the app and process an image once so model loading/downloads are finished.
Use **General model** for the Vietnamese Saigon sample; the Indian research OCR has a different
domain and additional terms. Keep the current annotated image, short video, JSON and CSVs ready
as a local backup. Do not rerun a full 47-second clip with OCR during the presentation.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests
.\.venv\Scripts\python.exe run_detection.py input/saigon_frame_1200.jpg --general-ocr --output-dir output/demo_plates --results-dir results/demo_plates
.\.venv\Scripts\python.exe run_detection.py input/saigon_traffic.webm --max-seconds 1 --frame-step 5 --no-plates --output-dir output/demo_video --results-dir results/demo_video
.\.venv\Scripts\python.exe -m streamlit run app.py
```

These are demonstrations, not accuracy experiments. If using a source-only checkout, download
the credited Saigon video and extract a frame first; see [input notes](../input/README.md).
The image filename above exists in the reviewed workspace.

## Demonstration sequence

| Time | Action and explanation |
|---|---|
| 0:00-0:40 | State the task: detect traffic, head helmet status and Latin plates; flag possible no-helmet riders for review. State that speed/red-light violations and e-challans are outside scope. |
| 0:40-1:20 | Show the README pipeline. Explain the pretrained road/head models and separate plate branch. Identify the application integration, geometry, temporal reporting and interface as project work. No training is claimed. |
| 1:20-2:20 | In Streamlit choose **Image**, upload `input/saigon_frame_1200.jpg`, keep **General model**, and run. Show original beside annotation, one head/vehicle box and an original plate crop if any are detected. Explain that a score is not measured accuracy and a still image cannot support temporal consensus. |
| 2:20-3:20 | Choose **Video**, upload `input/saigon_traffic.webm`, disable plates, set the duration to 1 second and frame step to 5. Run if the rehearsed laptop speed permits; otherwise show the prepared short-video output and its JSON. Explain repeated detections versus stable track counts and identify the actual tracker backend. |
| 3:20-4:15 | Open head evidence or plate evidence from a completed run. Explain `review`, agreement, conflicting readings and the difference between running video text and final CSV text. Download JSON, a CSV and processed media; show that they belong to the selected input/run settings. |
| 4:15-5:00 | State verification results from [the review record](VERIFICATION.md), then the unmeasured parts: no independent camera precision/recall, tracking or rider-association accuracy. Name limitations and the held-out labelling protocol in [ACCURACY.md](ACCURACY.md). |

If OCR produces no readable plates, show the detection/evidence and say that the source did not
support a usable reading. Do not change the registration manually or present agreement as proof.
A zero stable count in a very short/sparsely sampled video can mean insufficient observations,
not an empty scene.

## Likely viva questions

**What do the models output?** Bounding boxes, class IDs and scores. The road model finds whole
objects; the helmet model finds heads. Original image coordinates are used in annotations/reports.

**What are the defaults?** Road score 0.35, helmet 0.45 and no-helmet 0.50; image sizes 960 and
1920 respectively; native NMS IoU 0.50. These are operating choices, not measured optimum values.
Per-class thresholds can be changed; tune on labelled validation data before evaluating held-out data.

**How is a head linked to a motorcycle?** A geometric rule checks the upper rider region or the
area above a motorcycle, with pedestrian/bicycle exclusions. It exports the association source
and available rider/vehicle IDs. It can still fail in overlapping traffic.

**What is a candidate count?** Images count associated no-helmet detections. Videos count a
head track only after at least three linked no-helmet observations and at least 0.67 share of all
its head observations. This reports repeated model evidence, not a confirmed offence.

**Why do detections and unique counts differ?** Boxes accumulate across frames. Stable track
IDs estimate objects seen in at least three distinct processed frames. ID switches and missed
detections affect the estimate. Vehicle totals deduplicate IDs across vehicle-class changes.

**Is the tracker always ByteTrack?** No. ByteTrack is used when its native dependency loads;
otherwise a project box tracker uses motion, overlap and global assignment. Inspect the JSON
backend. Both lack appearance re-identification in this configuration.

**What is NMS / IoU?** IoU is intersection area divided by union area. Native NMS removes
overlapping same-class detections; the helmet branch additionally resolves eligible competing
helmet/no-helmet boxes. Evaluation matches independently labelled boxes at declared IoUs.

**What accuracy was measured?** No independent camera accuracy result is included. Tests verify
software behavior and smoke checks exercise pretrained inference. Upstream mAP values do not
measure the combined system. Detection, association, tracking, count and OCR accuracy require
different independent labels.

**What did the project reuse?** Pretrained third-party YOLO and OCR weights plus library
inference/tracking, media I/O and UI components. The repository implements their integration,
geometry, fallback tracking, consensus, evidence/reporting and evaluation tools. Credit sources;
do not claim model training, third-party algorithms or unsupported contributor identities.

**Why can OCR be wrong even when consistent?** Several observations can repeat the same error.
OCR scores are not calibrated probabilities; blur, distance and unsupported scripts can remove
information. The general model has ten character slots, and neither backend reads Devanagari.

**Why is a video run slow?** It runs two YOLO models plus optional multi-region plate detection
and crop OCR per processed frame. Frame sampling reduces work but weakens observations.
The measured FPS is for that run; this submission does not promise real-time CPU performance.

