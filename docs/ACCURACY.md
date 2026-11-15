# Accuracy, calibration and verification

The project detects traffic objects, helmet status and Latin number plates. Model scores and temporal
agreement are evidence for review; neither is a measured probability that a result is correct.
There is no independently labelled camera test set in this repository. The existing weights have not
been retrained, and no numerical improvement in real-world precision or recall is claimed.

## Implemented evidence policies

| Area | Behavior and reason |
|---|---|
| Road classes | The supplied model's exact `vehicle fallback` label is retained. Caravan, trailer and train also enter the vehicle group. Signs, lights and animals are excluded from traffic counts. |
| Model outputs | Invalid scores, class IDs and boxes are rejected. Boxes are clipped to the image. The detection cap is explicitly 1,000 per model. |
| Head detail | The default helmet inference size is 1920; the road size remains 960. Higher helmet resolution preserves more small-head pixels in high-resolution inputs at a processing-time cost. This is not a calibrated accuracy guarantee. |
| Head conflicts | Class thresholds are applied before deterministic cross-class suppression. Centered nested duplicates also cast one observation. Tied opposing predictions become yellow `helmet_uncertain` observations instead of an arbitrary class; they remain in temporal agreement denominators. A rejected prediction cannot erase an eligible alternative. |
| Rider association | Upper-body or above-motorcycle geometry supports a candidate. Rider legs and motorcycle wheels do not. Pedestrian and bicycle evidence can exclude a candidate. Association sources and available IDs are exported. |
| Temporal helmet evidence | A head track cannot count as both stable classes. At least three distinct observations and 67% agreement are required. A candidate also needs that share of observations to be geometrically linked. Conflicting evidence stays available for review. |
| Fallback tracking | Global one-to-one assignment replaces greedy matching. Predicted positions, expiry and size-change gates constrain matching; their real-world error rate is unmeasured. There is no appearance recognition. |
| Native ByteTrack | Head thresholds/conflicts are resolved before head tracking, preventing competing classes from creating separate IDs for one head. Separate weak observations can maintain tracks without becoming class votes or displacing eligible heads. Source head boxes/scores/classes are retained; native predictions only assign IDs. Native tracking depends on the optional `lap` extension. |
| Plate identity | Global matching uses predicted positions. Large area jumps and different known vehicle IDs block association. At least 80% of the plate area must be inside a vehicle to assign ownership. |
| Plate boxes and crops | Detection coordinates drive tracking. OCR margins have separate coordinates. Overlapping known vehicles cannot be merged through an unowned bridging detection. |
| Plate text and evidence | Unknown characters and invalid scores cannot manufacture readings. Repeated frame indices, recent identical frames and crops cannot inflate consensus. Best original evidence is retained per competing reading. Persistent OCR-model disagreement keeps results under review. |
| Media | Dotted input stems retain their complete output names. FPS fallback, decoded/output durations and early termination metadata are recorded. Empty media and output failures raise errors. |

These guards can trade recall for more conservative counts; the tradeoff has not been quantified on independent labels. A pedestrian labelled as a rider, an ID switch,
or a repeatedly misclassified helmet can still produce incorrect results. Single images have no temporal
evidence; their heads and plate readings need particular care.

## Choose the OCR domain

General Latin OCR is the default in the app, CLI and direct plate loader. Select **Indian research model**
or `--indian-ocr` for Indian footage. Those weights have research/education-only terms; see
[the model notes](../models/README.md). Neither reader supports Devanagari. The application does not infer
the registration country from a video.

## Calibrate each camera

Use separate recordings for validation and final testing. Split by camera/session or video, rather than
putting neighbouring frames from one clip in different splits. Include every relevant vehicle class,
pedestrians, cyclists, pillion passengers, empty road, overlapping vehicles, distant heads, dark/reflective
helmets, dusk/night, motion blur, occlusion and weather seen by the camera. Report these slices separately.
Label all visible relevant objects in each evaluation image.

```powershell
.\.venv\Scripts\python.exe evaluation/extract_frames.py input/camera_validation.mp4 --count 100
```

Create `images/` and matching YOLO `labels/` directories. Every image needs a label file; an empty file is
an explicitly labelled negative. Labels are `class_id x_center y_center width height`, normalized to image
dimensions. Helmet IDs are `0=helmet`, `1=no_helmet`. Road labels use the supplied model's IDs:

| ID | Label | ID | Label | ID | Label |
|---|---|---|---|---|---|
| 0 | animal | 5 | caravan | 10 | traffic sign |
| 1 | autorickshaw | 6 | motorcycle | 11 | trailer |
| 2 | bicycle | 7 | person | 12 | train |
| 3 | bus | 8 | rider | 13 | truck |
| 4 | car | 9 | traffic light | 14 | vehicle fallback |

```powershell
.\.venv\Scripts\python.exe evaluation/evaluate_helmet_model.py evaluation/helmet_validation --task helmet
.\.venv\Scripts\python.exe evaluation/evaluate_helmet_model.py evaluation/road_validation --task road
.\.venv\Scripts\python.exe evaluation/evaluate_helmet_model.py evaluation/helmet_test --task helmet --class-conf no_helmet=0.55
```

The `0.55` example demonstrates an override; it is not a calibrated recommendation. Choose thresholds on
validation data according to required precision/recall, freeze them, then measure on held-out test data.
A maximum-F1 threshold can still have unacceptable false candidates. Inspect false positives too.

Results go to `results/evaluation/<dataset>_<task>_metrics.json` and a confusion matrix PNG. Two protocols
are reported explicitly:

- Operating precision/recall/F1 use chosen class thresholds. Helmet evaluation resolves eligible conflicting
  head boxes after thresholding, matching image inference. Tied opposing classes abstain from both
  evaluated classes; live output retains them as `helmet_uncertain` for review and temporal evidence.
- AP50/AP50:95 and confidence curves use raw predictions after declared native NMS at a low inference floor
  (`--ap-conf`, default `0.001`), before operating thresholds and head conflict suppression. AP is 101-point
  interpolated over IoUs 0.50 through 0.95. Classes without labelled examples have undefined AP and are
  excluded from mAP. This is not a complete COCO evaluator.

The confusion matrix uses separate class-agnostic diagnostic matching; its diagonal can differ from
per-class true positives. Image metrics do not evaluate tracking, unique counts or rider linking.
For those, independently label track identities and riding status across clips, then inspect identity
switches, count errors, association errors and candidate precision/recall, especially during occlusion.

Apply selected operating settings:

```powershell
.\.venv\Scripts\python.exe run_detection.py input/camera_test.mp4 --road-conf 0.35 --helmet-conf 0.45 --no-helmet-conf 0.55 --class-conf motorcycle=0.40 --output-dir output/camera_test --results-dir results/camera_test
```

Other controls include `--road-imgsz`, `--helmet-imgsz`, `--nms-iou`, `--max-det`, and repeated `--class-conf`
arguments using exact loaded model labels. Quote names containing spaces: `--class-conf "vehicle fallback=0.40"`.
Unknown overrides fail instead of silently doing nothing. The app offers main thresholds and image sizes
under **Camera calibration**. Reports record settings, model paths and the actual tracker backend.
Use the same image-size and NMS settings in evaluation and deployment.

## Measure plates and inspect evidence

Label every plate in representative processed frames with `frame,x1,y1,x2,y2,text`. Frames are zero-based
source indices and boxes use source pixels. Leave text blank for visually unreadable plates; mark negatives
with only their frame index. Include unreadable plates in box evaluation. Use independently readable Latin
text for OCR ground truth.

```powershell
.\.venv\Scripts\python.exe evaluation/evaluate_plates.py --truth evaluation/plate_truth.csv --detections results/camera_test/camera_test_detections.csv --plates results/camera_test/camera_test_plates.csv --summary results/camera_test/camera_test_summary.json
```

Use files from one complete run. The summary checks whether labelled frames were processed. Metrics include
box precision/recall, final-track and running-reading exact accuracy, reading coverage, character error rates,
and end-to-end exact recall including missed plates. Final readings use later video observations; running
readings evaluate text available at the displayed frame. These are per-labelled-frame metrics, so repeated
views are separate observations in the evaluation denominator.

Inspect original crops before accepting a registration. `consistent` means repeated agreement and, where
both readers returned text, sufficient model agreement. Tiny plates, unsupported scripts, two-line plates
and repeated recognition errors remain limitations.

## Software verification and model checks

Run the software suite and compilation check from the project directory:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests
.\.venv\Scripts\python.exe -m compileall -q app.py run_detection.py src evaluation tests
```

The unit/regression suite uses synthetic detections and mocked model outputs for isolated
behavior. It covers association, malformed outputs, thresholds, class flicker, tracking,
plate evidence, known AP examples and evaluation negatives. Passing tests does not measure
model performance. Streamlit AppTest checks interface state with controlled test inputs.

See [the final review verification record](VERIFICATION.md) for actual commands, test results,
real-model image/video checks, output inspection and backends exercised during this review.
Existing `output/accuracy_smoke/` and `results/accuracy_smoke/` artifacts predate this review;
they are retained as historical development outputs, not independent accuracy evidence.
New verification artifacts use separate folders and preserve original inputs/results.

No independent labelled camera dataset was found in the repository. Therefore precision,
recall, mAP, rider-association correctness, track identity/count accuracy and end-to-end plate
recognition remain unmeasured for this camera footage. Readings and candidate counts require
human review, including when the model repeatedly agrees with itself.

See [the helmet-only change verification](HELMET_ACCURACY.md) for the 1920-pixel default,
head conflict/tracking regressions, and the development footage checks on 2026-11-16.
