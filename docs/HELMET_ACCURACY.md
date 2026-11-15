# Helmet detection changes — 2026-11-16

Changes are limited to helmet inference, head suppression/tracking, helmet evidence,
the corresponding app controls, evaluation, tests and documentation. Existing model
weights and other detection/OCR behavior are unchanged.

- Default helmet inference size is now **1920**, previously 1280. The CLI and app share
  this setting; the app also offers 2560. Larger sizes cost more processing time.
  Use `--helmet-imgsz 1280` to restore the previous resolution.
- Cross-class suppression runs before head tracking for both tracker backends.
  A helmet/no-helmet score change therefore follows one head identity stream.
  Native ByteTrack receives resolved source detections; its predicted boxes and
  labels do not replace the original head evidence. Weak, noncompeting observations
  can maintain IDs without contributing helmet-status votes.
- Centered nested boxes are suppressed even when their IoU is low. Mutual center
  and coverage checks protect separate heads near the edge of a larger box.
- Opposing predictions tied within floating-point tolerance (`1e-6`) produce one
  yellow `helmet_uncertain` observation. That observation stays on the head track
  and in the temporal agreement denominator. It cannot be a no-helmet candidate.
  Evaluation uses the same suppression and abstains from either class on such ties.

## Verification

Run from the project directory:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m compileall -q app.py run_detection.py src evaluation tests
```

**151 tests passed**, including Streamlit AppTest checks; compilation passed.

Development checks use the existing weights with plates disabled. New artifacts are
under `output/helmet_accuracy/` and `results/helmet_accuracy/`; original media and
earlier outputs are preserved. The local verification script is
`output/helmet_accuracy/verify.py`.

Three 3840 × 2160 frames from the existing Indian traffic upload were compared at
1280 and 1920. On frame 600, the 1920 pass found a visible white helmet at source
box `(1093, 508, 1163, 574)` that the 1280 pass missed. Both still missed a head on
frame 300. These selected development observations are not a labelled evaluation
set and do not establish precision, recall, or a numerical accuracy improvement.

Two short Saigon video runs check real native ByteTrack head tracking, media
decoding and reset isolation. Each saved video decoded to three frames, and the
two runs produced identical detection rows and IDs. A synthetic sequence checks that uncertain native
observations retain the head ID and prevent three early no-helmet frames from
remaining a stable candidate after six uncertain frames. A separate real-model
video run forces the box-tracker fallback.

The weights have not been retrained. Performance on independently labelled camera
footage remains unmeasured; use the [camera evaluation protocol](ACCURACY.md) before
claiming an accuracy percentage. Higher resolution can change both correct and
incorrect predictions, and suppression/uncertainty rules can reduce recall.
