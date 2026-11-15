# Model sources, files and terms

No model is trained or fine-tuned by this project. The application integrates third-party
weights and libraries. Models are excluded from the source submission by `.gitignore`.
File hashes below were checked against the local files on 2026-11-15.

## Road and helmet detection

The existing model provenance record identifies [Sachin Nair's TraffiSense repository](https://github.com/Sachin196267/traffic-violation-system)
as the source. The original filenames and architectures are documented in its
[model notes](https://github.com/Sachin196267/traffic-violation-system/blob/main/MODELS.md).
The files were renamed locally to describe their tasks.

| Local file | Upstream path | Model / classes |
|---|---|---|
| `models/road_objects_yolo11s.pt` | `runs/idd_final/weights/best.pt` | YOLO11s; 15 IDD road classes |
| `models/helmet_yolo11.pt` | `runs/helmet_nohelmet_final/weights/best.pt` | YOLO11; `helmet`, `no_helmet` |

The road model's class IDs are: 0 animal, 1 autorickshaw, 2 bicycle, 3 bus, 4 car,
5 caravan, 6 motorcycle, 7 person, 8 rider, 9 traffic light, 10 traffic sign,
11 trailer, 12 train, 13 truck, 14 vehicle fallback.
The application omits animals, signs and lights from its traffic summaries.

Upstream reports training on IDD-D for the road detector and a helmet dataset with traffic
augmentation for the helmet detector. Its published evaluation numbers have **not been
reproduced here** and do not measure this project's rider association, tracking, OCR or
camera accuracy. Consult the upstream model notes for those claims and their protocol.

No repository-level LICENSE file was visible in the upstream root listing checked on
2026-11-15. Do not infer permission to redistribute its weights from public download access.
Obtain terms/permission from the author before redistributing them, and review relevant
training-data terms. This project's AGPL code licence does not grant rights to those weights.

From this project directory, download missing files directly, then verify hashes:

```powershell
New-Item -ItemType Directory -Force models | Out-Null
curl.exe --fail -L -o models/road_objects_yolo11s.pt "https://github.com/Sachin196267/traffic-violation-system/raw/refs/heads/main/runs/idd_final/weights/best.pt"
curl.exe --fail -L -o models/helmet_yolo11.pt "https://github.com/Sachin196267/traffic-violation-system/raw/refs/heads/main/runs/helmet_nohelmet_final/weights/best.pt"
Get-FileHash models/road_objects_yolo11s.pt, models/helmet_yolo11.pt -Algorithm SHA256
```

```text
4576ed4336886501eb2088e2a35b9c6329387b41e3440c27fb173a89a1c2df36  road_objects_yolo11s.pt
f459edc80c90ec3d11f6e3758746303be0694882c5ef80465d19405c33edb15a  helmet_yolo11.pt
```

These URLs follow upstream `main`; hashes identify the reviewed files even if upstream changes.
A mismatch should be investigated before loading the file. Use weights only from trusted sources.

## Plate detection and OCR

First use downloads the required models into the folders below. Subsequent runs reuse the local
files. General OCR is the default in the CLI, app and direct plate loader. India-trained OCR is
opt-in with `--indian-ocr` or **Indian research model** in the app.

| Purpose | Model / source | Local folder |
|---|---|---|
| Plate boxes | `yolo-v9-s-608-license-plate-end2end`, [Open Image Models](https://github.com/ankandrew/open-image-models) | `models/plate_detector/` |
| General OCR | `cct-s-v2-global-model`, [Fast Plate OCR](https://github.com/ankandrew/fast-plate-ocr) | `models/plate_ocr/` |
| Indian OCR | [subash1652007/indian-plate-ocr](https://huggingface.co/subash1652007/indian-plate-ocr), fine-tuned TrOCR | `models/indian_ocr/trocr_plate/` |

Open Image Models and Fast Plate OCR declare MIT licences for their code. Model/training-data
terms must be considered separately before redistributing weights or using them beyond this
submission. General OCR uses ONNX Runtime CPU inference and ten character slots for Latin
letters/digits. It cannot read Devanagari.

The Indian model card restricts its fine-tuned TrOCR weights to **non-commercial research and
education**. Its author describes Indian-format plates as the intended domain and warns about
two-line, blurred, small and occluded plates. This project uses only the TrOCR reader, not that
repository's YOLO plate detector or format-correction pipeline. The reader is downloaded at
revision `82232c6220919c8c60d148ad74eb13dbea37e260`, retaining configuration/tokenizer files.
Neither OCR backend supports non-Latin scripts. The optional model has not been independently
evaluated on this project's images.

Local SHA-256 values (paths relative to `models/`):

```text
2b878b38d9aa07b6ddc3ea75c4ffcb39869bc5c218e0a14002f60ab2f7b0be9a  plate_detector/yolo-v9-s-608-license-plates-end2end.onnx
384bbbd2cea3ef54761d3df70822ef3a349ee1a112aeafddbe0e3ba06bc6e47b  plate_ocr/cct_s_v2_global.onnx
0335c74a305173bb6f393efed0fde03cadeaa0b649ed8e19f431016d8232d0a6  plate_ocr/cct_s_v2_global_plate_config.yaml
e6b46417baadb91d391358045757b58b4303ec74df1772178e3e923ed91bd3c3  indian_ocr/trocr_plate/model.safetensors
```

Install Python dependencies before the first run. Complete one run with each intended OCR choice
while online before presenting offline; an incomplete cache can still require a download.
Keep weights and their companion files together. Missing/corrupt models should be restored
from their credited source rather than replaced with an unrelated similarly named model.

