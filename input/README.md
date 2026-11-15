# Input assets

Place traffic images/videos here. Large media and app uploads are excluded from Git.
The local files are preserved for demonstration; a source-only submission may omit them.

## Credited Saigon demonstration footage

`saigon_traffic.webm` is a 720p transcode of **Saigon traffic** by **Karel Bilek**, showing
motorbike traffic in Go Vap, Ho Chi Minh City. The source is approximately 47 seconds.
The [Wikimedia Commons file page](https://commons.wikimedia.org/wiki/File:Saigon_traffic-oVbn3HeLDA0.webm)
identifies the author and [CC BY-SA 4.0 licence](https://creativecommons.org/licenses/by-sa/4.0/).

Download from the project directory:

```powershell
New-Item -ItemType Directory -Force input | Out-Null
curl.exe --fail -L -o input/saigon_traffic.webm "https://upload.wikimedia.org/wikipedia/commons/transcoded/c/c6/Saigon_traffic-oVbn3HeLDA0.webm/Saigon_traffic-oVbn3HeLDA0.webm.720p.vp9.webm"
.\.venv\Scripts\python.exe evaluation/extract_frames.py input/saigon_traffic.webm --count 1 --output input/sample_frames
```

The last command recreates a convenient still for an image demonstration. The separately
existing `saigon_frame_1200.jpg` and `results/sample/saigon_traffic_frame*.jpg` are extracted or
annotated derivatives of this footage. Retain author/source/licence attribution and indicate
the extraction/annotation when distributing derivatives; share adapted media under CC BY-SA 4.0.

This is an unlabelled demonstration clip. Training-set overlap has not been independently
excluded and no camera accuracy metric follows from running it.

## Other local assets

`bangalore_traffic.webm` and `results/sample/bangalore_traffic_frame150.jpg` are preserved
existing assets, but their original source/licence is not established in this repository.
Do not include them in a redistributed submission package until provenance and permission
are documented. Use the credited Saigon assets for a reproducible public demonstration.

