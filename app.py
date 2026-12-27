"""
app.py - simple web interface built with Streamlit.

Start it from the project folder with:
    streamlit run app.py
Then open the address it prints (normally http://localhost:8501).
"""

from pathlib import Path
from io import BytesIO
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZipFile

import streamlit as st
import cv2
import numpy as np

from src import settings
from src.config import DetectionConfig
from src.helmet_detector import TrafficDetector
from src.video_analyzer import analyze_image, analyze_video

VIDEO_TYPES = ["mp4", "avi", "mov", "mkv", "webm"]
IMAGE_TYPES = ["jpg", "jpeg", "png", "bmp", "webp"]

st.set_page_config(page_title="Traffic Violation Detection", layout="wide")


def load_detector(enable_plates: bool, use_indian_ocr: bool, config: DetectionConfig) -> TrafficDetector:
    """Keep tracking state private to this browser session and reuse loaded models."""
    options = (enable_plates, use_indian_ocr, config)
    if st.session_state.get("detector_options") != options:
        with st.spinner("Loading detection and OCR models ..."):
            detector = TrafficDetector(enable_plates=enable_plates, use_indian_ocr=use_indian_ocr, config=config)
        st.session_state["traffic_detector"] = detector
        st.session_state["detector_options"] = options
    return st.session_state["traffic_detector"]


def save_upload(uploaded_file, job_id: str) -> Path:
    """Keep each analysis separate, including uploads with identical names."""
    folder = settings.INPUT_FOLDER / "app" / job_id
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / Path(uploaded_file.name).name
    path.write_bytes(uploaded_file.getbuffer())
    return path


def run_settings(mode, enable_plates, ocr_choice, config, frame_step, max_seconds):
    """Snapshot only options used for this analysis, independent of later widget changes."""
    return {
        "input_type": mode.lower(),
        "plate_ocr": (ocr_choice if enable_plates else "Disabled"),
        "frame_step": frame_step if mode == "Video" else None,
        "max_seconds": (max_seconds or None) if mode == "Video" else None,
        "detection_config": config.to_dict(),
    }


def show_summary(summary: dict, saved_files: dict) -> None:
    """Show counts, confidence scores and speed."""
    categories = summary["categories"]
    violations = summary["helmet_violations"]
    is_video = summary["video_info"].get("input_type") == "video"
    count_key = "unique_objects" if is_video else "detections"

    st.subheader("Detection summary")
    # Two shorter rows give the labels room to wrap on narrower screens.
    first_row = st.columns(3)
    first_row[0].metric("Motorcycles", categories["motorcycle"][count_key])
    first_row[1].metric("Riders", categories["rider"][count_key])
    first_row[2].metric("Helmets", categories["helmet"][count_key])
    second_row = st.columns(3)
    second_row[0].metric("No helmet", categories["no_helmet"][count_key])
    second_row[1].metric("Vehicles total", summary["vehicles_total"]["unique_tracked_objects"]
                         if is_video else summary["vehicles_total"]["detections"])
    second_row[2].metric("No-helmet rider candidates",
                         violations["unique_riders_without_helmet"] if is_video
                         else violations["no_helmet_rider_detections"])
    if is_video:
        st.caption("Video counts are estimates based on stable track IDs; missed detections, "
                   "occlusion and ID changes can cause undercounts or double counts. "
                   f"Unique counts exclude tracks seen in fewer than {summary['min_frames_to_count_track']} "
                   "processed frames and detections without track IDs. "
                   "Helmet class counts also require temporal agreement. "
                   "No-helmet candidates require consistent observations linked by a geometric rule.")
        if summary["video_info"].get("tracking_backend") == "box_tracker":
            st.caption("ByteTrack was unavailable; the simpler box tracker was used for this video.")
        if summary["vehicles_total"]["untracked_detections"]:
            st.caption(f"{summary['vehicles_total']['untracked_detections']} vehicle detections "
                       "had no track ID and could not be included in the unique total.")

    table = []
    for name, values in categories.items():
        table.append({
            "Category": name,
            "Unique objects (tracked)": values["unique_objects"] if is_video else "-",
            "Detections (all frames)": values["detections"],
            "Short-lived tracks": values["short_lived_tracks"] if is_video else "-",
            "Conflicting class evidence": values["inconsistent_tracks"] if is_video else "-",
            "Untracked detections": values["untracked_detections"] if is_video else "-",
            "Average model score": values["average_confidence"],
            "Lowest model score": values["min_confidence"],
            "Highest model score": values["max_confidence"],
        })
    st.dataframe(table, hide_index=True, width="stretch")
    st.caption("Model scores describe the model's confidence in its detections; they are not measured accuracy.")
    if categories.get("helmet_uncertain", {}).get("detections"):
        st.caption("Yellow helmet_uncertain boxes have tied helmet/no-helmet predictions. "
                   "They need review and reduce the track's helmet-status agreement.")
    if is_video:
        st.caption(f"No-helmet candidates excluded from the unique count: {violations['short_lived_tracks']} "
                   f"short-lived tracks and {violations['untracked_detections']} untracked detections.")
        st.caption(f"{violations['inconsistent_tracks']} additional candidate tracks had conflicting evidence. "
                   f"At least {violations['min_agreement']:.0%} of a head track's observations must agree "
                   "on no helmet and be linked to a rider or motorcycle to enter the candidate count.")
        with st.expander("Inspect helmet evidence by track"):
            st.dataframe(summary.get("head_assessments", []), hide_index=True, width="stretch")
            st.download_button("Download head assessments (CSV)", saved_files["heads_csv"].read_bytes(),
                               file_name=saved_files["heads_csv"].name, mime="text/csv")

    if summary["video_info"].get("plate_recognition_enabled"):
        st.subheader("Number plates")
        st.caption("Readings marked consistent agree across several analysed frames, but are not "
                   "verified. Check the original crop, especially for distant or blurred plates. "
                   "The OCR supports Latin letters and digits. Format hints are not registration checks.")
        readings = summary.get("plate_readings", [])
        if readings:
            columns = ("plate_id", "text", "status", "frames_seen", "frames_read", "agreeing_frames",
                       "agreement", "mean_ocr_confidence", "alternatives", "ocr_sources")
            st.dataframe([{key: reading.get(key) for key in columns} for reading in readings],
                         hide_index=True, width="stretch")
            with st.expander("Inspect original plate evidence", expanded=True):
                selected = st.selectbox(
                    "Plate track", range(len(readings)),
                    format_func=lambda index: f"Plate {readings[index]['plate_id']}: "
                    f"{readings[index]['text'] or 'unreadable'} ({readings[index]['status']})",
                    key=f"plate_evidence_{saved_files['summary_json'].parent.name}",
                )
                reading = readings[selected]
                relative = reading.get("evidence_crop")
                crop_path = saved_files["summary_json"].parent / relative if relative else None
                if crop_path and crop_path.is_file():
                    st.image(str(crop_path), caption=f"Original crop from source frame {reading['best_frame']} "
                             "(zero-based). Check the visible characters yourself.")
                else:
                    st.info("No original crop was saved for this plate track.")
                st.write({key: reading.get(key) for key in
                          ("format_hint", "vehicle_track_id", "first_frame", "last_frame", "best_box",
                           "model_agreements", "model_comparisons")})
            archive = BytesIO()
            with ZipFile(archive, "w", ZIP_DEFLATED) as zip_file:
                for reading in readings:
                    relative = reading.get("evidence_crop")
                    if relative:
                        crop_path = saved_files["summary_json"].parent / relative
                        if crop_path.is_file():
                            zip_file.write(crop_path, arcname=relative)
            st.download_button("Download original plate crops (ZIP)", archive.getvalue(),
                               file_name=f"{Path(summary['source']).stem}_plate_crops.zip",
                               mime="application/zip")
        else:
            st.info("No number plates detected in the analysed frames.")

    speed = summary["speed"]
    st.write(f"**Frames processed:** {summary['frames_processed']}  |  "
             f"**Detection speed:** {speed['detection_fps']} FPS  |  "
             f"**Overall speed:** {speed['overall_fps']} FPS  |  "
             f"**Time:** {speed['total_seconds']} s")

    col_json, col_csv, col_plates = st.columns(3)
    col_json.download_button("Download summary (JSON)", saved_files["summary_json"].read_bytes(),
                             file_name=saved_files["summary_json"].name, mime="application/json")
    col_csv.download_button("Download all detections (CSV)", saved_files["detections_csv"].read_bytes(),
                            file_name=saved_files["detections_csv"].name, mime="text/csv")
    if summary["video_info"].get("plate_recognition_enabled"):
        col_plates.download_button("Download plate readings (CSV)", saved_files["plates_csv"].read_bytes(),
                                   file_name=saved_files["plates_csv"].name, mime="text/csv")


# ---------------------------------------------------------------------------
# Page layout
# ---------------------------------------------------------------------------
st.title("AI-Based Traffic Violation Detection")
st.write(
    "Detects **motorcycles, riders, vehicles** and **helmet / no-helmet** heads in traffic "
    "and **number plates** in videos and images. A head without a helmet that "
    "is geometrically linked to a rider or motorcycle is marked as a **candidate violation** "
    "and needs human review."
)

with st.sidebar:
    st.header("Settings")
    mode = st.radio("Input type", ["Video", "Image"])
    enable_plates = st.checkbox("Detect and read number plates", value=True,
                                help="Analyses full frames, close-up regions and multiple frames; slower on CPU.")
    ocr_choice = st.selectbox("Plate OCR", ["General model", "Indian research model"],
                              disabled=not enable_plates,
                              help="The Indian model is trained for Indian plates and is for non-commercial research and education only.")
    if enable_plates and ocr_choice == "Indian research model":
        st.caption("Indian OCR weights are for non-commercial research and education only.")
    with st.expander("Camera calibration"):
        defaults = DetectionConfig()
        st.caption("Tune on labelled validation frames from your camera. Higher thresholds usually reduce "
                   "detections; measure their effect on precision and recall. Larger image sizes increase processing time.")
        road_conf = st.slider("Road confidence threshold", 0.05, 0.95, defaults.road_confidence, 0.01)
        helmet_conf = st.slider("Helmet confidence threshold", 0.05, 0.95, defaults.helmet_confidence, 0.01)
        no_helmet_conf = st.slider("No-helmet confidence threshold", 0.05, 0.95, defaults.no_helmet_confidence, 0.01)
        road_imgsz = st.select_slider("Road image size", options=[640, 960, 1280, 1600], value=defaults.road_image_size)
        helmet_imgsz = st.select_slider("Helmet image size", options=[640, 960, 1280, 1600, 1920, 2560], value=defaults.helmet_image_size)
        st.caption("Higher helmet image sizes retain more detail for small heads and take longer to process.")
        nms_iou = st.slider("Box suppression IoU", 0.10, 0.90, defaults.nms_iou, 0.05)
    detection_config = DetectionConfig(road_confidence=road_conf, helmet_confidence=helmet_conf,
                                       no_helmet_confidence=no_helmet_conf, road_image_size=road_imgsz,
                                       helmet_image_size=helmet_imgsz, nms_iou=nms_iou)
    frame_step = st.slider("Process every Nth frame", 1, 10, 1,
                           disabled=mode != "Video",
                           help="Higher = faster, but fewer frames are analysed.")
    max_seconds = st.number_input("Only process the first N seconds (0 = whole video)",
                                  min_value=0, value=0, step=1, disabled=mode != "Video")
    st.caption("Plate analysis uses several model passes per frame and can be slow on a CPU. "
               "Start with a short clip; every frame gives the most observations.")

uploaded = st.file_uploader(
    "Upload a traffic video" if mode == "Video" else "Upload a traffic image",
    type=VIDEO_TYPES if mode == "Video" else IMAGE_TYPES,
    help="Maximum upload size: 500 MB. Choose a file or drag it into the upload area.",
)
current_settings = run_settings(mode, enable_plates, ocr_choice, detection_config, frame_step, max_seconds)

if uploaded is None:
    st.info("Choose a file above, review the settings in the sidebar, then start detection.")

if uploaded is not None:
    # A new upload gets a new ID, even if its filename stays the same.
    upload_key = (mode, uploaded.file_id)
    left, right = st.columns(2)
    with left:
        st.subheader(f"Original {mode.lower()}")
        try:
            if mode == "Video":
                st.video(uploaded)
            else:
                # Preview the same OpenCV-decoded pixels used for inference.
                # Reject malformed data before PIL's optional-format hooks run.
                preview = cv2.imdecode(np.frombuffer(uploaded.getbuffer(), dtype=np.uint8), cv2.IMREAD_COLOR)
                if preview is None or not preview.size:
                    raise ValueError("OpenCV could not decode the image")
                st.image(preview, channels="BGR")
        except (ValueError, OSError, cv2.error) as error:
            st.warning(f"Could not preview this file: {error}. Start detection to check whether OpenCV can decode it.")

    if st.button("Start detection", type="primary", help="Analyze the uploaded file with the current settings."):
        st.session_state.pop("analysis_result", None)
        job_id = uuid4().hex
        try:
            input_path = save_upload(uploaded, job_id)
            detector = load_detector(enable_plates, enable_plates and ocr_choice == "Indian research model",
                                     detection_config)
            output_folder = settings.OUTPUT_FOLDER / "app" / job_id
            results_folder = settings.RESULTS_FOLDER / "app" / job_id
            if mode == "Video":
                progress_bar = st.progress(0.0, text="Processing video ...")
                output_path, report = analyze_video(
                    input_path, detector, output_folder=output_folder,
                    frame_step=frame_step, max_seconds=max_seconds or None,
                    progress_callback=lambda f: progress_bar.progress(f, text=f"Processing ... {f:.0%}"),
                )
                progress_bar.progress(1.0, text="Done")
            else:
                with st.spinner("Detecting ..."):
                    output_path, report = analyze_image(input_path, detector, output_folder=output_folder)
            saved_files = report.save(results_folder)
            st.session_state["analysis_result"] = (upload_key, output_path, report.summary(), saved_files,
                                                    current_settings)
        except (ValueError, RuntimeError, OSError, ImportError, cv2.error) as error:
            st.error(f"Could not process this {mode.lower()}: {error}")
            st.info("Check that the file opens locally, the two YOLO weights are in models/, and the "
                    "requirements are installed in the environment running Streamlit. On first use, "
                    "plate OCR needs internet access to download its weights; disable plates for a quicker check.")

    result = st.session_state.get("analysis_result")
    if result and result[0] == upload_key:
        _, output_path, summary, saved_files, used_settings = result
        if used_settings != current_settings:
            st.warning("Settings changed since this result was generated. Start detection again to apply them.")
        st.caption(f"Results for {summary['source']}. Counts and downloads use the completed run's settings.")
        with st.expander("Settings used for this result"):
            st.json(used_settings)
        if summary["video_info"].get("input_fps_estimated"):
            st.warning("The input did not report a usable FPS. Timing uses an assumed 25 FPS; "
                       "the duration limit and playback timing are approximate.")
        if summary["video_info"].get("ended_before_reported_frame_count"):
            st.warning("Decoding ended before the video's reported frame count. The result covers only "
                       "the decoded frames; check the source file for corruption or codec issues.")
        with right:
            st.subheader(f"Processed {mode.lower()}")
            if mode == "Image":
                st.image(str(output_path))
            elif output_path.suffix == ".webm":
                st.video(str(output_path))
            else:
                st.info("This OpenCV build could not write browser-playable WebM video. "
                        "Download the video below and open it in VLC or Media Player.")
            st.download_button(
                f"Download processed {mode.lower()}", output_path.read_bytes(),
                file_name=output_path.name,
                mime=("image/jpeg" if mode == "Image" else
                      "video/webm" if output_path.suffix == ".webm" else "video/mp4"),
            )
        show_summary(summary, saved_files)

st.divider()
st.caption("University Computer Vision project. Model files: see models/README.md. "
           "Results are for study purposes only and are not legal evidence.")

