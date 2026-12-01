"""
Motorcycle Helmet Compliance Detection - Streamlit
---------------------------------------------------
Files beside this app:
    helmet_logic.py
    models/helmet_yolo.pt   <- created by train_helmet_detector.py
    models/yolov8n.pt       <- COCO model, used only to find motorcycles

Run:
    streamlit run app.py

Pipeline:
  1. A YOLO detector trained on HEAD boxes ("with / without helmet") finds and
     classifies every head in one step, and ByteTrack gives each head an ID.
  2. Optional: only heads above a detected motorcycle are counted, so
     pedestrians are not reported as violations.
  3. Per-track confidence-weighted voting with hysteresis decides the status.
  4. Evidence is captured only after a violation is confirmed, and is withdrawn
     if the track is later judged to be wearing a helmet.
"""

import os
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
import torch
from ultralytics import YOLO

from helmet_logic import (
    HELMET,
    NO_HELMET,
    TrackVoter,
    ceil32,
    clamp_box,
    evidence_box,
    match_bike,
    observation_score,
    resolve_class_ids,
)


# ============================================================
# 1. PATHS AND CONSTANTS
# ============================================================

ROOT_DIR = Path(__file__).resolve().parent
MODEL_DIR = ROOT_DIR / "models"
EVIDENCE_DIR = ROOT_DIR / "evidence"

HELMET_MODEL_PATH = MODEL_DIR / "helmet_yolo.pt"
BIKE_MODEL_PATH = MODEL_DIR / "yolov8n.pt"
COCO_MOTORCYCLE = 3

EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. STREAMLIT PAGE
# ============================================================

st.set_page_config(
    page_title="Motorcycle Helmet Compliance Detection",
    page_icon="🏍️",
    layout="wide",
)

st.title("🏍️ Motorcycle Helmet Compliance Detection")
st.caption(
    "Upload a traffic video to detect and track riders' heads, classify helmet "
    "status, and capture evidence of confirmed no-helmet riders."
)

missing = [p for p in (HELMET_MODEL_PATH, BIKE_MODEL_PATH) if not p.is_file()]
if missing:
    st.error("Required model file(s) were not found:")
    for p in missing:
        st.code(str(p.relative_to(ROOT_DIR)))
    st.info(
        "Run `python train_helmet_detector.py --data archive.zip` to create "
        "models/helmet_yolo.pt, and put yolov8n.pt in the models folder."
    )
    st.stop()

cuda_available = torch.cuda.is_available()
YOLO_DEVICE = 0 if cuda_available else "cpu"


# ============================================================
# 3. SETTINGS (fixed defaults - no sidebar controls)
# ============================================================

layout_mode = "Horizontal"                        # video left, evidence right
processing_mode = "Accuracy — process every frame"
process_width = 960                               # processing video width
detect_size = 1280                                # detection resolution (long side)
helmet_conf = 0.35                                # head detection confidence
min_head_px = 14                                  # minimum head size (pixels)
only_on_bikes = True                              # only count heads on motorcycles
bike_conf = 0.25                                  # motorcycle confidence
display_fps = 12                                  # dashboard refresh rate
show_confidence = True
show_boxes = True


# ============================================================
# 4. HELPER FUNCTIONS
# ============================================================

def resize_frame(frame: np.ndarray, target_width: int) -> np.ndarray:
    height, width = frame.shape[:2]
    if width <= 0 or height <= 0:
        return frame
    target_height = max(1, int(round(height * target_width / width)))
    interp = cv2.INTER_AREA if target_width < width else cv2.INTER_LINEAR
    return cv2.resize(frame, (target_width, target_height), interpolation=interp)


def format_video_time(frame_number: int, fps: float) -> str:
    seconds = frame_number / fps if fps > 0 else 0
    return f"{int(seconds // 60):02d}:{seconds % 60:05.2f}"


def draw_label(frame, box, label, color):
    x1, y1, x2, y2 = box
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
    label_y = max(y1 - 8, th + 10)
    label_x2 = min(frame.shape[1] - 1, x1 + tw + 10)
    cv2.rectangle(frame, (x1, label_y - th - baseline - 5),
                  (label_x2, label_y + baseline), color, thickness=-1)
    cv2.putText(frame, label, (x1 + 4, label_y - 2), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (255, 255, 255), 2, cv2.LINE_AA)


def render_evidence_gallery(placeholder, evidence_items, max_items: int = 30):
    with placeholder.container():
        if not evidence_items:
            st.info("No confirmed no-helmet riders yet.")
            return
        for rider_id, item in list(evidence_items.items())[-max_items:][::-1]:
            st.image(
                cv2.cvtColor(item["image"], cv2.COLOR_BGR2RGB),
                caption=f"Rider ID {rider_id} · WITHOUT HELMET · Video time {item['timestamp']}",
                use_container_width=True,
            )
            st.caption(f"Evidence file: {item['filename']}")


# ============================================================
# 5. VIDEO UPLOAD
# ============================================================

uploaded_video = st.file_uploader(
    "Upload traffic video", type=["mp4", "mov", "avi", "mkv"],
    help="Select a video containing motorcycle riders.",
)
if uploaded_video is None:
    st.info("Upload a video to start helmet detection.")
    st.stop()

if not st.button("▶ Start video analysis", type="primary", use_container_width=True):
    st.stop()


# ============================================================
# 6. ANALYSIS
# ============================================================

temp_video_path = None
capture = None

try:
    # Fresh model objects per analysis => the tracker always starts clean.
    with st.spinner("Loading models..."):
        helmet_model = YOLO(str(HELMET_MODEL_PATH))
        bike_model = YOLO(str(BIKE_MODEL_PATH)) if only_on_bikes else None
    try:
        HELMET_ID, NO_HELMET_ID = resolve_class_ids(helmet_model.names)
    except ValueError as exc:
        st.error(str(exc))
        st.stop()

    suffix = Path(uploaded_video.name).suffix or ".mp4"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded_video.getbuffer())
        temp_video_path = tmp.name

    capture = cv2.VideoCapture(temp_video_path)
    if not capture.isOpened():
        st.error("OpenCV could not open this video. Try converting it to MP4 (H.264).")
        st.stop()

    source_fps = float(capture.get(cv2.CAP_PROP_FPS))
    if not np.isfinite(source_fps) or source_fps <= 0:
        source_fps = 25.0
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    source_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    source_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if source_width <= 0 or source_height <= 0:
        st.error("The uploaded video has invalid width or height.")
        st.stop()

    processing_height = int(round(source_height * process_width / source_width))
    run_dir = EVIDENCE_DIR / f"{Path(uploaded_video.name).stem}_{time.strftime('%Y%m%d_%H%M%S')}"
    run_dir.mkdir(parents=True, exist_ok=True)

    st.subheader("Video analysis")
    st.caption(
        f"File: {uploaded_video.name} · Source: {source_width}×{source_height} at "
        f"{source_fps:.2f} FPS · Processing: {process_width}×{processing_height}"
    )

    if layout_mode == "Horizontal":
        video_panel, evidence_panel = st.columns([2.2, 1.0], gap="large")
    else:
        video_panel, evidence_panel = st.container(), st.container()

    with video_panel:
        st.markdown("### Processed video")
        video_placeholder = st.empty()
        processing_status = st.empty()
        progress_placeholder = st.empty()
    with evidence_panel:
        st.markdown("### No-helmet evidence")
        violation_metric = st.empty()
        gallery_placeholder = st.empty()

    voter = TrackVoter(window=15, min_obs=5, enter_no=0.65, enter_yes=0.35, confirm_frames=4)
    evidence_by_track = {}
    withdrawn_alerts = 0

    frame_number = 0
    processed_frames = 0
    last_browser_update = 0.0
    last_gallery_state = None
    start_clock = time.perf_counter()
    helmet_count = no_helmet_count = 0

    while True:
        success, original_frame = capture.read()
        if not success:
            break
        frame_number += 1

        frame = resize_frame(original_frame, process_width)
        H, W = frame.shape[:2]
        imgsz = min(detect_size, ceil32(max(H, W)))

        # --- detection -----------------------------------------------------
        head_result = helmet_model.track(
            source=frame, persist=True, tracker="bytetrack.yaml",
            conf=helmet_conf, imgsz=imgsz, agnostic_nms=True,
            verbose=False, device=YOLO_DEVICE, half=cuda_available,
        )[0]

        bike_boxes = []
        if bike_model is not None:
            bike_result = bike_model.predict(
                source=frame, classes=[COCO_MOTORCYCLE], conf=bike_conf,
                imgsz=imgsz, verbose=False, device=YOLO_DEVICE, half=cuda_available,
            )[0]
            if bike_result.boxes is not None and len(bike_result.boxes):
                bike_boxes = [tuple(map(float, b)) for b in bike_result.boxes.xyxy.cpu().numpy()]

        # --- pass 1: collect heads, vote, capture/withdraw evidence ---------
        detections = []
        hb = head_result.boxes
        if hb is not None and hb.id is not None and len(hb):
            xyxy = hb.xyxy.cpu().numpy()
            ids = hb.id.cpu().numpy().astype(int)
            classes = hb.cls.cpu().numpy().astype(int)
            confs = hb.conf.cpu().numpy()

            for box, track_id, cls_id, conf in zip(xyxy, ids, classes, confs):
                x1, y1, x2, y2 = clamp_box(box, W, H)
                if (x2 - x1) < min_head_px or (y2 - y1) < min_head_px:
                    continue

                bike_idx = None
                if bike_model is not None:
                    bike_idx = match_bike((x1, y1, x2, y2), bike_boxes)
                    if bike_idx is None:
                        continue

                track_id = int(track_id)
                voter.update(track_id, observation_score(cls_id == NO_HELMET_ID, float(conf)))
                status = voter.status(track_id)

                if voter.is_confirmed_violation(track_id) and track_id not in evidence_by_track:
                    bike_box = bike_boxes[bike_idx] if bike_idx is not None else None
                    ex1, ey1, ex2, ey2 = evidence_box((x1, y1, x2, y2), bike_box, W, H)
                    crop = frame[ey1:ey2, ex1:ex2].copy()  # frame is still un-drawn here
                    if crop.size > 0:
                        cv2.rectangle(crop, (x1 - ex1, y1 - ey1), (x2 - ex1, y2 - ey1), (0, 0, 255), 2)
                        filename = f"rider_{track_id}_frame_{frame_number}.jpg"
                        path = run_dir / filename
                        cv2.imwrite(str(path), crop)
                        evidence_by_track[track_id] = {
                            "image": crop,
                            "timestamp": format_video_time(frame_number, source_fps),
                            "filename": filename,
                            "path": str(path),
                            "frame": frame_number,
                        }
                elif status == HELMET and track_id in evidence_by_track:
                    # Later frames say this rider wears a helmet: withdraw the alert.
                    try:
                        os.remove(evidence_by_track[track_id]["path"])
                    except OSError:
                        pass
                    del evidence_by_track[track_id]
                    withdrawn_alerts += 1

                detections.append((track_id, (x1, y1, x2, y2), status, float(conf)))

        # --- pass 2: draw ---------------------------------------------------
        if show_boxes:
            for track_id, box, status, conf in detections:
                if status == NO_HELMET:
                    label, color = "Without Helmet", (0, 0, 255)
                elif status == HELMET:
                    label, color = "With Helmet", (0, 200, 0)
                else:
                    label, color = "Analyzing...", (0, 220, 255)
                text = f"ID {track_id}: {label}"
                if show_confidence:
                    text += f" ({conf:.0%})"
                draw_label(frame, box, text, color)

        helmet_count, no_helmet_count = voter.counts()
        cv2.rectangle(frame, (8, 8), (390, 112), (0, 0, 0), thickness=-1)
        cv2.putText(frame, f"With Helmet: {helmet_count}", (20, 43),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.putText(frame, f"Without Helmet: {no_helmet_count}", (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2, cv2.LINE_AA)

        processed_frames += 1

        # --- dashboard updates ---------------------------------------------
        now = time.perf_counter()
        if now - last_browser_update >= 1.0 / max(display_fps, 1) or frame_number == 1:
            video_placeholder.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
                                    channels="RGB", use_container_width=True)
            elapsed = max(time.perf_counter() - start_clock, 0.001)
            processing_status.caption(
                f"Source frame: {frame_number:,} / {total_frames:,} · "
                f"Processed FPS: {processed_frames / elapsed:.1f} · "
                f"Confirmed violations: {len(evidence_by_track)}"
            )
            if total_frames > 0:
                progress_placeholder.progress(min(frame_number / total_frames, 1.0))
            last_browser_update = now

        gallery_state = tuple(evidence_by_track.keys())
        if gallery_state != last_gallery_state:
            violation_metric.metric("Confirmed no-helmet riders", len(evidence_by_track))
            render_evidence_gallery(gallery_placeholder, evidence_by_track)
            last_gallery_state = gallery_state

        # --- real-time catch-up --------------------------------------------
        if processing_mode.startswith("Real-time"):
            lag = int((time.perf_counter() - start_clock) * source_fps) - frame_number
            if lag >= 2:
                for _ in range(min(lag, 3)):
                    if not capture.grab():
                        break
                    frame_number += 1

    # ========================================================
    # 7. FINAL RESULTS
    # ========================================================

    progress_placeholder.progress(1.0)
    average_fps = processed_frames / max(time.perf_counter() - start_clock, 0.001)

    st.success("Video analysis completed.")
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Frames processed", f"{processed_frames:,}")
    m2.metric("Riders with helmet", helmet_count)
    m3.metric("Confirmed without helmet", len(evidence_by_track))
    m4.metric("Alerts withdrawn", withdrawn_alerts)
    m5.metric("Average processing FPS", f"{average_fps:.1f}")

    if evidence_by_track:
        st.subheader("Download violation evidence")
        st.dataframe(
            [{"Rider ID": rid, "Classification": "Without Helmet",
              "Video timestamp": it["timestamp"], "Frame": it["frame"], "Image": it["filename"]}
             for rid, it in evidence_by_track.items()],
            use_container_width=True, hide_index=True,
        )
        for rid, it in evidence_by_track.items():
            try:
                with open(it["path"], "rb") as fh:
                    st.download_button(
                        label=f"Download Rider {rid} evidence", data=fh.read(),
                        file_name=it["filename"], mime="image/jpeg",
                        key=f"download_evidence_{rid}",
                    )
            except OSError:
                st.warning(f"Could not read evidence image for Rider ID {rid}.")
    else:
        st.info("No confirmed no-helmet riders in this video.")

    st.caption(
        "Review captured evidence before acting on it. A person who changes tracking ID "
        "(e.g. after being hidden behind another vehicle) can be counted more than once. "
        "Accuracy mode processes every frame but may run slower than the source video."
    )

finally:
    if capture is not None:
        capture.release()
    if temp_video_path and os.path.exists(temp_video_path):
        try:
            os.remove(temp_video_path)
        except OSError:
            pass