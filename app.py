import os

os.environ["YOLO_AUTOINSTALL"] = "false"

import tempfile
import time
import cv2
import pandas as pd
import streamlit as st
from ultralytics import YOLO

# Fallback to scipy linear_sum_assignment if `lap` is not installed in the environment
try:
    import lap  # noqa: F401
except ImportError:
    try:
        from scipy.optimize import linear_sum_assignment
        import ultralytics.trackers.utils.matching as _matching

        def _scipy_linear_assignment(cost_matrix, thresh, use_lap=True):
            if cost_matrix.size == 0:
                return np.empty((0, 2), dtype=int), tuple(range(cost_matrix.shape[0])), tuple(range(cost_matrix.shape[1]))
            import numpy as np

            cost_copy = cost_matrix.copy()
            cost_copy[cost_copy > thresh] = thresh + 1e5
            row_ind, col_ind = linear_sum_assignment(cost_copy)
            valid = cost_copy[row_ind, col_ind] <= thresh
            matches = np.column_stack((row_ind[valid], col_ind[valid]))
            unmatched_a = tuple(i for i in range(cost_matrix.shape[0]) if i not in set(matches[:, 0]) if len(matches) else range(cost_matrix.shape[0]))
            unmatched_b = tuple(j for j in range(cost_matrix.shape[1]) if j not in set(matches[:, 1]) if len(matches) else range(cost_matrix.shape[1]))
            return matches, unmatched_a, unmatched_b

        _matching.linear_assignment = _scipy_linear_assignment
    except Exception:
        pass

st.set_page_config(
    page_title="WorkPulse AI — Workplace Analytics",
    page_icon="📊",
    layout="wide",
)

st.markdown(
    """
    <style>
        .wp-header {
            background: linear-gradient(90deg, #0f172a 0%, #1e3a8a 100%);
            padding: 1.25rem 1.5rem;
            border-radius: 12px;
            color: #ffffff;
            margin-bottom: 1rem;
        }
        .wp-header h1 {
            margin: 0;
            font-size: 1.75rem;
            color: #ffffff;
        }
        .wp-header p {
            margin: 0.25rem 0 0 0;
            color: #cbd5e1;
            font-size: 0.95rem;
        }
    </style>
    <div class="wp-header">
        <h1>WorkPulse AI — Workplace Presence &amp; Posture Analytics</h1>
        <p>Per-person tracking, active/deactive state duration, phone proximity checks, and CSV reporting</p>
    </div>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model(weights_path: str = "yolo11n.pt") -> YOLO:
    return YOLO(weights_path)


def classify_posture_and_activity(person_box, phone_boxes, seated_ratio_th: float, phone_dist_th: float) -> tuple[str, str]:
    x1, y1, x2, y2 = person_box
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    aspect_ratio = bw / bh

    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0

    near_phone = False
    for px1, py1, px2, py2 in phone_boxes:
        pcx = (px1 + px2) / 2.0
        pcy = (py1 + py2) / 2.0
        dist = ((cx - pcx) ** 2 + (cy - pcy) ** 2) ** 0.5
        if dist <= phone_dist_th:
            near_phone = True
            break

    posture = "Seated / Focused" if aspect_ratio >= seated_ratio_th else "Standing / Upright"
    if near_phone:
        status = "Deactive (Phone)"
    elif posture == "Seated / Focused":
        status = "Active"
    else:
        status = "Active (Standing)"

    return posture, status


with st.sidebar:
    st.header("Detection & Analytics Controls")
    conf_th = st.slider("YOLO Confidence Threshold", 0.15, 0.85, 0.35, 0.05)
    seated_ratio_th = st.slider("Seated Aspect Ratio Threshold (w/h)", 0.40, 1.20, 0.70, 0.05)
    phone_dist_th = st.slider("Phone Proximity Threshold (px)", 40, 300, 140, 10)
    frame_stride = st.number_input("Process Every Nth Frame", min_value=1, max_value=10, value=2, step=1)
    run_btn = st.button("Start Analysis", type="primary", use_container_width=True)

uploaded_video = st.file_uploader("Upload workplace video (MP4, AVI, MOV)", type=["mp4", "avi", "mov"])

col_video, col_stats = st.columns([1.4, 1.0])
video_placeholder = col_video.empty()
kpi_placeholder = col_stats.empty()
table_placeholder = col_stats.empty()
download_placeholder = st.empty()

if run_btn and uploaded_video is not None:
    model = load_model("yolo11n.pt")

    suffix = os.path.splitext(uploaded_video.name)[1] or ".mp4"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_file:
        tmp_file.write(uploaded_video.getbuffer())
        tmp_path = tmp_file.name

    cap = cv2.VideoCapture(tmp_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        fps = 25.0

    person_records: dict[int, dict] = {}
    frame_idx = 0
    last_ts = time.time()

    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame_idx += 1
            if frame_idx % int(frame_stride) != 0:
                continue

            now = time.time()
            dt = max(0.0, min(now - last_ts, 2.0))
            last_ts = now

            res = model.track(frame, conf=conf_th, classes=[0, 67], persist=True, verbose=False)
            annotated = frame.copy()

            phones = []
            people = []

            if res and res[0].boxes is not None and len(res[0].boxes) > 0:
                boxes = res[0].boxes
                xyxy_list = boxes.xyxy.cpu().numpy()
                cls_list = boxes.cls.cpu().numpy().astype(int)
                ids_list = boxes.id.cpu().numpy().astype(int) if boxes.id is not None else [None] * len(xyxy_list)

                for box, cls_id, track_id in zip(xyxy_list, cls_list, ids_list):
                    if cls_id == 67:
                        phones.append(box)
                    elif cls_id == 0:
                        people.append((box, track_id))

            active_count = 0
            deactive_count = 0

            for box, track_id in people:
                pid = int(track_id) if track_id is not None else -1
                posture, status = classify_posture_and_activity(box, phones, seated_ratio_th, phone_dist_th)

                is_deactive = status.startswith("Deactive")
                if is_deactive:
                    deactive_count += 1
                    color = (0, 0, 220)  # Red in BGR
                else:
                    active_count += 1
                    color = (0, 180, 0)  # Green in BGR

                if pid not in person_records:
                    person_records[pid] = {
                        "Person ID": pid,
                        "Last Posture": posture,
                        "Current Status": status,
                        "Active Seconds": 0.0,
                        "Deactive Seconds": 0.0,
                        "Total Presence Seconds": 0.0,
                    }

                rec = person_records[pid]
                rec["Last Posture"] = posture
                rec["Current Status"] = status
                rec["Total Presence Seconds"] += dt
                if is_deactive:
                    rec["Deactive Seconds"] += dt
                else:
                    rec["Active Seconds"] += dt

                x1, y1, x2, y2 = map(int, box)
                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                label = f"ID {pid} | {status}"
                cv2.putText(
                    annotated,
                    label,
                    (x1, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    color,
                    2,
                )

            for px1, py1, px2, py2 in phones:
                cv2.rectangle(annotated, (int(px1), int(py1)), (int(px2), int(py2)), (255, 165, 0), 2)
                cv2.putText(
                    annotated,
                    "Phone",
                    (int(px1), max(20, int(py1) - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 165, 0),
                    2,
                )

            rgb_frame = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
            video_placeholder.image(rgb_frame, channels="RGB", use_container_width=True)

            with kpi_placeholder.container():
                k1, k2, k3 = st.columns(3)
                k1.metric("Tracked People", len(person_records))
                k2.metric("Active Now", active_count)
                k3.metric("Deactive Now", deactive_count)

            if person_records:
                df = pd.DataFrame(person_records.values()).sort_values("Person ID")
                df_display = df.copy()
                for col in ["Active Seconds", "Deactive Seconds", "Total Presence Seconds"]:
                    df_display[col] = df_display[col].round(1)
                table_placeholder.dataframe(df_display, use_container_width=True, hide_index=True)
    finally:
        cap.release()
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    if person_records:
        final_df = pd.DataFrame(person_records.values()).sort_values("Person ID")
        for col in ["Active Seconds", "Deactive Seconds", "Total Presence Seconds"]:
            final_df[col] = final_df[col].round(2)
        csv_bytes = final_df.to_csv(index=False).encode("utf-8")
        download_placeholder.download_button(
            label="Download WorkPulse Analytics CSV",
            data=csv_bytes,
            file_name="workpulse_ai_analytics.csv",
            mime="text/csv",
        )
elif run_btn and uploaded_video is None:
    st.warning("Please upload a video file first before clicking Start Analysis.")