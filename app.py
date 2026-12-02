import os
import tempfile
import cv2
import pandas as pd
import streamlit as st
from ultralytics import YOLO

st.set_page_config(page_title="WorkPulse AI", page_icon="⚡", layout="wide")

st.markdown(
    """
    <style>
        .stApp { background-color: #f4f7fb; }
        .banner {
            background: linear-gradient(135deg, #0f172a, #1d4ed8, #0284c7);
            padding: 1.2rem 1.6rem; border-radius: 12px; color: #fff; margin-bottom: 1rem;
        }
    </style>
    <div class="banner">
        <h2 style="margin:0;">⚡ WorkPulse AI — Per-Person Active & Deactive Time</h2>
        <p style="margin:0.25rem 0 0; color:#bae6fd;">High-visibility tracking of each person's active vs. deactive duration in hours, minutes, or seconds.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Sidebar Controls
conf_th = st.sidebar.slider("Confidence", 0.15, 0.90, 0.40, 0.05)
stride = st.sidebar.slider("Frame Stride (1 = Every Frame)", 1, 5, 1)
time_unit = st.sidebar.radio("Time Unit", ["Hours", "Minutes", "Seconds"], index=0)
seat_ratio = st.sidebar.slider("Seated Ratio (Height/Width <=)", 0.90, 2.00, 1.35, 0.05)

st.sidebar.markdown("### 🔍 Box & Visibility Settings")
box_thickness = st.sidebar.slider("Box Line Thickness", 2, 10, 5)
box_padding_pct = st.sidebar.slider("Expand Box Size (%)", 0, 30, 8)
font_scale_mult = st.sidebar.slider("Label Text Size", 0.6, 1.5, 0.9, 0.1)


def convert_time(sec: float, unit: str) -> float:
    if unit == "Hours":
        return sec / 3600.0
    if unit == "Minutes":
        return sec / 60.0
    return sec


def near_box(a, b, pad=45) -> bool:
    return not (a[2] + pad < b[0] or a[0] - pad > b[2] or a[3] + pad < b[1] or a[1] - pad > b[3])


def expand_box(x1, y1, x2, y2, w, h, pad_pct):
    if pad_pct <= 0:
        return x1, y1, x2, y2
    bw, bh = x2 - x1, y2 - y1
    dx = int(bw * (pad_pct / 100.0) * 0.5)
    dy = int(bh * (pad_pct / 100.0) * 0.5)
    return max(0, x1 - dx), max(0, y1 - dy), min(w - 1, x2 + dx), min(h - 1, y2 + dy)


def draw_high_vis_label(img, text, x1, y1, bg_color, scale=0.9, thickness=2):
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    pad_x, pad_y = 8, 6
    top = max(0, y1 - th - baseline - pad_y * 2)
    bottom = min(img.shape[0] - 1, max(y1, top + th + baseline + pad_y * 2))
    right = min(img.shape[1] - 1, x1 + tw + pad_x * 2)

    # Dark backing + bright border badge for maximum contrast over any background
    cv2.rectangle(img, (x1, top), (right, bottom), (15, 23, 42), -1)
    cv2.rectangle(img, (x1, top), (right, bottom), bg_color, 2)
    cv2.putText(
        img,
        text,
        (x1 + pad_x, bottom - baseline - pad_y),
        font,
        scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA,
    )


@st.cache_resource
def load_model():
    return YOLO("yolo11n.pt")


model = load_model()
uploaded = st.file_uploader("Upload Any Video", type=["mp4", "avi", "mov", "mkv", "webm"])

video_path, tmp_path = None, None
if uploaded:
    ext = os.path.splitext(uploaded.name)[1] or ".mp4"
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=ext)
    tmp.write(uploaded.read())
    tmp.close()
    video_path = tmp_path = tmp.name
elif os.path.exists("sample_office.mp4"):
    video_path = "sample_office.mp4"

if video_path:
    c1, c2, _ = st.columns([1.2, 1.0, 4.0])
    start = c1.button("▶️ Start", type="primary", use_container_width=True)
    stop = c2.button("⏹️ Stop", use_container_width=True)

    if start:
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        step_sec = (1.0 / fps) * stride

        vid_col, tbl_col = st.columns([1.7, 1.3])
        frame_box = vid_col.empty()
        with tbl_col:
            st.markdown("#### 👤 Each Person Active vs. Deactive Time")
            person_table_box = st.empty()

        people_stats = {}
        raw_idx = 0

        while cap.isOpened() and not stop:
            ret, frame = cap.read()
            if not ret:
                break
            raw_idx += 1
            if (raw_idx - 1) % stride != 0:
                continue

            h, w, _ = frame.shape
            res = model.track(frame, conf=conf_th, classes=[0, 67], persist=True, verbose=False)[0]
            annotated = frame.copy()

            phones = []
            persons = []
            if res.boxes is not None:
                for b in res.boxes:
                    cls_id = int(b.cls[0])
                    coords = tuple(map(int, b.xyxy[0]))
                    if cls_id == 67:
                        phones.append(coords)
                    elif cls_id == 0:
                        tid = int(b.id[0]) if b.id is not None else len(persons) + 1
                        persons.append((tid, coords))

            for tid, (ox1, oy1, ox2, oy2) in persons:
                people_stats.setdefault(tid, {"active_sec": 0.0, "deactive_sec": 0.0, "status": "Deactive"})
                ratio = (oy2 - oy1) / max(1, ox2 - ox1)
                has_phone = any(near_box((ox1, oy1, ox2, oy2), p) for p in phones)

                x1, y1, x2, y2 = expand_box(ox1, oy1, ox2, oy2, w, h, box_padding_pct)

                is_active = (ratio <= seat_ratio) and not has_phone
                if is_active:
                    people_stats[tid]["active_sec"] += step_sec
                    people_stats[tid]["status"] = "Active"
                    color, tag = (34, 197, 94), "ACTIVE"     # Bright Green
                else:
                    people_stats[tid]["deactive_sec"] += step_sec
                    people_stats[tid]["status"] = "Deactive"
                    color, tag = (68, 68, 239), "DEACTIVE"   # High-vis Red-Coral in BGR

                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, box_thickness)
                draw_high_vis_label(
                    annotated,
                    f"Person #{tid} | {tag}",
                    x1,
                    y1,
                    color,
                    scale=font_scale_mult,
                    thickness=max(2, box_thickness // 2),
                )

            frame_box.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), channels="RGB", use_container_width=True)

            if people_stats:
                rows = []
                for pid, st_d in sorted(people_stats.items()):
                    rows.append({
                        "Person": f"Person #{pid}",
                        "Current": st_d["status"],
                        f"Active ({time_unit})": round(convert_time(st_d["active_sec"], time_unit), 4 if time_unit == "Hours" else 2),
                        f"Deactive ({time_unit})": round(convert_time(st_d["deactive_sec"], time_unit), 4 if time_unit == "Hours" else 2),
                    })
                person_table_box.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

        cap.release()
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass

        if people_stats:
            st.success("✅ Done!")
            final_rows = []
            for pid, st_d in sorted(people_stats.items()):
                tot = st_d["active_sec"] + st_d["deactive_sec"]
                pct = (st_d["active_sec"] / tot * 100.0) if tot > 0 else 0.0
                final_rows.append({
                    "Person": f"Person #{pid}",
                    "Active_Hours": round(st_d["active_sec"] / 3600.0, 4),
                    "Deactive_Hours": round(st_d["deactive_sec"] / 3600.0, 4),
                    "Active_Minutes": round(st_d["active_sec"] / 60.0, 2),
                    "Deactive_Minutes": round(st_d["deactive_sec"] / 60.0, 2),
                    "Active_Seconds": round(st_d["active_sec"], 1),
                    "Deactive_Seconds": round(st_d["deactive_sec"], 1),
                    "Active_%": round(pct, 1),
                })
            final_df = pd.DataFrame(final_rows)
            st.dataframe(final_df, hide_index=True, use_container_width=True)
            st.download_button(
                "⬇️ Download Per-Person Report (CSV)",
                data=final_df.to_csv(index=False).encode("utf-8"),
                file_name="workpulse_per_person_hours.csv",
                mime="text/csv",
            )