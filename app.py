import os
import sys
import types

os.environ["YOLO_AUTOINSTALL"] = "false"

try:
    import lap  # noqa: F401
except ImportError:
    _lap_stub = types.ModuleType("lap")
    _lap_stub.__version__ = "0.5.12"

    def _lapjv(cost, extend_cost=False, cost_limit=float("inf"), return_cost=False):
        import numpy as np
        from scipy.optimize import linear_sum_assignment

        cost_arr = np.asarray(cost, dtype=float)
        if cost_arr.size == 0:
            ex, ey = np.empty(0, dtype=int), np.empty(0, dtype=int)
            return (0.0, ex, ey) if return_cost else (ex, ey)

        if extend_cost and cost_limit < float("inf"):
            r, c = cost_arr.shape
            pad = np.full((r + c, c + r), cost_limit / 2.0, dtype=float)
            pad[:r, :c] = cost_arr
            cost_arr = pad

        ri, ci = linear_sum_assignment(cost_arr)
        rows = len(cost)
        cols = len(cost[0]) if rows and len(cost[0]) else 0
        x = np.full(rows, -1, dtype=int)
        y = np.full(cols, -1, dtype=int)
        for r_i, c_i in zip(ri, ci):
            if r_i < rows and c_i < cols and cost_arr[r_i, c_i] <= cost_limit:
                x[r_i] = c_i
                y[c_i] = r_i

        if return_cost:
            m = np.where(x >= 0)[0]
            total = float(cost_arr[m, x[m]].sum()) if len(m) else 0.0
            return total, x, y
        return x, y

    _lap_stub.lapjv = _lapjv
    sys.modules["lap"] = _lap_stub

import tempfile
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from ultralytics import YOLO

st.set_page_config(page_title="WorkPulse AI", layout="wide")
st.markdown(
    """
    <style>
        section[data-testid="stSidebar"] {width: 265px !important;}
        .block-container {padding-top: 1rem; padding-bottom: 1rem; max-width: 100%;}
        div[data-testid="stMetricValue"] {font-size: 1.35rem;}
    </style>
    """,
    unsafe_allow_html=True,
)
st.subheader("WorkPulse AI — Active / Deactive Time")

if "detecting" not in st.session_state:
    st.session_state.detecting = False


@st.cache_resource
def get_model():
    return YOLO("yolo11n.pt")


def fmt_time(sec: float, unit: str) -> str:
    sec = max(0.0, float(sec))
    if unit == "Minutes":
        return f"{sec / 60:.2f}m"
    if unit == "Hours":
        return f"{sec / 3600:.2f}h"
    return f"{sec:.1f}s"


def clip_box(box, scale: float, pad: int, w: int, h: int) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = map(float, box)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    hw = ((x2 - x1) * scale) / 2 + pad
    hh = ((y2 - y1) * scale) / 2 + pad
    nx1 = max(0, min(w - 1, int(round(cx - hw))))
    ny1 = max(0, min(h - 1, int(round(cy - hh))))
    nx2 = max(nx1 + 1, min(w, int(round(cx + hw))))
    ny2 = max(ny1 + 1, min(h, int(round(cy + hh))))
    return nx1, ny1, nx2, ny2


def draw_label_badge(img, text: str, x1: int, y1: int, bg_color: tuple[int, int, int], font_scale: float):
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = max(2, int(round(font_scale * 2.2)))
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    pad_x, pad_y = 8, 6
    box_w = tw + pad_x * 2
    box_h = th + baseline + pad_y * 2

    bx1 = max(0, min(img.shape[1] - box_w, x1))
    by1 = y1 - box_h - 4
    if by1 < 0:
        by1 = min(img.shape[0] - box_h, y1 + 6)
    bx2 = min(img.shape[1], bx1 + box_w)
    by2 = min(img.shape[0], by1 + box_h)

    cv2.rectangle(img, (bx1, by1), (bx2, by2), bg_color, -1)
    cv2.putText(
        img,
        text,
        (bx1 + pad_x, by2 - pad_y - baseline // 2),
        font,
        font_scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA,
    )


def is_active_person(pbox, phones, ratio_th: float, dist_th: float) -> bool:
    x1, y1, x2, y2 = pbox
    if max(1.0, x2 - x1) / max(1.0, y2 - y1) < ratio_th:
        return False
    px, py = (x1 + x2) / 2, (y1 + y2) / 2
    for px1, py1, px2, py2 in phones:
        qx, qy = (px1 + px2) / 2, (py1 + py2) / 2
        if float(np.hypot(px - qx, py - qy)) <= dist_th:
            return False
    return True


with st.sidebar:
    st.markdown("**Configure**")
    c1, c2 = st.columns(2)
    if c1.button("Start", type="primary", use_container_width=True):
        st.session_state.detecting = True
    if c2.button("Stop", use_container_width=True):
        st.session_state.detecting = False

    time_unit = st.selectbox("Time Unit", ["Seconds", "Minutes", "Hours"])
    stride = st.number_input("Frame Step", 1, 10, 2)
    ratio_th = st.slider("Active Ratio", 0.40, 1.25, 0.70, 0.05)
    conf_th = st.slider("Confidence", 0.15, 0.85, 0.35, 0.05)
    dist_th = st.slider("Phone Dist (px)", 40, 320, 140, 10)

    st.markdown("**Bounding Box**")
    box_scale = st.slider("Box Scale", 0.70, 2.00, 1.15, 0.05)
    box_pad = st.slider("Box Pad (px)", -40, 150, 15, 5)
    box_thick = st.slider("Box Thick", 1, 12, 4, 1)
    label_scale = st.slider("Label Size", 0.50, 2.00, 0.90, 0.10)

video_file = st.file_uploader("Upload Video", type=["mp4", "avi", "mov"], label_visibility="collapsed")
v_col, s_col = st.columns([2.4, 1.0], gap="medium")
v_slot = v_col.empty()
m_slot = s_col.empty()
t_slot = s_col.empty()
d_slot = s_col.empty()

if st.session_state.detecting and video_file is None:
    st.warning("Upload a video first.")
    st.session_state.detecting = False

elif st.session_state.detecting and video_file is not None:
    model = get_model()
    ext = os.path.splitext(video_file.name)[1].lower() or ".mp4"
    with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
        tmp.write(video_file.getbuffer())
        tmp_path = tmp.name

    cap = cv2.VideoCapture(tmp_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    dt = float(stride) / (fps if fps and fps > 0 else 25.0)

    data: dict[int, dict] = {}
    track_to_person: dict[int, int] = {}
    next_person_num = 1
    idx = 0

    try:
        while cap.isOpened() and st.session_state.detecting:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            idx += 1
            if idx % int(stride) != 0:
                continue

            h, w = frame.shape[:2]
            res = model.track(frame, conf=conf_th, classes=[0, 67], persist=True, verbose=False)
            annotated = frame.copy()
            people, phones = [], []

            if res and res[0].boxes is not None and len(res[0].boxes) > 0:
                b = res[0].boxes
                xyxy = b.xyxy.cpu().numpy()
                cls = b.cls.cpu().numpy().astype(int)
                tids = b.id.cpu().numpy().astype(int) if b.id is not None else np.arange(1, len(xyxy) + 1)
                for box, c_id, tid in zip(xyxy, cls, tids):
                    cbox = clip_box(box, box_scale, box_pad, w, h)
                    if c_id == 67:
                        phones.append(cbox)
                    elif c_id == 0:
                        tid_int = int(tid)
                        if tid_int not in track_to_person:
                            track_to_person[tid_int] = next_person_num
                            next_person_num += 1
                        people.append((cbox, track_to_person[tid_int]))

            act_now = deact_now = 0
            for pbox, pnum in people:
                pname = f"Person {pnum}"
                active = is_active_person(pbox, phones, ratio_th, dist_th)
                status = "Active" if active else "Deactive"
                color = (0, 180, 0) if active else (0, 0, 220)
                act_now += int(active)
                deact_now += int(not active)

                if pnum not in data:
                    data[pnum] = {
                        "_order": pnum,
                        "Person": pname,
                        "Status": status,
                        "Active Sec": 0.0,
                        "Deactive Sec": 0.0,
                    }
                rec = data[pnum]
                rec["Status"] = status
                rec["Active Sec" if active else "Deactive Sec"] += dt

                x1, y1, x2, y2 = pbox
                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, int(box_thick))
                draw_label_badge(annotated, f"{pname}: {status}", x1, y1, color, float(label_scale))

            v_slot.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), channels="RGB", use_container_width=True)

            tot_act = sum(r["Active Sec"] for r in data.values())
            tot_deact = sum(r["Deactive Sec"] for r in data.values())
            with m_slot.container():
                k1, k2, k3 = st.columns(3)
                k1.metric("Total", len(data))
                k2.metric("Active", act_now)
                k3.metric("Deactive", deact_now)
                a1, a2 = st.columns(2)
                a1.metric("Act Time", fmt_time(tot_act, time_unit))
                a2.metric("Deact Time", fmt_time(tot_deact, time_unit))

            if data:
                df = pd.DataFrame(data.values()).sort_values("_order")
                view = pd.DataFrame(
                    {
                        "Person": df["Person"],
                        "Status": df["Status"],
                        "Act": df["Active Sec"].apply(lambda s: fmt_time(s, time_unit)),
                        "Deact": df["Deactive Sec"].apply(lambda s: fmt_time(s, time_unit)),
                    }
                )
                t_slot.dataframe(view, use_container_width=True, hide_index=True, height=220)
    finally:
        cap.release()
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        st.session_state.detecting = False

    if data:
        out_df = pd.DataFrame(data.values()).sort_values("_order").copy()
        out_df["Active"] = out_df["Active Sec"].apply(lambda s: fmt_time(s, time_unit))
        out_df["Deactive"] = out_df["Deactive Sec"].apply(lambda s: fmt_time(s, time_unit))
        out_df = out_df.drop(columns=["_order"])
        d_slot.download_button(
            "Download CSV",
            out_df.to_csv(index=False).encode("utf-8"),
            "workpulse_time.csv",
            "text/csv",
            use_container_width=True,
        )