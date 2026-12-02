# WorkPulse AI

Real-time computer vision dashboard built with **Ultralytics YOLO**, **OpenCV**, **Pandas**, and **Streamlit** to track per-person **Active** and **Deactive** durations across video feeds in hours, minutes, or seconds.

## Features
- **Multi-Person Tracking:** Assigns persistent IDs (`Person #1`, `Person #2`, ...) across frames.
- **Activity & Context Signals:** Evaluates bounding-box aspect ratio (seated vs. standing) and nearby phone detections.
- **Flexible Time Units & Export:** Toggle display units (`Hours`, `Minutes`, `Seconds`) and export per-person CSV summaries.

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py