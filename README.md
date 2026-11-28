# AI Smart Queue Detector — Hospital & Railway Station

A runnable MVP that detects people in video, counts those inside a configurable queue region, estimates waiting time, and flags congestion. It uses YOLOv8n (Ultralytics) and Streamlit.

## Features
- Hospital and railway-station facility profiles and queue-zone labels
- Upload MP4/AVI/MOV video or use a locally connected webcam
- Person detection (COCO class `person`) and queue-region counting
- Adjustable rectangular queue ROI
- Estimated waiting time using a configurable service rate
- Low / Moderate / High queue load and congestion alert
- Event log and CSV export
- No face recognition or identity matching

## Requirements
- Windows 10/11, macOS, or Linux
- Python 3.10 or 3.11 recommended
- 8 GB RAM recommended; CPU works, NVIDIA GPU can improve speed
- Internet for the first run so Ultralytics can download `yolov8n.pt`

## Run on Windows (VS Code)
1. Extract the ZIP.
2. Open the extracted folder in VS Code.
3. Open Terminal → New Terminal and run:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

If PowerShell blocks activation, run:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```
Or skip activation and use `.venv\Scripts\python.exe -m pip install -r requirements.txt` followed by `.venv\Scripts\python.exe -m streamlit run app.py`.

## Run on macOS / Linux
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The browser opens at `http://localhost:8501`.

## Demo flow
1. Select Hospital or Railway Station.
2. Choose the relevant queue zone.
3. Upload a sample video showing a queue, or choose Webcam.
4. Adjust ROI left/top/right/bottom to cover only the queue.
5. Set the counter's approximate service rate and alert threshold.
6. Start analysis. Observe bounding boxes, queue count, wait estimate, congestion state and FPS.
7. Download the CSV event log.

## Important limitations
- This is a prototype/MVP, not a certified safety or crowd-control system.
- Counting accuracy depends on camera angle, occlusion, lighting, crowd density and ROI placement. Overhead or elevated cameras generally work better.
- The current wait estimate assumes a constant service rate and one effective queue. For multiple counters, use per-counter rates and queue assignment.
- It counts detections in each frame; it does not yet provide robust multi-camera identity-free tracking, person re-identification, line/turnstile integration, or calibrated queue-length measurement.
- Webcam capture runs on the machine hosting Streamlit. A remotely hosted deployment cannot access a visitor's local webcam directly.
- Do not use for emergency evacuation decisions without validated sensors, human oversight and formal testing.

## Suggested production upgrades
- Multi-camera RTSP ingestion with camera health monitoring
- ByteTrack/BoT-SORT track IDs and duplicate suppression
- Separate ROI polygons per counter/platform/OPD
- Queue joining and abandonment analytics
- Per-zone service-rate learning and time-of-day forecasting
- Role-based dashboard, database, audit logs and alert integrations
- Edge deployment (NVIDIA Jetson) to keep video on-premises
