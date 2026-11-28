import streamlit as st
import cv2
import time
import tempfile
import os
import pandas as pd

from datetime import datetime
from queue_engine import QueueAnalyzer, load_model


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="AI Smart Queue Detector",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# 2. CUSTOM CSS - DARK PROFESSIONAL THEME
# ==========================================

st.markdown("""
<style>

.stApp {
    background: linear-gradient(
        135deg,
        #080e1b,
        #101d33,
        #0b1425
    );
    color: #f8fafc;
}

[data-testid="stHeader"] {
    background: transparent;
}

[data-testid="stSidebar"] > div:first-child {
    background: #101b2e;
    border-right: 1px solid #263b59;
}

.block-container {
    max-width: 1450px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

h1, h2, h3, p, label {
    color: #f1f5f9 !important;
}

.dashboard-title {
    font-size: 34px;
    font-weight: 800;
    color: #38bdf8;
    letter-spacing: -1px;
}

.dashboard-subtitle {
    color: #94a3b8;
    font-size: 14px;
    margin-bottom: 25px;
}

.section-title {
    font-size: 23px;
    font-weight: 750;
    color: #e2e8f0;
    margin-top: 22px;
    margin-bottom: 18px;
}

[data-testid="stMetric"] {
    background: linear-gradient(
        145deg,
        #172b46,
        #122139
    );
    border: 1px solid #294568;
    border-radius: 15px;
    padding: 20px;
    min-height: 115px;
}

[data-testid="stMetricLabel"] {
    color: #bfdbfe;
}

[data-testid="stMetricValue"] {
    color: #60c5ff;
    font-weight: 800;
}

div.stButton > button {
    background: linear-gradient(
        90deg,
        #2563eb,
        #0ea5e9
    );
    color: white;
    border: none;
    border-radius: 12px;
    min-height: 48px;
    font-weight: 750;
    font-size: 16px;
    width: 100%;
}

div.stButton > button:hover {
    background: #1d4ed8;
    color: white;
    border: none;
}

[data-testid="stFileUploader"] {
    background: #152640;
    border: 1px solid #294568;
    border-radius: 14px;
    padding: 15px;
}

[data-testid="stImage"] {
    border: 1px solid #294568;
    border-radius: 14px;
    overflow: hidden;
}

[data-testid="stExpander"] {
    background: #14243b;
    border: 1px solid #294568;
    border-radius: 12px;
}

.status-box {
    background: #173c36;
    border: 1px solid #16a34a;
    color: #bbf7d0;
    padding: 16px;
    border-radius: 12px;
    font-weight: 600;
}

hr {
    border-color: #294568;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. SESSION STATE
# ==========================================

if "events" not in st.session_state:
    st.session_state.events = []

if "running" not in st.session_state:
    st.session_state.running = False


# ==========================================
# 4. DASHBOARD HEADER
# ==========================================

header1, header2 = st.columns([4, 1])

with header1:

    st.markdown(
        '<div class="dashboard-title">'
        '🧠 AI Smart Queue Detector'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="dashboard-subtitle">'
        'Intelligent Queue Monitoring | YOLOv8 People Detection '
        '| Real-Time Analytics'
        '</div>',
        unsafe_allow_html=True
    )

with header2:

    st.success("● SYSTEM READY")


# ==========================================
# 5. SIDEBAR MONITORING SETUP
# ==========================================

with st.sidebar:

    st.header("⚙️ Monitoring Setup")

    site = st.selectbox(
        "Facility Type",
        ["Hospital", "Railway Station"]
    )

    zone = st.selectbox(
        "Queue Zone",
        [
            "Registration / OPD",
            "Pharmacy",
            "Billing / Ticket Counter",
            "Platform Entry",
            "General Queue"
        ]
    )

    source = st.radio(
        "Video Source",
        ["Upload video", "Webcam"]
    )

    service_rate = st.number_input(
        "People served per minute",
        min_value=0.2,
        max_value=30.0,
        value=2.0,
        step=0.2
    )

    st.divider()

    st.subheader("📷 Camera Settings")

    with st.expander("Advanced Camera Settings"):

        roi_x1 = st.slider(
            "ROI Left",
            0.0, 0.8, 0.05, 0.01
        )

        roi_y1 = st.slider(
            "ROI Top",
            0.0, 0.8, 0.15, 0.01
        )

        roi_x2 = st.slider(
            "ROI Right",
            0.2, 1.0, 0.95, 0.01
        )

        roi_y2 = st.slider(
            "ROI Bottom",
            0.2, 1.0, 0.95, 0.01
        )

    st.info(
        "Position the camera above or diagonally facing "
        "the queue for better detection."
    )


# ==========================================
# 6. MONITORING CONFIGURATION
# ==========================================

st.markdown(
    '<div class="section-title">'
    '⚙️ Monitoring Configuration'
    '</div>',
    unsafe_allow_html=True
)

config1, config2 = st.columns(2)

with config1:

    confidence = st.slider(
        "Detection Confidence",
        min_value=0.10,
        max_value=0.90,
        value=0.35,
        step=0.05
    )

    st.caption(
        f"Current confidence: {confidence:.2f}"
    )

with config2:

    threshold = st.number_input(
        "Congestion Threshold (People)",
        min_value=1,
        max_value=200,
        value=15
    )

    st.caption(
        f"Alert when queue reaches {threshold} people"
    )


# ==========================================
# 7. LIVE MONITORING AREA
# ==========================================

st.markdown(
    '<div class="section-title">'
    '📹 Live Monitoring'
    '</div>',
    unsafe_allow_html=True
)

st.caption(
    "YOLOv8 detects people inside the selected queue region."
)

frame_box = st.empty()

frame_box.markdown("""
<div style="
    background:#111c30;
    border:1px solid #294568;
    border-radius:14px;
    padding:45px 15px;
    text-align:center;
">
    <h2 style="color:#60a5fa;">📹 Video Preview</h2>
    <p style="color:#94a3b8;">
        Upload a video or connect your webcam
        to start AI monitoring.
    </p>
    <p style="color:#38bdf8;">
        YOLOv8 detection preview will appear here.
    </p>
</div>
""", unsafe_allow_html=True)


# ==========================================
# 8. STATUS MESSAGE
# ==========================================

status_box = st.empty()

status_box.info(
    "🔵 Frontend ready. Waiting for video input."
)


# ==========================================
# 9. QUEUE ANALYTICS
# ==========================================

st.markdown(
    '<div class="section-title">'
    '📊 Queue Analytics'
    '</div>',
    unsafe_allow_html=True
)

col1, col2, col3, col4 = st.columns(4)

m1 = col1.empty()
m2 = col2.empty()
m3 = col3.empty()
m4 = col4.empty()


def dashboard(count, wait, density, fps, alert):

    m1.metric(
        "👥 People in Queue",
        count
    )

    m2.metric(
        "⏱️ Estimated Wait",
        f"{wait:.1f} min"
    )

    m3.metric(
        "📈 Queue Load",
        density
    )

    m4.metric(
        "⚡ Processing Speed",
        f"{fps:.1f} FPS"
    )

    if alert:

        status_box.error(
            f"🚨 HIGH CONGESTION: {count} people detected!"
        )

    else:

        status_box.success(
            "✅ Queue level is within the configured threshold."
        )


# ==========================================
# 10. VIDEO PROCESSING FUNCTION
# ==========================================

def process(
    cap,
    analyzer,
    confidence,
    service_rate,
    threshold,
    site,
    zone,
    roi
):

    st.session_state.running = True

    frame_no = 0

    status_box.info(
        "🟢 YOLO Detection Active — Processing video..."
    )

    try:

        while True:

            ok, frame = cap.read()

            if not ok:
                break

            frame_no += 1

            start_time = time.time()

            h, w = frame.shape[:2]

            # ROI coordinates

            x1 = int(w * roi[0])
            y1 = int(h * roi[1])

            x2 = int(w * roi[2])
            y2 = int(h * roi[3])

            # YOLO analysis

            result = analyzer.analyze(
                frame,
                confidence,
                (x1, y1, x2, y2)
            )

            elapsed = max(
                time.time() - start_time,
                0.001
            )

            fps = 1 / elapsed

            count = result["count"]

            wait = count / service_rate

            if count >= threshold:

                density = "High"

            elif count >= threshold * 0.6:

                density = "Moderate"

            else:

                density = "Low"

            alert = count >= threshold

            # Update dashboard metrics

            dashboard(
                count,
                wait,
                density,
                fps,
                alert
            )

            # Display YOLO output

            frame_box.image(
                cv2.cvtColor(
                    result["frame"],
                    cv2.COLOR_BGR2RGB
                ),
                channels="RGB",
                use_container_width=True
            )

            # Save event history

            if frame_no % 15 == 0:

                st.session_state.events.append({

                    "timestamp": datetime.now().isoformat(
                        timespec="seconds"
                    ),

                    "facility": site,

                    "zone": zone,

                    "people": count,

                    "estimated_wait_min": round(
                        wait, 1
                    ),

                    "queue_load": density,

                    "alert": alert

                })

            time.sleep(0.01)

        if frame_no > 0:

            status_box.success(
                "✅ YOLO Detection Completed Successfully!"
            )

        else:

            status_box.warning(
                "⚠️ No video frames received. "
                "Please check your video source."
            )

    except Exception as e:

        status_box.error(
            f"❌ YOLO Detection Error: {e}"
        )

    finally:

        cap.release()

        st.session_state.running = False


# ==========================================
# 11. START AI ANALYSIS
# ==========================================

st.divider()

st.markdown(
    '<div class="section-title">'
    '🎬 Start AI Analysis'
    '</div>',
    unsafe_allow_html=True
)

if source == "Upload video":

    uploaded = st.file_uploader(
        "Upload MP4 / AVI / MOV Video",
        type=["mp4", "avi", "mov", "mkv"]
    )

    if uploaded is not None:

        st.caption(
            f"Selected video: {uploaded.name}"
        )

    start_btn = st.button(
        "▶ Start AI Analysis",
        type="primary",
        disabled=uploaded is None,
        use_container_width=True
    )

    if start_btn and uploaded:

        suffix = (
            os.path.splitext(uploaded.name)[1]
            or ".mp4"
        )

        path = None

        try:

            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=suffix
            ) as f:

                f.write(uploaded.getvalue())

                path = f.name

            with st.spinner(
                "Loading YOLOv8 detection model..."
            ):

                analyzer = QueueAnalyzer(load_model())

            cap = cv2.VideoCapture(path)

            if not cap.isOpened():

                st.error(
                    "Unable to open uploaded video."
                )

                cap.release()

            else:

                process(
                    cap,
                    analyzer,
                    confidence,
                    service_rate,
                    threshold,
                    site,
                    zone,
                    (roi_x1, roi_y1, roi_x2, roi_y2)
                )

        except Exception as e:

            st.error(
                f"Processing error: {e}"
            )

        finally:

            if path and os.path.exists(path):

                os.remove(path)


# ==========================================
# 12. WEBCAM MODE
# ==========================================

else:

    st.warning(
        "Allow camera permission on your laptop "
        "before starting webcam monitoring."
    )

    start_btn = st.button(
        "▶ Start Webcam Analysis",
        type="primary",
        use_container_width=True
    )

    if start_btn:

        cap = None

        try:

            with st.spinner(
                "Loading YOLOv8 detection model..."
            ):

                analyzer = QueueAnalyzer(load_model())

            cap = cv2.VideoCapture(0)

            if not cap.isOpened():

                st.error(
                    "Unable to access webcam. "
                    "Check camera permissions."
                )

                cap.release()

            else:

                process(
                    cap,
                    analyzer,
                    confidence,
                    service_rate,
                    threshold,
                    site,
                    zone,
                    (roi_x1, roi_y1, roi_x2, roi_y2)
                )

        except Exception as e:

            if cap is not None:
                cap.release()

            st.error(
                f"Webcam error: {e}"
            )


# ==========================================
# 13. QUEUE EVENT HISTORY
# ==========================================

st.divider()

st.markdown(
    '<div class="section-title">'
    '📋 Queue Event History'
    '</div>',
    unsafe_allow_html=True
)

if st.session_state.events:

    df = pd.DataFrame(
        st.session_state.events
    )

    st.dataframe(
        df.tail(100),
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "⬇ Download Event Log (CSV)",
        df.to_csv(index=False).encode("utf-8"),
        file_name="queue_events.csv",
        mime="text/csv",
        use_container_width=True
    )

else:

    st.info(
        "Queue events will appear here "
        "during video analysis."
    )


# ==========================================
# 14. WAITING TIME INFORMATION
# ==========================================

with st.expander(
    "ℹ️ How Waiting Time Is Calculated"
):

    st.write(
        "Estimated Waiting Time = "
        "People detected in queue / "
        "People served per minute."
    )

    st.write(
        "This is an operational estimate, "
        "not a guaranteed waiting time."
    )


# ==========================================
# 15. PRIVACY AND RESPONSIBLE AI
# ==========================================

with st.expander(
    "🔐 Privacy and Responsible AI"
):

    st.write(
        "This prototype detects and counts people. "
        "It does not identify individuals "
        "or perform face recognition."
    )

    st.write(
        "Process camera feeds only with appropriate "
        "authorization, signage, retention controls "
        "and institutional approval."
    )


# ==========================================
# 16. FOOTER
# ==========================================

st.divider()

st.markdown(
    """
    <div style="
        text-align:center;
        color:#94a3b8;
        padding:15px;
        font-size:13px;
    ">
        🧠 AI Smart Queue Detector |
        Powered by YOLOv8 and Streamlit
        <br>
        Intelligent Queue Monitoring System
    </div>
    """,
    unsafe_allow_html=True
)