import streamlit as st
import cv2
import numpy as np
import tempfile
import torch
from ultralytics import YOLO

from utils.alert import trigger_alert
from utils.logger import log_event

# ----------------------------
# Setup
# ----------------------------
st.set_page_config(page_title="Fire & Smoke Detection", layout="wide")

st.title("🔥 Fire & Smoke Detection System")

MODEL_PATH = "models/best.pt"

device = "cuda" if torch.cuda.is_available() else "cpu"
st.sidebar.write(f"Using device: {device}")

model = YOLO(MODEL_PATH)
model.to(device)

# ----------------------------
# Helper Function
# ----------------------------
def process_frame(frame):
    results = model(frame, device=device)

    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0])
            label = model.names[cls]
            conf = float(box.conf[0])

            if conf > 0.6:
                if label.lower() == "fire":
                    trigger_alert(label, conf)
                    log_event(label, conf)

    return results[0].plot()


# ----------------------------
# Sidebar Options
# ----------------------------
option = st.sidebar.selectbox(
    "Select Input Type",
    ["Webcam", "Image", "Video"]
)

# ----------------------------
# IMAGE MODE
# ----------------------------
if option == "Image":
    uploaded_file = st.file_uploader("Upload an image", type=["jpg", "png", "jpeg"])

    if uploaded_file:
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        frame = cv2.imdecode(file_bytes, 1)

        st.image(frame, channels="BGR", caption="Original Image")

        if st.button("Detect"):
            annotated = process_frame(frame)
            st.image(annotated, channels="BGR", caption="Detection Result")


# ----------------------------
# VIDEO MODE
# ----------------------------
elif option == "Video":
    uploaded_file = st.file_uploader("Upload a video", type=["mp4", "avi", "mov"])

    if uploaded_file:
        tfile = tempfile.NamedTemporaryFile(delete=False)
        tfile.write(uploaded_file.read())

        cap = cv2.VideoCapture(tfile.name)
        stframe = st.empty()

        if st.button("Start Video Detection"):
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                frame = cv2.resize(frame, (640, 480))
                annotated = process_frame(frame)

                stframe.image(annotated, channels="BGR")

        cap.release()


# ----------------------------
# WEBCAM MODE
# ----------------------------
elif option == "Webcam":
    st.warning("Click start to access webcam")

    if st.button("Start Webcam"):
        cap = cv2.VideoCapture(0)
        stframe = st.empty()

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.resize(frame, (640, 480))
            annotated = process_frame(frame)

            stframe.image(annotated, channels="BGR")

        cap.release()