import streamlit as st
import cv2
import numpy as np
import tempfile
import torch
from ultralytics import YOLO
from datetime import datetime
import os
import shutil

def clear_outputs_folder():
    folder = "outputs"
    
    if os.path.exists(folder):
        for filename in os.listdir(folder):
            file_path = os.path.join(folder, filename)
            
            try:
                if os.path.isfile(file_path):
                    os.unlink(file_path)  # delete file
                elif os.path.isdir(file_path):
                    shutil.rmtree(file_path)  # delete folder
            except Exception as e:
                print(f"Error deleting {file_path}: {e}")
# ----------------------------
# CONFIG
# ----------------------------


st.set_page_config(page_title="Fire and Somke Detection", layout="wide")

if "initialized" not in st.session_state:
    clear_outputs_folder()
    st.session_state.initialized = True
MODEL_PATH = "models/best.pt"
device = "cuda" if torch.cuda.is_available() else "cpu"

model = YOLO(MODEL_PATH)
model.to(device)

# ----------------------------
# SESSION STATE
# ----------------------------
if "alert" not in st.session_state:
    st.session_state.alert = False

if "snapshots" not in st.session_state:
    st.session_state.snapshots = []

# ----------------------------
# HEADER
# ----------------------------
st.markdown("""
# 🔥 Fire & Smoke Detection System
Real-time AI-powered monitoring system
""")

st.sidebar.title("⚙️ Controls")
option = st.sidebar.selectbox("Select Input", ["Webcam", "Image", "Video"])

start = st.sidebar.button("▶️ Start")
stop = st.sidebar.button("⏹ Stop")

# ----------------------------
# LAYOUT
# ----------------------------
col1, col2 = st.columns([3, 1])

video_placeholder = col1.empty()
info_placeholder = col2.empty()

snapshot_section = st.container()

# ----------------------------
# PROCESS FRAME (UPDATED)
# ----------------------------
def process_frame(frame):
    results = model(frame, device=device)

    detected = False
    label_text = "SAFE"
    conf_val = 0

    detections = []  # store all detections

    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0])
            label = model.names[cls]
            conf = float(box.conf[0])

            if conf > 0.6:
                detections.append({
                    "label": label,
                    "conf": conf
                })

                label_text = label
                conf_val = conf

                if label.lower() == "fire":
                    detected = True

    # Save snapshot ONLY if something detected
    if detections:
        filename = datetime.now().strftime("%H%M%S.jpg")
        path = os.path.join("outputs", filename)
        os.makedirs("outputs", exist_ok=True)
        cv2.imwrite(path, frame)

        st.session_state.snapshots.append({
            "path": path,
            "detections": detections
        })

    st.session_state.alert = detected
    return results[0].plot(), label_text, conf_val


# ----------------------------
# ALERT BANNER
# ----------------------------
def show_alert():
    if st.session_state.alert:
        st.error("🚨 FIRE DETECTED!")
    else:
        st.success("✅ SAFE")


# ----------------------------
# IMAGE MODE
# ----------------------------
if option == "Image":
    file = st.file_uploader("Upload Image", type=["jpg", "png"])

    if file and start:
        file_bytes = np.asarray(bytearray(file.read()), dtype=np.uint8)
        frame = cv2.imdecode(file_bytes, 1)

        annotated, label, conf = process_frame(frame)

        video_placeholder.image(annotated, channels="BGR")

        with info_placeholder:
            show_alert()
            st.metric("Detection", label)
            st.metric("Confidence", f"{conf:.2f}")


# ----------------------------
# VIDEO MODE
# ----------------------------
elif option == "Video":
    file = st.file_uploader("Upload Video", type=["mp4", "avi"])

    if file and start:
        tfile = tempfile.NamedTemporaryFile(delete=False)
        tfile.write(file.read())

        cap = cv2.VideoCapture(tfile.name)

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret or stop:
                break

            frame = cv2.resize(frame, (640, 480))
            annotated, label, conf = process_frame(frame)

            video_placeholder.image(annotated, channels="BGR")

            with info_placeholder:
                show_alert()
                st.metric("Detection", label)
                st.metric("Confidence", f"{conf:.2f}")

        cap.release()


# ----------------------------
# WEBCAM MODE
# ----------------------------
elif option == "Webcam":
    if start:
        cap = cv2.VideoCapture(0)

        while True:
            ret, frame = cap.read()
            if not ret or stop:
                break

            frame = cv2.resize(frame, (640, 480))
            annotated, label, conf = process_frame(frame)

            video_placeholder.image(annotated, channels="BGR")

            with info_placeholder:
                show_alert()
                st.metric("Detection", label)
                st.metric("Confidence", f"{conf:.2f}")

        cap.release()


# ----------------------------
# SNAPSHOT DISPLAY
# ----------------------------
st.markdown("## 📸 Captured Snapshots")

cols = st.columns(5)

recent_snapshots = st.session_state.snapshots[-5:]

for i, snap in enumerate(recent_snapshots):
    with cols[i]:
        st.image(snap["path"], use_container_width=True)

        # Build label text
        info_text = ""
        for d in snap["detections"]:
            if d["label"].lower() == "fire":
                st.markdown(f"🔥 **Fire ({d['conf']:.2f})**")
            else:
                st.markdown(f"🌫️ Smoke ({d['conf']:.2f})")

        st.caption(info_text)