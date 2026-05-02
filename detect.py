import cv2
import os
import torch
from datetime import datetime
from ultralytics import YOLO

from utils.alert import trigger_alert
from utils.logger import log_event

MODEL_PATH = "models/best.pt"

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

model = YOLO(MODEL_PATH)
model.to(device)


# ----------------------------
# Common Utilities
# ----------------------------
def save_snapshot(frame):
    os.makedirs("outputs", exist_ok=True)
    filename = datetime.now().strftime("%Y%m%d_%H%M%S.jpg")
    cv2.imwrite(os.path.join("outputs", filename), frame)


def process_results(results, frame):
    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0])
            label = model.names[cls]
            conf = float(box.conf[0])

            if conf > 0.6:
                print(f"{label} detected ({conf:.2f})")

                if label.lower() == "fire":
                    trigger_alert(label, conf)
                    log_event(label, conf)
                    save_snapshot(frame)

    return results[0].plot()


# ----------------------------
# Image Detection
# ----------------------------
def detect_image(image_path):
    frame = cv2.imread(image_path)

    results = model(frame, device=device)
    annotated = process_results(results, frame)

    cv2.imshow("🔥 Image Detection", annotated)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


# ----------------------------
# Video Detection
# ----------------------------
def detect_video(video_path):
    cap = cv2.VideoCapture(video_path)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.resize(frame, (640, 480))

        results = model(frame, device=device)
        annotated = process_results(results, frame)

        cv2.imshow("🔥 Video Detection", annotated)

        if cv2.waitKey(1) & 0xFF == 27:
            break

    cap.release()
    cv2.destroyAllWindows()


# ----------------------------
# Webcam Detection
# ----------------------------
def detect_webcam():
    cap = cv2.VideoCapture(0)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.resize(frame, (640, 480))

        results = model(frame, device=device)
        annotated = process_results(results, frame)

        cv2.imshow("🔥 Webcam Detection", annotated)

        if cv2.waitKey(1) & 0xFF == 27:
            break

    cap.release()
    cv2.destroyAllWindows()


# ----------------------------
# Main Entry
# ----------------------------
def run_detection(source_type="webcam", path=None):
    if source_type == "image":
        detect_image(path)

    elif source_type == "video":
        detect_video(path)

    elif source_type == "webcam":
        detect_webcam()

    else:
        print("Invalid source type!")