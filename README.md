# 🔥 Fire & Smoke Detection System

An AI-powered Fire and Smoke Detection System built using Computer Vision and Deep Learning.  
The system can detect **fire** and **smoke** from:

- 📷 Webcam feed
- 🎥 Video files
- 🖼️ Images

It performs:
- Real-time detection
- Bounding box visualization
- Confidence score prediction
- Alert generation
- Snapshot capture
- Detection logging

---

# 🚀 Features

✅ Fire Detection  
✅ Smoke Detection  
✅ Bounding Box Visualization  
✅ Confidence Score Display  
✅ Image Input Support  
✅ Video Input Support  
✅ Webcam Input Support  
✅ GPU Acceleration (CUDA)  
✅ Snapshot Capture  
✅ Detection Logging  
✅ Interactive Streamlit Dashboard  

---

# 🧠 Technologies Used

- Python
- YOLOv8
- OpenCV
- PyTorch
- Streamlit
- NumPy

---

# 📁 Project Structure

```bash
fire-smoke-detection/
│── data/
│── models/
│── outputs/
│── logs/
│── utils/
│   ├── alert.py
│   ├── logger.py
│── detect.py
│── app.py
│── requirements.txt
│── README.md
```

---

# ⚙️ Installation

## 1️⃣ Clone the Repository

```bash
git clone https://github.com/Puneeth-24/fire-and-smoke-detection.git
cd fire-smoke-detection
```

---

## 2️⃣ Create Virtual Environment

### Windows

```bash
python -m venv .venv
.venv\Scripts\activate
```

### Linux / Mac

```bash
python3 -m venv .venv
source .venv/bin/activate
```

---

## 3️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

---

# 📦 Requirements

Example `requirements.txt`

```txt
ultralytics
opencv-python
numpy
streamlit
torch
```

---

# 🖥️ Running the Project

Run the Streamlit application:

```bash
streamlit run app.py
```

---

# 🎯 How to Use

## 📷 Webcam Mode
1. Select **Webcam** from the sidebar
2. Click **Start**
3. Real-time detection begins

---

## 🖼️ Image Mode
1. Select **Image**
2. Upload an image
3. Click **Detect**
4. View detection result

---

## 🎥 Video Mode
1. Select **Video**
2. Upload a video file
3. Click **Start Detection**
4. Processed video frames will appear

---

# 📸 Output

The system provides:

- Bounding boxes around fire/smoke
- Detection labels
- Confidence scores
- Captured snapshots
- Detection logs

---

# 📂 Outputs

## 🔥 Snapshots
Captured images are stored in:

```bash
outputs/
```

---

## 📝 Logs
Detection logs are stored in:

```bash
logs/log.txt
```

---

# ⚡ GPU Support

The system automatically uses GPU if CUDA is available.

Check CUDA availability:

```python
import torch
print(torch.cuda.is_available())
```

---

# 🧠 System Workflow

```text
Input (Image / Video / Webcam)
        ↓
Frame Processing
        ↓
YOLOv8 Detection Model
        ↓
Fire / Smoke Detection
        ↓
Bounding Box + Confidence
        ↓
Alert + Logging + Snapshot
        ↓
Display Output
```

---

# 🚨 Alert System

The system triggers alerts when fire is detected:
- Console alert
- Snapshot capture
- Event logging

---

# 📈 Future Improvements

- Email / SMS alerts
- Telegram notifications
- Fire severity estimation
- Cloud deployment
- Detection analytics dashboard

---

# 👨‍💻 Author

Developed as a Computer Vision project for Fire and Smoke Detection using Deep Learning and Real-Time Video Processing.
