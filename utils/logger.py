from datetime import datetime
import os

LOG_FILE = "logs/log.txt"

def log_event(label, confidence):
    os.makedirs("logs", exist_ok=True)

    with open(LOG_FILE, "a") as f:
        f.write(f"{datetime.now()} - {label} ({confidence:.2f})\n")