import time

last_alert_time = 0
COOLDOWN = 5  # seconds

def trigger_alert(label, confidence):
    global last_alert_time

    current_time = time.time()

    if current_time - last_alert_time > COOLDOWN:
        print(f"🚨 ALERT: {label} detected ({confidence:.2f})")
        last_alert_time = current_time