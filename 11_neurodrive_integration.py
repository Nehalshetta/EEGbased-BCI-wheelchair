import os
import time
import json
import numpy as np
import mne
import msvcrt
from pathlib import Path
from importlib import import_module

import nb05_bci_utils as bu
import nb07_bci_control as bc
import csv

os.chdir(Path(__file__).resolve().parent)
mne.set_log_level("ERROR")

MotorDriver = import_module("10_motor_driver").MotorDriver

# Load configuration
with open("08_controller_config.json") as f:
    cfg = json.load(f)

# Load trained models
model, _, sf = bc.load_model(cfg["steer_model"])
detector, _, _ = bc.load_model(cfg["rest_detector"])

# Load EEG dataset
X, y, artifacts, rest = bu.load_eval_with_rest(
    "A01E.gdf", "A01E.mat"
)

X = X[~artifacts]
y = y[~artifacts]
rest = rest[~artifacts]

# Initialize decision controller
controller = bc.Controller(
    thr=cfg["steer_threshold"],
    thr_active=cfg["active_threshold"],
    start_hits=cfg["start_hits"],
    stop_after=cfg["stop_after"]
)

# Initialize motor driver in simulation mode
motor = MotorDriver(port="COM3", mock=False)

# Select EEG trial
trial = 0
signal = np.concatenate([rest[trial], X[trial]], axis=1)

window = int(cfg["window_length_s"] * sf)
stride = cfg["decision_stride_s"]

print("NeuroDrive Integration Ready!")
print("Mode: Simulation")
print("Actual label:", "Left" if y[trial] == 0 else "Right")

results = []
try:
    i = 0
    start_time = time.monotonic()

    while True:
        if msvcrt.kbhit():
            key = msvcrt.getwch().upper()

            if key == "X":
                motor.stop()
                print("EMERGENCY STOP ACTIVATED")
                break
        start = round(i * stride * sf)
        end = start + window

        if end > signal.shape[1]:
            break

        time.sleep(max(0, start_time + end/sf - time.monotonic()))

        eeg = signal[:, start:end][None, :, :]

        pr = bc.p_right(model, eeg)[0]
        pa = bc.p_right(detector, eeg)[0]

        state, steer = controller.update(pr, pa)

        if state == "STOPPED":
            command = "X"
        elif steer == "left":
            command = "A"
        elif steer == "right":
            command = "D"
        else:
            command = "W"

        print(
            f"Time: {end/sf:.2f}s | "
            f"Active: {pa:.2f} | "
            f"Right: {pr:.2f} | "
            f"State: {state}"
        )

        motor.send(command)
        i += 1
        results.append({
        "time": end / sf,
        "trial": trial,
        "actual_label": int(y[trial]),
        "active_probability": float(pa),
        "right_probability": float(pr),
        "state": state,
        "command": command
})

except KeyboardInterrupt:
    print("\nEmergency stop requested.")

finally:
    motor.close()

    with open("integration_results.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "time", "trial", "actual_label",
            "active_probability",
            "right_probability",
            "state", "command"
        ])

        writer.writeheader()
        writer.writerows(results)

    print("Results saved to integration_results.csv")
    print("NeuroDrive stopped.")