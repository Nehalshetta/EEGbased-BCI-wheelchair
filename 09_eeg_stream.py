import os
from pathlib import Path

os.chdir(Path(__file__).resolve().parent) 

import time
import json
import numpy as np
import mne

import nb05_bci_utils as bu
import nb07_bci_control as bc

mne.set_log_level("ERROR")

# Load configuration
with open("08_controller_config.json") as f:
    cfg = json.load(f)

# Load Nehal's trained models
model, _, sf = bc.load_model(cfg["steer_model"])
detector, _, _ = bc.load_model(cfg["rest_detector"])

# Load and preprocess recorded EEG
X, y, artifacts, rest = bu.load_eval_with_rest(
    "A01E.gdf", "A01E.mat"
)

# Exclude artifact-marked trials
X = X[~artifacts]
y = y[~artifacts]
rest = rest[~artifacts]

print("Models loaded successfully!")
print("EEG shape:", X.shape)
print("Available trials:", len(X))

# Initialize controller
controller = bc.Controller(
    thr=cfg["steer_threshold"],
    thr_active=cfg["active_threshold"],
    start_hits=cfg["start_hits"],
    stop_after=cfg["stop_after"]
)

print("Available labels:", np.unique(y))
print("First 20 labels:", y[:20])

# Replay the first clean trial
signal = np.concatenate([rest[2], X[2]], axis=1)

correct = 0
incorrect = 0
started = 0

window = int(cfg["window_length_s"] * sf)
stride = cfg["decision_stride_s"]

for trial in range(len(X)):

    controller = bc.Controller(
        thr=cfg["steer_threshold"],
        thr_active=cfg["active_threshold"],
        start_hits=cfg["start_hits"],
        stop_after=cfg["stop_after"]
    )

    signal = np.concatenate(
        [rest[trial], X[trial]], axis=1
    )

    expected = "left" if y[trial] == 0 else "right"
    moved = False
    i = 0

    while True:
        start = round(i * stride * sf)
        end = start + window

        if end > signal.shape[1]:
            break

        eeg = signal[:, start:end][None, :, :]

        pr = bc.p_right(model, eeg)[0]
        pa = bc.p_right(detector, eeg)[0]

        state, steer = controller.update(pr, pa)

        if state == "MOVING":
            moved = True

            if steer in ["left", "right"]:
                if steer == expected:
                    correct += 1
                else:
                    incorrect += 1

        i += 1

    started += int(moved)

print("\n===== EVALUATION RESULTS =====")
print("Total trials:", len(X))
print("Movement initiated:", started)
print("Correct steering commands:", correct)
print("Incorrect steering commands:", incorrect)

print(f"Movement initiation rate: {started/len(X):.2%}")

if correct + incorrect > 0:
    print(f"Steering accuracy: {correct/(correct+incorrect):.2%}")