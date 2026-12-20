# NeuroDrive: EEG-Based Brain–Computer Interface for Wheelchair Control

A machine learning pipeline that turns imagined movements, recorded as EEG brain signals, into wheelchair commands (forward, left, right, stop). It is built for people with severe motor impairments such as locked-in syndrome.

The main idea: **a classifier deciding "left or right?" is not enough to drive safely.** NeuroDrive uses a separate detector to decide *whether* the user is trying to move at all, and only then decides *which direction*. That one change cut unintended starts from 94% to 14%.

**Nehal Shetta & Urvin Chandpara** · Applied Machine Learning, Stevens Institute of Technology · Fall 2026
Faculty advisor: Dr. Joseph E. Helsing · Presented at the **Fall 2026 iCNS Research Expo**

📄 [Paper](docs/NeuroDrive_Paper.pdf) · 🖼️ [Poster](docs/NeuroDrive_Poster.pdf) · 📊 [Slides](docs/NeuroDrive_Slides.pdf)

![Controller replaying recorded EEG and steering a simulated wheelchair](docs/controller_demo.gif)

*Recorded EEG (top left) goes through the models every 0.25 s (bottom left), and the controller drives a simulated wheelchair (right). Trials were picked by their position in the recording, not by outcome.*

---

## Results

All results use [BCI Competition IV Dataset 2a](https://www.bbci.de/competition/iv/): 9 participants, 22 EEG channels at 250 Hz, four imagined movements (left hand, right hand, feet, tongue). Models are trained on one recording day and tested on a different day.

### What changed, and what did it (participant A01)

| Metric | Original controller | Final controller | What made the difference |
|---|---|---|---|
| False starts (moving while the user rests) | 94% | **14%** | Separate active/rest detector |
| Left/right classification accuracy | 87.9% | **92.9%** | Filter-bank CSP |
| Four-class classification accuracy | 75.8% | **81.5%** | Filter-bank CSP (feet: 52% → 67%) |
| Steering accuracy while moving | 84.5% | **89.6%** | Filter-bank CSP + unsupervised bias correction |
| Right-turn accuracy | 69.6% | **83.9%** | Tracking the day-to-day left/right bias |

Across all nine participants, the robust bias correction narrowed the gap between left- and right-turn accuracy from 36 to 15 points, with overall accuracy about the same.

### Baseline controller, all 141 test trials for A01 (reproduced in this repo)

| Metric | Result |
|---|---|
| Trials where movement started | 127 / 141 (90.1%) |
| Correct steering commands | 666 / 804 (82.8%) |
| False starts | 20 / 141 (14.2%) |
| Successful stops during rest | 123 / 141 (87.2%) |

### Nine participants (1,183 test trials)

Mean classification accuracy **78.2%** (range 55.6%–94.2%) and mean steering accuracy **77.5%**. Performance varies a lot from person to person, which is one of the main challenges for real-world BCIs. See [`13_multi_subject_results/`](13_multi_subject_results/).

### Other experiments
- **Hybrid start** (two different detectors must agree before moving): false starts fell from 14.2% to 7.8%, but fewer intended movements started. Kept as an optional safety mode.
- **80 controller settings** tested: none improved every metric, which shows the trade-off between safety and responsiveness.
- **Real-time (causal) filtering:** steering improved by 2.8 points, but false starts rose. The models need to be retrained with the same filter.
- **Backward command** with tongue imagery: only about a third were detected, so it was left out of the hardware for safety.
- **Classifiers compared:** CSP-LDA, CSP-SVM, filter-bank CSP, Riemannian geometry, and EEGNet (a compact CNN).

---

## How it works

```
Recorded EEG ──► Preprocessing ──► Active/rest detector ──► Controller (state machine) ──► Robot
  22 channels     8–30 Hz filter     "Is the user trying     STOPPED ⇄ MOVING              Arduino + L298N
  250 Hz          common average     to move?"               start: 2 windows ≥ 0.8        W / A / D / X
                  2 s windows,       Steering classifier     steer: confidence ≥ 0.7       500 ms watchdog
                  every 0.25 s       "Left or right?"        stop: 3 inactive windows
```

---

## Repository guide

Files are numbered in the order the project was built.

| Stage | Files |
|---|---|
| **Start here** | [`main.ipynb`](main.ipynb): overview with saved results (no dataset needed to view) |
| Data and preprocessing | `01_Dataset_Exploration.ipynb`, `02_EEG_Preprocessing.ipynb`, `prepare_data.py` |
| Classifiers | `03_CSP_SVM_Training.ipynb` (four-class), `05_Left_Right_CSP_Baseline.ipynb`, `06_EEGNet_Left_Right.ipynb`, `17_classifier_comparison.py` |
| Controller | `07_Forward_Stop_Control.ipynb`, `08_Stop_Detector_and_Control.ipynb`, `nb07_bci_control.py`, `08_controller_config.json` |
| Validation | `04_Baseline_Validation.ipynb`, `09_`–`13_` notebooks, `multi_subject.py`, result folders `09_`–`13_*_results/` |
| Improvements | `14_steering_balance.py`, `15_robust_adaptive.py` (bias correction), `16_controller_tradeoffs.py`, `18_final_controller.py`, `19_backward_command.py`, `20_detector_upgrade.py`, `22_`–`24_` (hybrid start, rebound stop, error correction) |
| Simulation | `21_simulation.py`, `25_neurodrive_simulator.py` |
| Hardware | `arduino/neurodrive_arduino/` (firmware), `10_motor_driver.py`, `11_neurodrive_integration.py`, `14_neurodrive_demo.py`, `car_control.py` (bench test) |
| Shared code | `neurodrive_core.py`, `nd_eval.py`, `nb05_bci_utils.py` |
| Trained models | `*.joblib` (load only these trusted project files) |

---

## Run it

**1. Install** (Python 3.13 tested)

```bash
python3.13 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**2. Get the dataset.** The raw EEG isn't included. Download the [BCI Competition IV 2a GDF files](https://www.bbci.de/competition/download/competition_iv/BCICIV_2a_gdf.zip) and the [true labels](https://www.bbci.de/competition/iv/results/ds2a/true_labels.zip), then run:

```bash
python prepare_data.py path/to/BCICIV_2a_gdf.zip path/to/true_labels.zip
```

**3. Run**

```bash
python 09_eeg_stream.py --all                  # replay all 141 A01 test trials through the controller
python 11_neurodrive_integration.py --trial 0  # mock robot integration (no hardware needed)
python multi_subject.py                        # evaluate all nine participants
python 18_final_controller.py                  # final controller: filter-bank CSP + bias correction
```

The integration script runs in **mock mode** by default. Use `--hardware --port COM3` only for an unoccupied robot with the wheels lifted. `14_steering_balance.py` and notebook 05 also need `02_A01_preprocessed.npz`, which `02_EEG_Preprocessing.ipynb` creates.

---

## Team

- **Nehal Shetta:** classification models and controller design: active/rest detector, classifier comparison (filter-bank CSP, Riemannian, EEGNet), unsupervised bias correction, start/stop experiments, backward command, simulator.
- **Urvin Chandpara:** real-time EEG streaming, hardware prototype (Arduino, motor driver, firmware), command mapping, safety checks, and validation.

---

## Limitations

This is a **proof of concept, not a validated wheelchair.**
- Uses **recorded** EEG from a public dataset, not a live headset.
- Models are trained per person and tested on a different day for the same person. Working with brand-new users with little calibration is future work.
- Most controller experiments focus on participant A01. Some later settings were chosen using the test session, so an independent session is needed to confirm the final numbers.
- Integrated with a small Arduino robot prototype. **Never tested with a person or a full-size wheelchair.**
- A 14% false-start rate is still far too high for real use.

---

## References

Key methods: Ramoser et al. 2000 (CSP), Ang et al. 2012 (filter-bank CSP), Barachant et al. 2012 (Riemannian), Lawhern et al. 2018 (EEGNet), Vidaurre et al. 2011 (unsupervised adaptation), Pfurtscheller et al. 2010 (hybrid BCI). The full list is in the [paper](docs/NeuroDrive_Paper.pdf).

Dataset: Tangermann et al., "Review of the BCI Competition IV," *Frontiers in Neuroscience*, 2012.
