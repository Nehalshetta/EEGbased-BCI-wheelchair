"""Shared helpers for the left-vs-right motor imagery notebooks (05, 06).

Reuses the outputs of notebooks 01-02 (02_A01_preprocessed.npz, 01_A01_trial_summary.csv)
and the A01E preprocessing from notebook 04, so every model sees identical data.
"""
import numpy as np
import pandas as pd

LEFT, RIGHT = 1, 2                      # class ids used in notebook 02
CLASS_NAMES = ["Left hand", "Right hand"]
TRIALS_PER_RUN = 48


def load_train_binary(npz="02_A01_preprocessed.npz", summary="01_A01_trial_summary.csv"):
    """Return X (n, 22, 1000), y in {0=left, 1=right}, runs (0-5), sfreq for A01T."""
    data = np.load(npz)
    X, y4, sf = data["X"], data["y"], float(data["sfreq"])

    trials = pd.read_csv(summary)
    clean = (trials[trials["Artifact"].astype(str).str.strip().str.lower() == "false"]
             .sort_values("Cue sample"))
    assert len(clean) == len(X), "trial summary and X are out of sync"
    name_to_id = {"left hand": 1, "right hand": 2, "feet": 3, "tongue": 4}
    assert (clean["Class"].str.lower().map(name_to_id).values == y4).all(), "X/y order mismatch"

    runs = (clean["Trial"].values - 1) // TRIALS_PER_RUN
    keep = np.isin(y4, [LEFT, RIGHT])
    return X[keep], (y4[keep] == RIGHT).astype(int), runs[keep], sf


def crop(X, sf, window):
    """Slice the time axis to window=(t0, t1) seconds after the cue."""
    return X[..., int(window[0] * sf):int(window[1] * sf)]


def load_eval_binary(gdf="A01E.gdf", mat="A01E.mat"):
    """Preprocess A01E exactly like notebook 02/04 and return left/right trials only.

    Returns X_e, y_e (0=left, 1=right), is_artifact (bool per kept trial).
    Needs A01E.gdf and A01E.mat (true labels, variable `classlabel`).
    """
    import mne
    from scipy.io import loadmat

    raw = mne.io.read_raw_gdf(gdf, preload=True, verbose="ERROR")
    raw.set_channel_types({"EOG-left": "eog", "EOG-central": "eog", "EOG-right": "eog"})
    raw.pick("eeg")

    invalid = ~np.isfinite(raw.get_data()).all(axis=0)
    if invalid.any():
        edges = np.diff(np.r_[False, invalid, False].astype(int))
        starts, stops = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
        raw.annotations.append(starts / raw.info["sfreq"] + raw.first_time,
                               (stops - starts) / raw.info["sfreq"],
                               ["BAD_acq_skip"] * len(starts))
    run_onsets = [a["onset"] for a in raw.annotations if a["description"] == "32766"]
    if run_onsets:
        raw.annotations.append(run_onsets, [0.] * len(run_onsets), ["EDGE run"] * len(run_onsets))
    raw.filter(l_freq=8, h_freq=30, skip_by_annotation=("edge", "bad_acq_skip"), verbose="ERROR")
    raw.set_eeg_reference(ref_channels="average", verbose="ERROR")

    events, event_id = mne.events_from_annotations(raw, verbose="ERROR")
    trial_starts = events[events[:, 2] == event_id["768"], 0]
    cues = events[events[:, 2] == event_id["783"], 0]
    artifacts = events[events[:, 2] == event_id["1023"], 0]
    assert len(cues) == 288, len(cues)

    labels = loadmat(mat)["classlabel"].ravel().astype(int)
    assert len(labels) == 288 and set(labels) == {1, 2, 3, 4}

    is_art = np.zeros(288, dtype=bool)
    is_art[np.unique(np.searchsorted(trial_starts, artifacts, side="right") - 1)] = True

    ev = np.column_stack([cues, np.zeros(288, int), labels])
    ep = mne.Epochs(raw, ev, event_id={"L": 1, "R": 2, "F": 3, "T": 4},
                    tmin=0, tmax=4 - 1 / raw.info["sfreq"], baseline=None,
                    preload=True, reject_by_annotation=True, verbose="ERROR")
    kept = ep.selection
    X_e, y4, art = ep.get_data(), labels[kept], is_art[kept]
    lr = np.isin(y4, [LEFT, RIGHT])
    return X_e[lr], (y4[lr] == RIGHT).astype(int), art[lr]


def load_eval_with_rest(gdf="A01E.gdf", mat="A01E.mat", rest_tmin=-3.0, cue_codes=("783",)):
    """Like load_eval_binary, but also returns the pre-cue rest segment of each trial.

    Returns X_e (n,22,1000) cue-locked MI epochs, y_e (0=left,1=right), is_artifact,
    rest_e (n,22,|rest_tmin|*sfreq) covering rest_tmin .. 0 s before the cue.
    Only trials whose MI epoch AND rest epoch are both clean are kept.
    """
    import mne
    from scipy.io import loadmat

    raw = mne.io.read_raw_gdf(gdf, preload=True, verbose="ERROR")
    raw.set_channel_types({"EOG-left": "eog", "EOG-central": "eog", "EOG-right": "eog"})
    raw.pick("eeg")
    invalid = ~np.isfinite(raw.get_data()).all(axis=0)
    if invalid.any():
        edges = np.diff(np.r_[False, invalid, False].astype(int))
        starts, stops = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
        raw.annotations.append(starts / raw.info["sfreq"] + raw.first_time,
                               (stops - starts) / raw.info["sfreq"],
                               ["BAD_acq_skip"] * len(starts))
    run_onsets = [a["onset"] for a in raw.annotations if a["description"] == "32766"]
    if run_onsets:
        raw.annotations.append(run_onsets, [0.] * len(run_onsets), ["EDGE run"] * len(run_onsets))
    raw.filter(l_freq=8, h_freq=30, skip_by_annotation=("edge", "bad_acq_skip"), verbose="ERROR")
    raw.set_eeg_reference(ref_channels="average", verbose="ERROR")

    events, event_id = mne.events_from_annotations(raw, verbose="ERROR")
    trial_starts = events[events[:, 2] == event_id["768"], 0]
    cues = np.sort(events[np.isin(events[:, 2], [event_id[c] for c in cue_codes]), 0])
    artifacts = events[events[:, 2] == event_id["1023"], 0]
    assert len(cues) == 288, len(cues)
    labels = loadmat(mat)["classlabel"].ravel().astype(int)
    is_art = np.zeros(288, dtype=bool)
    is_art[np.unique(np.searchsorted(trial_starts, artifacts, side="right") - 1)] = True

    ev = np.column_stack([cues, np.zeros(288, int), labels])
    eid = {"L": 1, "R": 2, "F": 3, "T": 4}
    sf = raw.info["sfreq"]
    mi = mne.Epochs(raw, ev, event_id=eid, tmin=0, tmax=4 - 1 / sf, baseline=None,
                    preload=True, reject_by_annotation=True, verbose="ERROR")
    rs = mne.Epochs(raw, ev, event_id=eid, tmin=rest_tmin, tmax=-1 / sf, baseline=None,
                    preload=True, reject_by_annotation=True, verbose="ERROR")
    common = np.intersect1d(mi.selection, rs.selection)
    mi_data = mi.get_data()[np.isin(mi.selection, common)]
    rs_data = rs.get_data()[np.isin(rs.selection, common)]
    y4, art = labels[common], is_art[common]
    lr = np.isin(y4, [LEFT, RIGHT])
    return mi_data[lr], (y4[lr] == RIGHT).astype(int), art[lr], rs_data[lr]
