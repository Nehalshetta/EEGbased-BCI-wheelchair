
"""Command layer for the wheelchair: turns left/right EEG probabilities into
STOPPED / MOVING-forward states with left/right steering.

Design (agree these with the calibration/hardware teammate):
  * The classifier gives p_right for every 2 s EEG window (new window every 0.25 s).
  * confidence = max(p_right, 1 - p_right). Below `thr` the window counts as "uncertain".
  * STOPPED -> MOVING after `start_hits` consecutive confident windows.
  * MOVING keeps going forward (latched). A confident window also steers left/right.
  * MOVING -> STOPPED after `stop_after` consecutive uncertain windows. Stop is the safe default.
"""
import numpy as np
import pandas as pd

STOPPED, MOVING = "STOPPED", "MOVING"


def load_model(path="05_CSP_left_right_model.joblib"):
    import joblib
    d = joblib.load(path)
    return d["model"], tuple(d["window"]), float(d["sfreq"])


def p_right(model, X):
    """Probability of 'right' for windows X (n, channels, samples)."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    z = model.decision_function(X)
    return 1.0 / (1.0 + np.exp(-z))


def stream_p_right(model, signal, sf, win=2.0, stride=0.25):
    """Slide a 2 s window over signal (channels, samples).
    Returns p_right per window and each window's end time in samples."""
    w, s = int(win * sf), int(stride * sf)
    starts = np.arange(0, signal.shape[1] - w + 1, s)
    X = np.stack([signal[:, a:a + w] for a in starts])
    return p_right(model, X), starts + w


class Controller:
    """thr: steering confidence. thr_active: detector threshold (None = use the
    steering confidence as the activity signal, which does NOT detect rest well)."""
    def __init__(self, thr=0.7, start_hits=2, stop_after=3, thr_active=None):
        self.thr, self.start_hits, self.stop_after = thr, start_hits, stop_after
        self.thr_active = thr_active
        self.reset()

    def reset(self, state=STOPPED):
        self.state, self.hits, self.misses = state, 0, 0

    def update(self, pr, pa=None):
        """pr = p_right of the window, pa = p_active from the detector (optional).
        Returns (state, steer); steer in {None, 'left', 'right'}, only while MOVING."""
        conf = max(pr, 1 - pr)
        steer = ("right" if pr >= 0.5 else "left") if conf >= self.thr else None
        active = (conf >= self.thr) if pa is None else (pa >= self.thr_active)
        if self.state == STOPPED:
            self.hits = self.hits + 1 if active else 0
            if self.hits >= self.start_hits:
                self.state, self.hits, self.misses = MOVING, 0, 0
            steer = None
        else:
            self.misses = 0 if active else self.misses + 1
            if self.misses >= self.stop_after:
                self.state, self.hits, self.misses = STOPPED, 0, 0
            if self.state == STOPPED or not active:
                steer = None
        return self.state, steer


def train_detector(X_mi, X_rest, sf, mi_window=(0.5, 2.5)):
    """Active-vs-rest detector. X_mi (n,22,1000) cue-locked, X_rest (n,22,>=500) pre-cue.
    Label 1 = motor imagery (active), 0 = rest (last 2 s before the cue)."""
    from mne.decoding import CSP
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
    from sklearn.pipeline import make_pipeline
    w = int(2.0 * sf)
    Xa = X_mi[..., int(mi_window[0] * sf):int(mi_window[1] * sf)]
    Xr = X_rest[..., -w:]
    X = np.concatenate([Xa, Xr]); y = np.r_[np.ones(len(Xa)), np.zeros(len(Xr))].astype(int)
    return make_pipeline(CSP(n_components=6, log=True), LDA()).fit(X, y)


def detector_table(det, X_mi, rest, sf, mi_window=(0.5, 2.5), thrs=(0.3, 0.5, 0.7, 0.8, 0.9)):
    """Rest windows correctly read as rest vs MI trials correctly detected, per threshold."""
    pa_mi = p_right(det, X_mi[..., int(mi_window[0] * sf):int(mi_window[1] * sf)])
    pa_rest = np.concatenate([stream_p_right(det, r, sf)[0] for r in rest])
    rows = [{"active threshold": t, "MI trials detected as active": f"{(pa_mi >= t).mean():.0%}",
             "rest windows read as rest": f"{(pa_rest < t).mean():.0%}"} for t in thrs]
    return pd.DataFrame(rows)


def threshold_table(p_mi, y_mi, p_rest, thrs=(0.5, 0.6, 0.7, 0.8, 0.9, 0.95)):
    """p_mi: one p_right per MI trial; p_rest: p_right of rest windows (flat)."""
    conf_mi = np.maximum(p_mi, 1 - p_mi)
    pred = (p_mi >= 0.5).astype(int)
    conf_rest = np.maximum(p_rest, 1 - p_rest)
    rows = []
    for t in thrs:
        acc = conf_mi >= t
        rows.append({"threshold": t,
                     "MI trials acted on": f"{acc.mean():.0%}",
                     "accuracy on those": f"{(pred[acc] == y_mi[acc]).mean():.1%}" if acc.any() else "-",
                     "rest windows that read as uncertain": f"{(conf_rest < t).mean():.0%}"})
    return pd.DataFrame(rows)


def replay(model, X_mi, rest, y, sf, make_controller, stride=0.25, detector=None):
    """Per trial stream = rest (-3..0 s) then MI (0..4 s). The controller starts STOPPED.
    Returns a per-trial DataFrame and the raw traces for plotting."""
    n_rest = rest.shape[2]
    rows, traces = [], []
    for i in range(len(X_mi)):
        sig = np.concatenate([rest[i], X_mi[i]], axis=1)
        pr, ends = stream_p_right(model, sig, sf, stride=stride)
        t_end = (ends - n_rest) / sf                  # seconds relative to the cue
        ctrl = make_controller()
        pa = stream_p_right(detector, sig, sf, stride=stride)[0] if detector is not None else [None] * len(pr)
        out = [ctrl.update(p, a) for p, a in zip(pr, pa)]
        states = np.array([s for s, _ in out])
        steer = [st for _, st in out]
        moving = states == MOVING
        false_start = bool(moving[t_end <= 0].any())
        after = t_end > 0
        first = np.flatnonzero(moving & after)
        latency = float(t_end[first[0]]) if len(first) else np.nan
        truth = "right" if y[i] == 1 else "left"
        s_after = [s for s, m, a in zip(steer, moving, after) if m and a and s is not None]
        rows.append({"trial": i, "true": truth, "false_start_in_rest": false_start,
                     "moved": bool(len(first)), "start_latency_s": latency,
                     "steer_commands": len(s_after),
                     "steer_correct": float(np.mean([s == truth for s in s_after])) if s_after else np.nan})
        traces.append((t_end, pr, states, steer, np.array(pa, dtype=float)))
    return pd.DataFrame(rows), traces


def stop_test(model, rest, sf, make_controller, stride=0.25, detector=None):
    """Start MOVING, then feed the rest windows: does the chair stop, and how fast?"""
    stopped, lat = [], []
    for i in range(len(rest)):
        pr, ends = stream_p_right(model, rest[i], sf, stride=stride)
        c = make_controller()
        c.reset(MOVING)
        pa = stream_p_right(detector, rest[i], sf, stride=stride)[0] if detector is not None else [None] * len(pr)
        hit = None
        for k, (p, a) in enumerate(zip(pr, pa)):
            if c.update(p, a)[0] == STOPPED:
                hit = (k + 1) * stride
                break
        stopped.append(hit is not None)
        if hit is not None:
            lat.append(hit)
    return float(np.mean(stopped)), (float(np.mean(lat)) if lat else np.nan)
