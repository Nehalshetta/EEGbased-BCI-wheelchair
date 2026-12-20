"""shared helpers for notebooks/scripts 15-17 (controller and classifier."""
from pathlib import Path
import json

import numpy as np
import pandas as pd

import nb05_bci_utils as bu
import nb07_bci_control as bc

try:                                   # keep the terminal readable (mne prints a lot by default)
    import mne
    mne.set_log_level("ERROR")
except ImportError:
    pass

ROOT = Path(__file__).resolve().parent
SUBJECTS = tuple(f"A{i:02d}" for i in range(1, 10))
T_CUES = ("769", "770", "771", "772")   # cue codes in the t (training) sessions
E_CUES = ("783",)                        # cue code in the e (evaluation) sessions


def load_config():
    return json.loads((ROOT / "08_controller_config.json").read_text())


def controller_settings(cfg, **overrides):
    s = dict(thr=cfg["steer_threshold"], thr_active=cfg["active_threshold"],
             start_hits=cfg["start_hits"], stop_after=cfg["stop_after"])
    s.update(overrides)
    return s


DATA_FOLDERS = ("", "BCICIV_2a_gdf", "true_labels")


def data_file(subject, session, ext, data_dir=ROOT):
    """path of a0xt/a0xe .gdf or .mat. looks in data_dir and the project."""
    name = f"{subject}{session}.{ext}"
    bases = dict.fromkeys([Path(data_dir), ROOT])
    for base in bases:
        for sub in DATA_FOLDERS:
            if (base / sub / name).is_file():
                return base / sub / name
    for base in bases:
        for sub in DATA_FOLDERS[1:]:
            if (base / sub).is_dir():
                hits = sorted((base / sub).rglob(name))
                if hits:
                    return hits[0]
    return Path(data_dir) / name   # missing: callers report it


def load_session(subject, session, data_dir=ROOT):
    """left/right mi epochs (n,22,1000) + 3 s pre-cue rest, clean trials only."""
    X, y, art, rest = bu.load_eval_with_rest(str(data_file(subject, session, "gdf", data_dir)),
                                             str(data_file(subject, session, "mat", data_dir)),
                                             cue_codes=T_CUES if session == "T" else E_CUES)
    keep = ~art & np.isfinite(X).all(axis=(1, 2)) & np.isfinite(rest).all(axis=(1, 2))
    return X[keep], y[keep], rest[keep]


def load_session_continuous(subject, session, data_dir=ROOT, tmin=-3.0, tmax=6.0):
    """left/right trials as one continuous cue-locked segment from tmin to."""
    import mne
    from scipy.io import loadmat
    raw = mne.io.read_raw_gdf(str(data_file(subject, session, "gdf", data_dir)), preload=True, verbose="ERROR")
    raw.set_channel_types({"EOG-left": "eog", "EOG-central": "eog", "EOG-right": "eog"})
    raw.pick("eeg")
    invalid = ~np.isfinite(raw.get_data()).all(axis=0)
    if invalid.any():
        edges = np.diff(np.r_[False, invalid, False].astype(int))
        starts, stops = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
        raw.annotations.append(starts / raw.info["sfreq"] + raw.first_time,
                               (stops - starts) / raw.info["sfreq"], ["BAD_acq_skip"] * len(starts))
    run_onsets = [a["onset"] for a in raw.annotations if a["description"] == "32766"]
    if run_onsets:
        raw.annotations.append(run_onsets, [0.] * len(run_onsets), ["EDGE run"] * len(run_onsets))
    raw.filter(l_freq=8, h_freq=30, skip_by_annotation=("edge", "bad_acq_skip"), verbose="ERROR")
    raw.set_eeg_reference(ref_channels="average", verbose="ERROR")
    events, event_id = mne.events_from_annotations(raw, verbose="ERROR")
    cue_codes = T_CUES if session == "T" else E_CUES
    trial_starts = events[events[:, 2] == event_id["768"], 0]
    cues = np.sort(events[np.isin(events[:, 2], [event_id[c] for c in cue_codes]), 0])
    artifacts = events[events[:, 2] == event_id["1023"], 0]
    labels = loadmat(str(data_file(subject, session, "mat", data_dir)))["classlabel"].ravel().astype(int)
    is_art = np.zeros(len(cues), dtype=bool)
    is_art[np.unique(np.searchsorted(trial_starts, artifacts, side="right") - 1)] = True
    sf = raw.info["sfreq"]
    ev = np.column_stack([cues, np.zeros(len(cues), int), labels])
    ep = mne.Epochs(raw, ev, event_id={"L": 1, "R": 2, "F": 3, "T": 4}, tmin=tmin, tmax=tmax - 1 / sf,
                    baseline=None, preload=True, reject_by_annotation=True, verbose="ERROR")
    X, sel = ep.get_data(), ep.selection
    keep = np.isin(labels[sel], [1, 2]) & ~is_art[sel] & np.isfinite(X).all(axis=(1, 2))
    return X[keep], (labels[sel][keep] == 2).astype(int)


def load_session_4class(subject, session, data_dir=ROOT):
    """all four classes (0=left, 1=right, 2=feet, 3=tongue), cue-locked 0-4."""
    import mne
    from scipy.io import loadmat
    raw = mne.io.read_raw_gdf(str(data_file(subject, session, "gdf", data_dir)), preload=True, verbose="ERROR")
    raw.set_channel_types({"EOG-left": "eog", "EOG-central": "eog", "EOG-right": "eog"})
    raw.pick("eeg")
    invalid = ~np.isfinite(raw.get_data()).all(axis=0)
    if invalid.any():
        edges = np.diff(np.r_[False, invalid, False].astype(int))
        starts, stops = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
        raw.annotations.append(starts / raw.info["sfreq"] + raw.first_time,
                               (stops - starts) / raw.info["sfreq"], ["BAD_acq_skip"] * len(starts))
    run_onsets = [a["onset"] for a in raw.annotations if a["description"] == "32766"]
    if run_onsets:
        raw.annotations.append(run_onsets, [0.] * len(run_onsets), ["EDGE run"] * len(run_onsets))
    raw.filter(l_freq=8, h_freq=30, skip_by_annotation=("edge", "bad_acq_skip"), verbose="ERROR")
    raw.set_eeg_reference(ref_channels="average", verbose="ERROR")
    events, event_id = mne.events_from_annotations(raw, verbose="ERROR")
    codes = T_CUES if session == "T" else E_CUES
    trial_starts = events[events[:, 2] == event_id["768"], 0]
    cues = np.sort(events[np.isin(events[:, 2], [event_id[c] for c in codes if c in event_id]), 0])
    artifacts = events[events[:, 2] == event_id["1023"], 0] if "1023" in event_id else np.array([], int)
    labels = loadmat(str(data_file(subject, session, "mat", data_dir)))["classlabel"].ravel().astype(int)
    assert len(cues) == len(labels) == 288, (len(cues), len(labels))
    is_art = np.zeros(288, dtype=bool)
    if len(artifacts):
        is_art[np.unique(np.searchsorted(trial_starts, artifacts, side="right") - 1)] = True
    ev = np.column_stack([cues, np.zeros(288, int), labels])
    sf = raw.info["sfreq"]
    ep = mne.Epochs(raw, ev, event_id={"L": 1, "R": 2, "F": 3, "T": 4}, tmin=0, tmax=4 - 1 / sf,
                    baseline=None, preload=True, reject_by_annotation=True, verbose="ERROR")
    X, y4, art = ep.get_data(), labels[ep.selection], is_art[ep.selection]
    keep = ~art & np.isfinite(X).all(axis=(1, 2))
    return X[keep], y4[keep] - 1


def contiguous_folds(n, k=6):
    """k time-ordered blocks (roughly the 6 recording runs after artifact."""
    return np.array_split(np.arange(n), k)


def window_starts(n_samples, sf, win_s=2.0, stride_s=0.25):
    """window starts exactly as in notebook 11 (alternating 62/63-sample."""
    win = round(win_s * sf)
    starts, i = [], 0
    while (a := round(i * stride_s * sf)) + win <= n_samples:
        starts.append(a)
        i += 1
    return np.asarray(starts), win


def stream_probabilities(model, detector, X, rest, sf, cfg):
    """per trial: window times (s from cue), p_right, p_active for rest+mi."""
    out = []
    for i in range(len(X)):
        sig = np.concatenate([rest[i], X[i]], axis=1)
        s, w = window_starts(sig.shape[-1], sf, cfg["window_length_s"], cfg["decision_stride_s"])
        win = np.stack([sig[:, a:a + w] for a in s])
        t = (s + w) / sf - rest.shape[-1] / sf
        rs, rw = window_starts(rest.shape[-1], sf, cfg["window_length_s"], cfg["decision_stride_s"])
        rwin = np.stack([rest[i][:, a:a + rw] for a in rs])
        out.append(dict(t=t, pr=bc.p_right(model, win), pa=bc.p_right(detector, win),
                        rt=(rs + rw) / sf, rpr=bc.p_right(model, rwin), rpa=bc.p_right(detector, rwin)))
    return out


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def shift(p, d):
    return 1.0 / (1.0 + np.exp(-(logit(p) + d)))


ADAPTIVE_V1 = dict(alpha=0.02, clip=None, warmup=0, max_offset=None, init_first=True)   # script 14
ADAPTIVE_ROBUST = dict(alpha=0.01, clip=3.0, warmup=40, max_offset=2.0, init_first=False)
"""Robust variant, fixed BEFORE evaluation on participants A02-A09:
   clip    - logits limited to +-3 (p between 0.05 and 0.95), so a few extremely
             confident windows cannot dominate the average (cause of the A01 overshoot);
   init    - the running mean starts at 0 (no correction) instead of the first window;
   warmup  - no correction until 40 active windows (~10 s of detected imagery) were seen;
   alpha   - 0.01 per active window (memory of ~100 windows, ~25 s of imagery);
   max     - the correction is capped at +-2 logits."""


class BiasTracker:
    """unsupervised, causal estimate of the steering bias (uses past active."""

    def __init__(self, alpha, clip=None, warmup=0, max_offset=None, init_first=False):
        self.alpha, self.clip, self.warmup = alpha, clip, warmup
        self.max_offset, self.init_first = max_offset, init_first
        self.mean, self.n = (None if init_first else 0.0), 0

    def offset(self):
        if self.mean is None or self.n < self.warmup:
            return 0.0
        d = -self.mean
        return float(np.clip(d, -self.max_offset, self.max_offset)) if self.max_offset else float(d)

    def update(self, p_right, active):
        if not active:
            return
        z = float(logit(p_right))
        if self.clip:
            z = float(np.clip(z, -self.clip, self.clip))
        self.mean = z if self.mean is None else (1 - self.alpha) * self.mean + self.alpha * z
        self.n += 1


def replay(streams, y, settings, offset=0.0, tracker=None):
    """notebook 11's replay + rest-stop test on precomputed probabilities."""
    rows, stops = [], []
    for i, s in enumerate(streams):
        expected = "right" if y[i] == 1 else "left"
        ctrl = bc.Controller(**settings)
        prev, false_start, moved, starts = bc.STOPPED, False, False, []
        correct = wrong = moving_post = active_post = 0
        offs = []
        start_pa = s.get("pa_start")
        for k, (t, p, a) in enumerate(zip(s["t"], s["pr"], s["pa"])):
            d = tracker.offset() if tracker is not None else offset
            offs.append(d)
            q = float(shift(p, d))
            a_ctrl = start_pa[k] if start_pa is not None and ctrl.state == bc.STOPPED else a
            state, steer = ctrl.update(q, a_ctrl)
            if tracker is not None:
                tracker.update(p, a >= settings["thr_active"])
            moving = state == bc.MOVING
            false_start |= bool(t <= 0 and moving)
            if t > 0:
                active_post += int(a >= settings["thr_active"])
                if moving:
                    moved = True
                    moving_post += 1
                    if prev == bc.STOPPED:
                        starts.append(float(t))
                    if steer in ("left", "right"):
                        correct += int(steer == expected)
                        wrong += int(steer != expected)
            prev = state
        rows.append(dict(trial=i, label=expected, offset=float(np.mean(offs)), false_start=false_start,
                         post_cue_moving=moved, start_latency_s=starts[0] if starts else np.nan,
                         correct_steering=correct, incorrect_steering=wrong,
                         moving_windows=moving_post, active_windows=active_post))
        ctrl = bc.Controller(**settings)
        ctrl.reset(bc.MOVING)
        d0 = offs[0] if offs else offset
        stop_at = np.nan
        for t, p, a in zip(s["rt"], s["rpr"], s["rpa"]):
            if ctrl.update(float(shift(p, d0)), a)[0] == bc.STOPPED:
                stop_at = float(t - s["rt"][0])
                break
        stops.append(dict(trial=i, stopped=bool(np.isfinite(stop_at)), stop_latency_s=stop_at))
    return pd.DataFrame(rows), pd.DataFrame(stops)


def summarize(trials, stops):
    C, I = int(trials.correct_steering.sum()), int(trials.incorrect_steering.sum())
    out = dict(
        false_start_rate=float(trials.false_start.mean()),
        post_cue_moving_rate=float(trials.post_cue_moving.mean()),
        median_start_latency_s=float(trials.start_latency_s.median()),
        steering_accuracy=C / (C + I) if C + I else np.nan,
        directional_commands=C + I,
        rest_stop_success=float(stops.stopped.mean()),
        mean_stop_latency_s=float(stops.stop_latency_s.mean()),
        movement_per_imagery=float(trials.moving_windows.sum() / max(trials.active_windows.sum(), 1)),
    )
    for name in ("left", "right"):
        part = trials[trials.label == name]
        c, w = part.correct_steering.sum(), part.incorrect_steering.sum()
        out[f"steering_{name}"] = float(c / (c + w)) if c + w else np.nan
    out["steering_gap"] = abs(out["steering_left"] - out["steering_right"])
    return out


def csp_lda(n_components=6):
    from mne.decoding import CSP
    from sklearn.pipeline import make_pipeline
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
    return make_pipeline(CSP(n_components=n_components, reg=None, log=True, norm_trace=False), LDA())


def new_run_folder(name):
    from datetime import datetime
    out = ROOT / name / datetime.now().strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=False)
    return out


from sklearn.base import BaseEstimator, TransformerMixin


class FilterBankCSP(BaseEstimator, TransformerMixin):
    """filter-bank csp: csp log-variance features from several sub-bands,."""

    def __init__(self, bands=((8, 12), (12, 16), (16, 20), (20, 24), (24, 30)),
                 n_components=4, sfreq=250.0, reg=None):
        self.bands, self.n_components, self.sfreq, self.reg = bands, n_components, sfreq, reg

    def _band(self, X, lo, hi):
        from scipy.signal import butter, sosfiltfilt
        sos = butter(4, [lo, hi], btype="bandpass", fs=self.sfreq, output="sos")
        return sosfiltfilt(sos, X, axis=-1)

    def fit(self, X, y):
        """reg=none (default) keeps the original behaviour. common average."""
        from mne.decoding import CSP
        self.csps_, self.regularized_bands_ = [], []
        for lo, hi in self.bands:
            Xb = self._band(X, lo, hi)
            try:
                c = CSP(n_components=self.n_components, reg=self.reg, log=True, norm_trace=False).fit(Xb, y)
            except np.linalg.LinAlgError:
                c = CSP(n_components=self.n_components, reg="ledoit_wolf", log=True, norm_trace=False).fit(Xb, y)
                self.regularized_bands_.append((lo, hi))
            self.csps_.append(c)
        return self

    def transform(self, X):
        return np.concatenate([c.transform(self._band(X, lo, hi))
                               for c, (lo, hi) in zip(self.csps_, self.bands)], axis=1)


class TangentSpace(BaseEstimator, TransformerMixin):
    """riemannian tangent-space features of shrinkage covariance matrices."""

    def _covs(self, X):
        from sklearn.covariance import ledoit_wolf
        return np.stack([ledoit_wolf(x.T)[0] for x in X])

    @staticmethod
    def _fn(C, f):
        w, V = np.linalg.eigh(C)
        return (V * f(np.maximum(w, 1e-12))) @ V.T

    def fit(self, X, y=None):
        covs = self._covs(X)
        ref = self._fn(np.mean([self._fn(c, np.log) for c in covs], axis=0), np.exp)
        self.isqrt_ = self._fn(ref, lambda w: 1 / np.sqrt(w))
        n = covs.shape[1]
        self.iu_ = np.triu_indices(n)
        self.coef_ = np.where(self.iu_[0] == self.iu_[1], 1.0, np.sqrt(2))
        return self

    def transform(self, X):
        out = []
        for c in self._covs(X):
            s = self._fn(self.isqrt_ @ c @ self.isqrt_, np.log)
            out.append(s[self.iu_] * self.coef_)
        return np.asarray(out)


def build_model(name, sfreq=250.0):
    from sklearn.pipeline import make_pipeline
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC
    from mne.decoding import CSP
    if name == "CSP-LDA":
        return csp_lda()
    if name == "CSP-SVM":
        return make_pipeline(CSP(n_components=6, reg=None, log=True, norm_trace=False),
                             SVC(kernel="rbf", C=1, gamma="scale", random_state=42))
    if name == "FBCSP-LDA":
        return make_pipeline(FilterBankCSP(sfreq=sfreq), LDA(solver="lsqr", shrinkage="auto"))
    if name == "Riemann-TS-LR":
        return make_pipeline(TangentSpace(), LogisticRegression(C=1.0, max_iter=2000))
    raise ValueError(name)


MODEL_NAMES = ("CSP-LDA", "CSP-SVM", "FBCSP-LDA", "Riemann-TS-LR")


def available_subjects(subjects, data_dir=ROOT):
    """keep only participants whose four files (t/e .gdf and .mat) exist;."""
    ok, missing = [], {}
    for s in subjects:
        need = [(ses, ext) for ses in "TE" for ext in ("gdf", "mat")]
        gone = [f"{s}{ses}.{ext}" for ses, ext in need if not data_file(s, ses, ext, data_dir).is_file()]
        (missing.__setitem__(s, gone) if gone else ok.append(s))
    if missing:
        print("Skipping participants with missing files (put them in BCICIV_2a_gdf/ and true_labels/):")
        for s, g in missing.items():
            print(f"  {s}: missing {', '.join(g)}")
    if not ok:
        raise FileNotFoundError(f"No complete participant files in {Path(data_dir).resolve()}")
    print("Participants used:", ", ".join(ok), flush=True)
    return ok


def load_session_4class_rest(subject, session, data_dir=ROOT, rest_tmin=-3.0):
    """all four classes (0=left, 1=right, 2=feet, 3=tongue): cue-locked 0-4."""
    import mne
    from scipy.io import loadmat
    raw = mne.io.read_raw_gdf(str(data_file(subject, session, "gdf", data_dir)), preload=True, verbose="ERROR")
    raw.set_channel_types({"EOG-left": "eog", "EOG-central": "eog", "EOG-right": "eog"})
    raw.pick("eeg")
    invalid = ~np.isfinite(raw.get_data()).all(axis=0)
    if invalid.any():
        edges = np.diff(np.r_[False, invalid, False].astype(int))
        starts, stops = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
        raw.annotations.append(starts / raw.info["sfreq"] + raw.first_time,
                               (stops - starts) / raw.info["sfreq"], ["BAD_acq_skip"] * len(starts))
    run_onsets = [a["onset"] for a in raw.annotations if a["description"] == "32766"]
    if run_onsets:
        raw.annotations.append(run_onsets, [0.] * len(run_onsets), ["EDGE run"] * len(run_onsets))
    raw.filter(l_freq=8, h_freq=30, skip_by_annotation=("edge", "bad_acq_skip"), verbose="ERROR")
    raw.set_eeg_reference(ref_channels="average", verbose="ERROR")
    events, event_id = mne.events_from_annotations(raw, verbose="ERROR")
    codes = T_CUES if session == "T" else E_CUES
    trial_starts = events[events[:, 2] == event_id["768"], 0]
    cues = np.sort(events[np.isin(events[:, 2], [event_id[c] for c in codes if c in event_id]), 0])
    artifacts = events[events[:, 2] == event_id["1023"], 0] if "1023" in event_id else np.array([], int)
    labels = loadmat(str(data_file(subject, session, "mat", data_dir)))["classlabel"].ravel().astype(int)
    assert len(cues) == len(labels) == 288, (len(cues), len(labels))
    is_art = np.zeros(288, dtype=bool)
    if len(artifacts):
        is_art[np.unique(np.searchsorted(trial_starts, artifacts, side="right") - 1)] = True
    ev = np.column_stack([cues, np.zeros(288, int), labels])
    eid = {"L": 1, "R": 2, "F": 3, "T": 4}
    sf = raw.info["sfreq"]
    mi = mne.Epochs(raw, ev, event_id=eid, tmin=0, tmax=4 - 1 / sf, baseline=None,
                    preload=True, reject_by_annotation=True, verbose="ERROR")
    rs = mne.Epochs(raw, ev, event_id=eid, tmin=rest_tmin, tmax=-1 / sf, baseline=None,
                    preload=True, reject_by_annotation=True, verbose="ERROR")
    common = np.intersect1d(mi.selection, rs.selection)
    X = mi.get_data()[np.isin(mi.selection, common)]
    R = rs.get_data()[np.isin(rs.selection, common)]
    y4, art = labels[common] - 1, is_art[common]
    keep = ~art & np.isfinite(X).all(axis=(1, 2)) & np.isfinite(R).all(axis=(1, 2))
    return X[keep], y4[keep], R[keep]
