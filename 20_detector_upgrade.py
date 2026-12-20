"""20 - rest-detector upgrade: can a better activity detector reduce."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import nb05_bci_utils as bu
import nb07_bci_control as bc
import nd_eval as ne

DETECTORS = ("CSP-LDA", "FBCSP-LDA", "Riemann-TS-LR")
MIN_MOVING, MIN_STOPS = 0.85, 0.85


def train_detector(name, X_mi, X_rest, sf, window=(0.5, 2.5)):
    """imagery (label 1) vs the last 2 s before the cue (label 0), as in."""
    if name == "CSP-LDA":
        return bc.train_detector(X_mi, X_rest, sf)
    w = int(2.0 * sf)
    Xa = X_mi[..., int(window[0] * sf):int(window[1] * sf)]
    Xr = X_rest[..., -w:]
    X = np.concatenate([Xa, Xr])
    y = np.r_[np.ones(len(Xa)), np.zeros(len(Xr))].astype(int)
    return ne.build_model(name, sf).fit(X, y)


def evaluate(streams, y, settings):
    trials, stops = ne.replay(streams, y, settings, tracker=ne.BiasTracker(**ne.ADAPTIVE_ROBUST))
    return trials, stops, ne.summarize(trials, stops)


def run(subject="A01", data_dir=ne.ROOT):
    cfg = ne.load_config()
    sf = cfg["sfreq"]
    settings = ne.controller_settings(cfg)
    ne.available_subjects([subject], data_dir)
    out = ne.new_run_folder("20_detector_upgrade_results")
    Xt, yt, rt = ne.load_session(subject, "T", data_dir)
    Xe, ye, re_ = ne.load_session(subject, "E", data_dir)

    print(f"1) Choosing the detector on {subject}T (6 folds, out-of-fold replay) ...", flush=True)
    train_rows = []
    oof = {d: [None] * len(Xt) for d in DETECTORS}
    for test in ne.contiguous_folds(len(Xt), 6):
        tr = np.setdiff1d(np.arange(len(Xt)), test)
        steer = ne.build_model("FBCSP-LDA", sf).fit(bu.crop(Xt[tr], sf, (0.5, 2.5)), yt[tr])
        for d in DETECTORS:
            det = train_detector(d, Xt[tr], rt[tr], sf)
            for i, s in zip(test, ne.stream_probabilities(steer, det, Xt[test], rt[test], sf, cfg)):
                oof[d][i] = s
    for d in DETECTORS:
        _, _, r = evaluate(oof[d], yt, settings)
        train_rows.append(dict(detector=d, **r))
        print(f"   {d:14s} false starts {r['false_start_rate']:.3f}  movement {r['post_cue_moving_rate']:.3f}"
              f"  stops {r['rest_stop_success']:.3f}", flush=True)
    train = pd.DataFrame(train_rows)
    train.to_csv(out / f"{subject}T_detector_choice.csv", index=False)
    ok = train[(train.post_cue_moving_rate >= MIN_MOVING) & (train.rest_stop_success >= MIN_STOPS)]
    chosen = (ok if not ok.empty else train).sort_values("false_start_rate").iloc[0].detector
    print("   chosen on training data:", chosen, flush=True)

    print(f"2) Testing all detectors once on {subject}E ...", flush=True)
    steer = ne.build_model("FBCSP-LDA", sf).fit(bu.crop(Xt, sf, (0.5, 2.5)), yt)
    results = {}
    for d in DETECTORS:
        det = train_detector(d, Xt, rt, sf)
        trials, stops, r = evaluate(ne.stream_probabilities(steer, det, Xe, re_, sf, cfg), ye, settings)
        trials.to_csv(out / f"{subject}E_{d}_trials.csv", index=False)
        results[d] = r
    table = pd.DataFrame(results)
    table.to_csv(out / f"{subject}E_comparison.csv")
    (out / "summary.json").write_text(json.dumps(
        {"subject": subject, "steering": "FBCSP-LDA + robust bias", "chosen_on_training": chosen,
         "rule": f"fewest false starts with movement >= {MIN_MOVING} and stops >= {MIN_STOPS}",
         "training": train.set_index("detector").round(4).to_dict(orient="index"), "test": results},
        indent=2, default=float))
    plot(results, chosen, out / f"{subject}E_detectors.png", subject)
    print(table.round(3).to_string())
    print("Saved:", out.relative_to(ne.ROOT))
    return results


def plot(results, chosen, path, subject):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    keys = [("false_start_rate", "False starts (lower is better)"), ("rest_stop_success", "Stops from rest"),
            ("post_cue_moving_rate", "Movement after the cue"), ("steering_accuracy", "Steering accuracy"),
            ("median_start_latency_s", "Median start time (s, x10)")]
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    h = 0.27
    for j, d in enumerate(results):
        vals = [(10 if k == "median_start_latency_s" else 100) * results[d][k] for k, _ in keys]
        bars = ax.barh(np.arange(len(keys)) + (j - 1) * h, vals, h,
                       label=d + (" (chosen on training)" if d == chosen else ""))
        ax.bar_label(bars, fmt="%.1f", padding=2, fontsize=7)
    ax.set_yticks(np.arange(len(keys)), [k[1] for k in keys])
    ax.invert_yaxis()
    ax.set_xlim(0, 112)
    ax.set_title(f"{subject}E: rest detectors (steering = FBCSP-LDA + robust bias)", fontsize=10)
    ax.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subject", default="A01")
    ap.add_argument("--data-dir", type=Path, default=ne.ROOT)
    a = ap.parse_args()
    run(a.subject, a.data_dir)
