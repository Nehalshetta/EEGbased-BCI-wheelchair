"""22 - hybrid start (pfurtscheller et al. 2010): strict to start,."""
import argparse
import json
from importlib import import_module
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import nb05_bci_utils as bu
import nd_eval as ne

train_detector = import_module("20_detector_upgrade").train_detector
VARIANTS = ("original", "stricter single (hits 3)", "consensus start")
MIN_MOVING, MIN_STOPS = 0.85, 0.85


def make_streams(steer, det_csp, det_riem, X, rest, sf, cfg):
    """steering + csp-lda streams, with the consensus start signal attached."""
    base = ne.stream_probabilities(steer, det_csp, X, rest, sf, cfg)
    riem = ne.stream_probabilities(det_riem, det_riem, X, rest, sf, cfg)   # only 'pa' is used
    cons = [dict(b, pa_start=np.minimum(b["pa"], r["pa"])) for b, r in zip(base, riem)]
    return base, cons


def evaluate_all(base, cons, y, cfg):
    runs = {"original": (base, ne.controller_settings(cfg)),
            "stricter single (hits 3)": (base, ne.controller_settings(cfg, start_hits=3)),
            "consensus start": (cons, ne.controller_settings(cfg))}
    out = {}
    for name, (streams, settings) in runs.items():
        trials, stops = ne.replay(streams, y, settings, tracker=ne.BiasTracker(**ne.ADAPTIVE_ROBUST))
        out[name] = (trials, stops, ne.summarize(trials, stops))
    return out


def run(subject="A01", data_dir=ne.ROOT):
    cfg = ne.load_config()
    sf = cfg["sfreq"]
    ne.available_subjects([subject], data_dir)
    out = ne.new_run_folder("22_pfurtscheller_hybrid_start_results")
    Xt, yt, rt = ne.load_session(subject, "T", data_dir)
    Xe, ye, re_ = ne.load_session(subject, "E", data_dir)

    print(f"1) Choosing the start rule on {subject}T (6 folds, out-of-fold replay) ...", flush=True)
    oof_b, oof_c = [None] * len(Xt), [None] * len(Xt)
    for test in ne.contiguous_folds(len(Xt), 6):
        tr = np.setdiff1d(np.arange(len(Xt)), test)
        steer = ne.build_model("FBCSP-LDA", sf).fit(bu.crop(Xt[tr], sf, (0.5, 2.5)), yt[tr])
        d_csp = train_detector("CSP-LDA", Xt[tr], rt[tr], sf)
        d_rie = train_detector("Riemann-TS-LR", Xt[tr], rt[tr], sf)
        b, c = make_streams(steer, d_csp, d_rie, Xt[test], rt[test], sf, cfg)
        for j, i in enumerate(test):
            oof_b[i], oof_c[i] = b[j], c[j]
    train = pd.DataFrame([dict(variant=k, **v[2]) for k, v in evaluate_all(oof_b, oof_c, yt, cfg).items()])
    for _, r in train.iterrows():
        print(f"   {r.variant:26s} false starts {r.false_start_rate:.3f}  movement {r.post_cue_moving_rate:.3f}"
              f"  stops {r.rest_stop_success:.3f}  start time {r.median_start_latency_s:.2f}s", flush=True)
    train.to_csv(out / f"{subject}T_rule_choice.csv", index=False)
    ok = train[(train.post_cue_moving_rate >= MIN_MOVING) & (train.rest_stop_success >= MIN_STOPS)]
    chosen = (ok if not ok.empty else train).sort_values(["false_start_rate", "post_cue_moving_rate"],
                                                       ascending=[True, False], kind="stable").iloc[0].variant
    print("   chosen on training data:", chosen, flush=True)

    print(f"2) Testing all variants once on {subject}E ...", flush=True)
    steer = ne.build_model("FBCSP-LDA", sf).fit(bu.crop(Xt, sf, (0.5, 2.5)), yt)
    d_csp = train_detector("CSP-LDA", Xt, rt, sf)
    d_rie = train_detector("Riemann-TS-LR", Xt, rt, sf)
    if subject == "A01":
        joblib.dump({"model": d_rie, "window": (0.5, 2.5), "sfreq": sf, "name": "Riemann-TS-LR rest detector"},
                    ne.ROOT / "22_riemann_rest_detector_A01.joblib")
    b, c = make_streams(steer, d_csp, d_rie, Xe, re_, sf, cfg)
    results = {}
    for name, (trials, stops, r) in evaluate_all(b, c, ye, cfg).items():
        trials.to_csv(out / f"{subject}E_{name.split(' (')[0].replace(' ', '_')}_trials.csv", index=False)
        results[name] = r
    table = pd.DataFrame(results)
    table.to_csv(out / f"{subject}E_comparison.csv")
    (out / "summary.json").write_text(json.dumps(
        {"subject": subject, "steering": "FBCSP-LDA + robust bias", "chosen_on_training": chosen,
         "rule": f"fewest false starts with movement >= {MIN_MOVING} and stops >= {MIN_STOPS}",
         "training": train.set_index("variant").round(4).to_dict(orient="index"), "test": results},
        indent=2, default=float))
    plot(results, chosen, out / f"{subject}E_consensus_start.png", subject)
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
    ax.set_title(f"{subject}E: start rules (steering = FBCSP-LDA + robust bias)", fontsize=10)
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
