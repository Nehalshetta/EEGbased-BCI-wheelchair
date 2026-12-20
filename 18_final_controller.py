"""18 - final controller: filter-bank csp steering + robust adaptive bias."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import nb05_bci_utils as bu
import nb07_bci_control as bc
import nd_eval as ne

VARIANTS = (("original", "CSP-LDA", False), ("robust", "CSP-LDA", True),
            ("fbcsp", "FBCSP-LDA", False), ("fbcsp_robust", "FBCSP-LDA", True))
LABELS = {"original": "Original (CSP-LDA)", "robust": "CSP-LDA + robust bias",
          "fbcsp": "FBCSP-LDA", "fbcsp_robust": "FBCSP-LDA + robust bias (final)"}


def run(subjects=("A01",), data_dir=ne.ROOT):
    cfg = ne.load_config()
    sf = cfg["sfreq"]
    settings = ne.controller_settings(cfg)
    subjects = ne.available_subjects(subjects, data_dir)
    out = ne.new_run_folder("18_final_controller_results")
    rows = []
    for subject in subjects:
        Xt, yt, rt = ne.load_session(subject, "T", data_dir)
        Xe, ye, re_ = ne.load_session(subject, "E", data_dir)
        detector = bc.train_detector(Xt, rt, sf)
        streams = {}
        for model_name in ("CSP-LDA", "FBCSP-LDA"):
            model = ne.build_model(model_name, sf).fit(bu.crop(Xt, sf, (0.5, 2.5)), yt)
            streams[model_name] = ne.stream_probabilities(model, detector, Xe, re_, sf, cfg)
        for name, model_name, adaptive in VARIANTS:
            tracker = ne.BiasTracker(**ne.ADAPTIVE_ROBUST) if adaptive else None
            trials, stops = ne.replay(streams[model_name], ye, settings, tracker=tracker)
            trials.to_csv(out / f"{subject}_{name}_trials.csv", index=False)
            row = dict(subject=subject, controller=name, **ne.summarize(trials, stops))
            rows.append(row)
            print(f"{subject} {LABELS[name]:32s} steering {row['steering_accuracy']:.3f} "
                  f"(L {row['steering_left']:.3f} / R {row['steering_right']:.3f})  "
                  f"false starts {row['false_start_rate']:.3f}  stops {row['rest_stop_success']:.3f}",
                  flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(out / "comparison.csv", index=False)
    keys = ["steering_accuracy", "steering_left", "steering_right", "steering_gap", "false_start_rate",
            "post_cue_moving_rate", "rest_stop_success", "median_start_latency_s", "movement_per_imagery"]
    means = table.groupby("controller")[keys].mean().loc[[v[0] for v in VARIANTS]]
    (out / "summary.json").write_text(json.dumps(
        {"subjects": subjects, "robust_settings": ne.ADAPTIVE_ROBUST,
         "mean_over_subjects": means.round(4).to_dict(orient="index")}, indent=2, default=float))
    plot(means, out / "final_controller.png", subjects)
    print(means.round(3).to_string())
    print("Saved:", out.relative_to(ne.ROOT))
    return table


def plot(means, path, subjects):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    keys = [("steering_left", "Steering, left trials"), ("steering_right", "Steering, right trials"),
            ("steering_accuracy", "Steering, all trials"), ("post_cue_moving_rate", "Movement after the cue"),
            ("rest_stop_success", "Stops from rest"), ("false_start_rate", "False starts (lower is better)")]
    fig, ax = plt.subplots(figsize=(8, 5.4))
    h = 0.2
    for j, name in enumerate(means.index):
        vals = [100 * means.loc[name, k] for k, _ in keys]
        bars = ax.barh(np.arange(len(keys)) + (j - 1.5) * h, vals, h, label=LABELS[name])
        ax.bar_label(bars, fmt="%.1f%%", padding=2, fontsize=6.5)
    ax.set_yticks(np.arange(len(keys)), [k[1] for k in keys])
    ax.invert_yaxis()
    ax.set_xlim(0, 112)
    ax.set_xlabel("Percent")
    ax.set_title(f"Evaluation session ({', '.join(subjects)}): original vs final controller", fontsize=10)
    ax.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subjects", nargs="+", default=["A01"])
    ap.add_argument("--data-dir", type=Path, default=ne.ROOT)
    a = ap.parse_args()
    run(a.subjects, a.data_dir)
