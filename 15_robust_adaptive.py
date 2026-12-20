"""15 - robust adaptive steering, validated on all nine participants."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import nb05_bci_utils as bu
import nb07_bci_control as bc
import nd_eval as ne

VARIANTS = {"original": None, "adaptive_v1": ne.ADAPTIVE_V1, "robust": ne.ADAPTIVE_ROBUST}


def run(subjects=ne.SUBJECTS, data_dir=ne.ROOT):
    cfg = ne.load_config()
    sf = cfg["sfreq"]
    settings = ne.controller_settings(cfg)
    subjects = ne.available_subjects(subjects, data_dir)
    out = ne.new_run_folder("15_robust_adaptive_results")
    rows = []
    for subject in subjects:
        Xt, yt, rt = ne.load_session(subject, "T", data_dir)
        Xe, ye, re_ = ne.load_session(subject, "E", data_dir)
        model = ne.csp_lda().fit(bu.crop(Xt, sf, (0.5, 2.5)), yt)
        detector = bc.train_detector(Xt, rt, sf)
        streams = ne.stream_probabilities(model, detector, Xe, re_, sf, cfg)
        for name, params in VARIANTS.items():
            tracker = ne.BiasTracker(**params) if params else None
            trials, stops = ne.replay(streams, ye, settings, tracker=tracker)
            trials.assign(subject=subject).to_csv(out / f"{subject}_{name}_trials.csv", index=False)
            row = dict(subject=subject, variant=name, **ne.summarize(trials, stops),
                       mean_offset=float(trials.offset.mean()))
            rows.append(row)
            print(f"{subject} {name:12s} steer {row['steering_accuracy']:.3f} "
                  f"(L {row['steering_left']:.3f} / R {row['steering_right']:.3f}) "
                  f"false starts {row['false_start_rate']:.3f}", flush=True)
        pd.DataFrame(rows).to_csv(out / "per_subject.csv", index=False)

    table = pd.DataFrame(rows)
    keys = ["steering_accuracy", "steering_left", "steering_right", "steering_gap",
            "false_start_rate", "post_cue_moving_rate", "rest_stop_success", "mean_offset"]
    summary = {
        "all_subjects": {v: {k: {"mean": float(g[k].mean()), "std": float(g[k].std())} for k in keys}
                         for v, g in table.groupby("variant")},
        "A02_A09_only": table[table.subject != "A01"].groupby("variant")[keys].mean().round(4).to_dict(),
        "robust_settings": ne.ADAPTIVE_ROBUST, "adaptive_v1_settings": ne.ADAPTIVE_V1,
    }
    piv = table.pivot(index="subject", columns="variant", values="steering_accuracy")
    summary["robust_minus_original_steering"] = {
        "mean": float((piv.robust - piv.original).mean()),
        "subjects_improved": int((piv.robust > piv.original).sum()),
        "subjects": int(len(piv))}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    plot(table, out)
    print(table.groupby("variant")[keys].mean().round(3).to_string())
    print("Saved:", out.relative_to(ne.ROOT))
    return table


def plot(table, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = {"original": "Original", "adaptive_v1": "Adaptive v1 (script 14)",
             "robust": "Robust adaptive"}
    subjects = list(dict.fromkeys(table.subject))
    x = np.arange(len(subjects))
    h = 0.27
    fig, axes = plt.subplots(2, 1, figsize=(9, 6.5), sharex=True)
    for ax, key, title in ((axes[0], "steering_accuracy", "Steering accuracy after the cue"),
                           (axes[1], "steering_gap", "Gap between left and right steering (lower is better)")):
        for j, v in enumerate(names):
            vals = [100 * table[(table.subject == s) & (table.variant == v)][key].item() for s in subjects]
            ax.bar(x + (j - 1) * h, vals, h, label=names[v])
        ax.set_ylabel("Percent")
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", alpha=0.3)
    axes[1].set_xticks(x, subjects)
    axes[0].legend(fontsize=8, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.08), frameon=False)
    fig.tight_layout()
    fig.savefig(out / "steering_by_participant.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    means = table.groupby("variant")[["steering_left", "steering_right", "steering_accuracy"]].mean()
    fig, ax = plt.subplots(figsize=(7, 3.6))
    labels = ["Left trials", "Right trials", "All trials"]
    for j, v in enumerate(names):
        vals = 100 * means.loc[v].values
        bars = ax.barh(np.arange(3) + (j - 1) * h, vals, h, label=names[v])
        ax.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=7)
    ax.set_yticks(np.arange(3), labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 110)
    ax.set_xlabel("Mean steering accuracy over participants (%)")
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "steering_means.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subjects", nargs="+", default=list(ne.SUBJECTS))
    ap.add_argument("--data-dir", type=Path, default=ne.ROOT)
    a = ap.parse_args()
    run(a.subjects, a.data_dir)
