"""17 - classifier comparison: csp-lda vs csp-svm vs filter-bank csp vs."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score, cohen_kappa_score
from sklearn.model_selection import StratifiedKFold, cross_val_score

import nb05_bci_utils as bu
import nd_eval as ne

WINDOW = (0.5, 2.5)
TASKS = {"left_right": [0, 1], "four_class": [0, 1, 2, 3]}


def run(subjects=ne.SUBJECTS, data_dir=ne.ROOT, models=ne.MODEL_NAMES):
    cfg = ne.load_config()
    sf = cfg["sfreq"]
    subjects = ne.available_subjects(subjects, data_dir)
    out = ne.new_run_folder("17_classifier_comparison_results")
    rows = []
    for subject in subjects:
        Xt4, yt4 = ne.load_session_4class(subject, "T", data_dir)
        Xe4, ye4 = ne.load_session_4class(subject, "E", data_dir)
        for task, classes in TASKS.items():
            mt, me = np.isin(yt4, classes), np.isin(ye4, classes)
            Xt, yt = bu.crop(Xt4[mt], sf, WINDOW), yt4[mt]
            Xe, ye = bu.crop(Xe4[me], sf, WINDOW), ye4[me]
            cv = StratifiedKFold(5, shuffle=True, random_state=42)
            for name in models:
                model = ne.build_model(name, sf)
                cv_acc = cross_val_score(clone(model), Xt, yt, cv=cv).mean()
                pred = clone(model).fit(Xt, yt).predict(Xe)
                row = dict(subject=subject, task=task, model=name, train_cv_accuracy=float(cv_acc),
                           test_accuracy=float(accuracy_score(ye, pred)),
                           test_kappa=float(cohen_kappa_score(ye, pred)),
                           n_train=int(len(yt)), n_test=int(len(ye)))
                for c in classes:
                    row[f"recall_class{c}"] = float((pred[ye == c] == c).mean())
                rows.append(row)
                print(f"{subject} {task:10s} {name:14s} CV {cv_acc:.3f}  test {row['test_accuracy']:.3f}", flush=True)
            pd.DataFrame(rows).to_csv(out / "per_subject.csv", index=False)

    table = pd.DataFrame(rows)
    means = table.groupby(["task", "model"])[["train_cv_accuracy", "test_accuracy", "test_kappa"]].agg(["mean", "std"])
    means.to_csv(out / "mean_sd.csv")
    best = {task: table[table.task == task].groupby("model").train_cv_accuracy.mean().idxmax()
            for task in TASKS}
    paired = {}
    for task in TASKS:
        piv = table[table.task == task].pivot(index="subject", columns="model", values="test_accuracy")
        paired[task] = {m: {"mean_change_vs_CSP-LDA": float((piv[m] - piv["CSP-LDA"]).mean()),
                            "subjects_better": int((piv[m] > piv["CSP-LDA"]).sum()),
                            "subjects": int(len(piv))} for m in piv.columns if m != "CSP-LDA"}
    summary = {"chosen_by_training_cv": best, "paired_vs_CSP-LDA": paired,
               "means": {f"{t}|{m}": {f"{k[0]}_{k[1]}": float(v) for k, v in means.loc[(t, m)].items()}
                         for t, m in means.index}}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    plot(table, best, out / "classifier_comparison.png")

    if "A01" in subjects:
        Xt4, yt4 = ne.load_session_4class("A01", "T", data_dir)
        m = np.isin(yt4, [0, 1])
        model = ne.build_model(best["left_right"], sf).fit(bu.crop(Xt4[m], sf, WINDOW), yt4[m])
        joblib.dump({"model": model, "window": WINDOW, "sfreq": sf, "name": best["left_right"]},
                    ne.ROOT / "17_best_left_right_model_A01.joblib")
    print(means.round(3).to_string())
    print("Chosen by training CV:", best)
    print("Saved:", out.relative_to(ne.ROOT))
    return table


def plot(table, best, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, (task, title, chance) in zip(axes, (("left_right", "Left vs right", 50),
                                                ("four_class", "Four classes", 25))):
        sub = table[table.task == task]
        models = list(dict.fromkeys(sub.model))
        for j, m in enumerate(models):
            vals = 100 * sub[sub.model == m].test_accuracy.values
            ax.bar(j, vals.mean(), color="#9ecae1" if m != best[task] else "#3182bd")
            ax.scatter(np.full(len(vals), j) + np.linspace(-0.2, 0.2, len(vals)), vals,
                       s=12, color="black", zorder=3)
            ax.text(j, vals.mean() + 1, f"{vals.mean():.1f}", ha="center", fontsize=8)
        ax.axhline(chance, ls="--", color="gray", lw=1)
        ax.set_xticks(range(len(models)), models, rotation=20, fontsize=8)
        ax.set_title(f"{title} (dark = chosen by training CV)", fontsize=9)
        ax.set_ylim(0, 105)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("Accuracy on the E session (%) - mean bar, dots = participants")
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subjects", nargs="+", default=list(ne.SUBJECTS))
    ap.add_argument("--data-dir", type=Path, default=ne.ROOT)
    a = ap.parse_args()
    run(a.subjects, a.data_dir)
