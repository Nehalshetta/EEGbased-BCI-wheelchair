"""19 - backward command: tongue imagery -> reverse, with safety rules."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

import nb05_bci_utils as bu
import nb07_bci_control as bc
import nd_eval as ne

STOPPED, MOVING, REVERSING = "STOPPED", "MOVING", "REVERSING"
GRID = dict(thr_back=[0.4, 0.5, 0.6, 0.7, 0.8], back_hits=[2, 3, 4])
MAX_FALSE_REVERSE = 0.05
CLASSES = {0: "left", 1: "right", 2: "feet", 3: "tongue"}


class ReverseController:
    def __init__(self, thr, thr_active, start_hits, stop_after, thr_back, back_hits):
        self.thr, self.thr_active, self.start_hits, self.stop_after = thr, thr_active, start_hits, stop_after
        self.thr_back, self.back_hits = thr_back, back_hits
        self.reset()

    def reset(self, state=STOPPED):
        self.state, self.fwd, self.back, self.misses, self.abort = state, 0, 0, 0, 0

    def update(self, pr, pa, pt):
        active = pa >= self.thr_active
        tongue = active and pt >= self.thr_back
        conf = max(pr, 1 - pr)
        steer = None
        if self.state == STOPPED:
            self.back = self.back + 1 if tongue else 0
            self.fwd = self.fwd + 1 if (active and not tongue) else 0
            if self.back >= self.back_hits:
                self.reset(REVERSING)
            elif self.fwd >= self.start_hits:
                self.reset(MOVING)
        elif self.state == MOVING:
            self.misses = 0 if active else self.misses + 1
            if self.misses >= self.stop_after:
                self.reset(STOPPED)
            elif active and conf >= self.thr:
                steer = "right" if pr >= 0.5 else "left"
        else:  # reversing
            self.misses = 0 if active else self.misses + 1
            self.abort = self.abort + 1 if (active and not tongue) else 0
            if self.misses >= self.stop_after or self.abort >= self.start_hits:
                self.reset(STOPPED)
        return self.state, steer


def p_class(model, windows, k):
    return model.predict_proba(windows)[:, list(model.classes_).index(k)]


def streams(steer, det, four, X, rest, sf, cfg):
    out = []
    for i in range(len(X)):
        sig = np.concatenate([rest[i], X[i]], axis=1)
        s, w = ne.window_starts(sig.shape[-1], sf, cfg["window_length_s"], cfg["decision_stride_s"])
        win = np.stack([sig[:, a:a + w] for a in s])
        rs, rw = ne.window_starts(rest.shape[-1], sf, cfg["window_length_s"], cfg["decision_stride_s"])
        rwin = np.stack([rest[i][:, a:a + rw] for a in rs])
        out.append(dict(t=(s + w) / sf - rest.shape[-1] / sf,
                        pr=bc.p_right(steer, win), pa=bc.p_right(det, win), pt=p_class(four, win, 3),
                        rpr=bc.p_right(steer, rwin), rpa=bc.p_right(det, rwin), rpt=p_class(four, rwin, 3)))
    return out


def train_models(X, y4, rest, sf):
    lr = np.isin(y4, [0, 1])
    steer = ne.build_model("FBCSP-LDA", sf).fit(bu.crop(X[lr], sf, (0.5, 2.5)), y4[lr])
    four = ne.build_model("FBCSP-LDA", sf).fit(bu.crop(X, sf, (0.5, 2.5)), y4)
    det = bc.train_detector(X, rest, sf)
    return steer, det, four


def replay(strs, y4, settings, thr_back=None, back_hits=None):
    """thr_back=none -> forward-only controller (no reverse), for comparison."""
    rows, stops = [], []
    use_reverse = thr_back is not None
    tracker = ne.BiasTracker(**ne.ADAPTIVE_ROBUST)
    for i, s in enumerate(strs):
        label = CLASSES[int(y4[i])]
        ctrl = ReverseController(**settings, thr_back=thr_back if use_reverse else 2.0,
                                 back_hits=back_hits if use_reverse else 10 ** 6)
        false_start = fwd_post = rev_post = False
        correct = wrong = 0
        d0 = tracker.offset()
        for t, p, a, pt in zip(s["t"], s["pr"], s["pa"], s["pt"]):
            q = float(ne.shift(p, tracker.offset()))
            state, steer = ctrl.update(q, a, pt)
            tracker.update(p, a >= settings["thr_active"])
            if t <= 0 and state != STOPPED:
                false_start = True
            if t > 0:
                fwd_post |= state == MOVING
                rev_post |= state == REVERSING
                if state == MOVING and steer and label in ("left", "right"):
                    correct += int(steer == label)
                    wrong += int(steer != label)
        rows.append(dict(trial=i, label=label, false_start=false_start, forward_after_cue=fwd_post,
                         reverse_after_cue=rev_post, correct_steering=correct, incorrect_steering=wrong))
        ctrl = ReverseController(**settings, thr_back=thr_back if use_reverse else 2.0,
                                 back_hits=back_hits if use_reverse else 10 ** 6)
        ctrl.reset(REVERSING if use_reverse else MOVING)
        stopped = False
        for p, a, pt in zip(s["rpr"], s["rpa"], s["rpt"]):
            if ctrl.update(float(ne.shift(p, d0)), a, pt)[0] == STOPPED:
                stopped = True
                break
        stops.append(stopped)
    df = pd.DataFrame(rows)
    tongue, other = df[df.label == "tongue"], df[df.label != "tongue"]
    lr = df[df.label.isin(["left", "right"])]
    C, W = lr.correct_steering.sum(), lr.incorrect_steering.sum()
    return df, dict(
        reverse_on_tongue_trials=float(tongue.reverse_after_cue.mean()) if len(tongue) else np.nan,
        forward_on_tongue_trials=float(tongue.forward_after_cue.mean()) if len(tongue) else np.nan,
        false_reverse_on_other_trials=float(other.reverse_after_cue.mean()),
        forward_on_left_right_feet_trials=float(other.forward_after_cue.mean()),
        steering_accuracy_left_right=float(C / (C + W)) if C + W else np.nan,
        false_start_rate=float(df.false_start.mean()),
        stop_from_rest=float(np.mean(stops)),
        n_trials=int(len(df)), n_tongue=int(len(tongue)))


def run(subject="A01", data_dir=ne.ROOT):
    cfg = ne.load_config()
    sf = cfg["sfreq"]
    settings = ne.controller_settings(cfg)
    ne.available_subjects([subject], data_dir)
    out = ne.new_run_folder("19_backward_command_results")

    print(f"1) Choosing reverse settings on {subject}T (6 folds, out-of-fold) ...", flush=True)
    Xt, yt, rt = ne.load_session_4class_rest(subject, "T", data_dir)
    oof = [None] * len(Xt)
    for test in ne.contiguous_folds(len(Xt), 6):
        train = np.setdiff1d(np.arange(len(Xt)), test)
        m = train_models(Xt[train], yt[train], rt[train], sf)
        for i, s in zip(test, streams(*m, Xt[test], rt[test], sf, cfg)):
            oof[i] = s
    grid = []
    for tb, bh in itertools.product(GRID["thr_back"], GRID["back_hits"]):
        _, r = replay(oof, yt, settings, tb, bh)
        grid.append(dict(thr_back=tb, back_hits=bh, **r))
    grid = pd.DataFrame(grid)
    grid.to_csv(out / f"{subject}T_reverse_grid.csv", index=False)
    ok = grid[grid.false_reverse_on_other_trials <= MAX_FALSE_REVERSE]
    pick = (ok.sort_values(["reverse_on_tongue_trials", "false_reverse_on_other_trials"], ascending=[False, True])
            if not ok.empty else grid.sort_values("false_reverse_on_other_trials")).iloc[0]
    chosen = dict(thr_back=float(pick.thr_back), back_hits=int(pick.back_hits))
    print("   chosen on training data:", chosen, flush=True)

    print(f"2) Testing once on {subject}E ...", flush=True)
    Xe, ye, re_ = ne.load_session_4class_rest(subject, "E", data_dir)
    m = train_models(Xt, yt, rt, sf)
    test_streams = streams(*m, Xe, re_, sf, cfg)
    results = {}
    for name, kw in (("forward_only", {}), ("with_reverse", chosen)):
        df, r = replay(test_streams, ye, settings, **kw)
        df.to_csv(out / f"{subject}E_{name}_trials.csv", index=False)
        results[name] = r
    table = pd.DataFrame(results)
    table.to_csv(out / f"{subject}E_comparison.csv")
    (out / "summary.json").write_text(json.dumps(
        {"subject": subject, "grid": GRID, "rule": f"max tongue reverse, false reverse <= {MAX_FALSE_REVERSE}",
         "chosen_on_training": chosen, "test": results}, indent=2, default=float))
    plot(results, chosen, out / f"{subject}E_backward.png", subject)
    print(table.round(3).to_string())
    print("Saved:", out.relative_to(ne.ROOT))
    return results


def plot(results, chosen, path, subject):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    keys = [("reverse_on_tongue_trials", "Tongue trials: reversed (goal)"),
            ("false_reverse_on_other_trials", "Other trials: reversed by mistake"),
            ("forward_on_left_right_feet_trials", "Left/right/feet trials: moved forward"),
            ("steering_accuracy_left_right", "Steering accuracy (left/right trials)"),
            ("false_start_rate", "False starts during rest"),
            ("stop_from_rest", "Stops from rest")]
    fig, ax = plt.subplots(figsize=(7.8, 4.4))
    h = 0.38
    for j, (name, label) in enumerate((("forward_only", "Forward only"),
                                       ("with_reverse", f"With reverse (tongue >= {chosen['thr_back']}, "
                                                        f"{chosen['back_hits']} windows)"))):
        vals = [100 * results[name][k] for k, _ in keys]
        bars = ax.barh(np.arange(len(keys)) + (j - 0.5) * h, vals, h, label=label)
        ax.bar_label(bars, fmt="%.1f%%", padding=2, fontsize=7)
    ax.set_yticks(np.arange(len(keys)), [k[1] for k in keys])
    ax.invert_yaxis()
    ax.set_xlim(0, 112)
    ax.set_xlabel("Percent")
    ax.set_title(f"{subject}E: backward command (settings chosen on {subject}T)", fontsize=10)
    ax.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subject", default="A01")
    ap.add_argument("--data-dir", type=Path, default=ne.ROOT)
    a = ap.parse_args()
    run(a.subject, a.data_dir)
