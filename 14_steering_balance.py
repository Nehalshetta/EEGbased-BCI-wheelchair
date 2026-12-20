"""14 - steering balance: fix the left/right lean of the steering model."""
from pathlib import Path
from datetime import datetime
import argparse
import json

import numpy as np
import pandas as pd

import nb05_bci_utils as bu
import nb07_bci_control as bc

ROOT = Path(__file__).resolve().parent
OFFSET_GRID = np.round(np.arange(-3.0, 3.0001, 0.01), 2)
ADAPT_ALPHA = 0.02


def shift(p, d):
    """move probabilities across the decision boundary by a logit offset d."""
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return 1.0 / (1.0 + np.exp(-(np.log(p / (1 - p)) + d)))


def window_starts(n_samples, sf, win_s, stride_s):
    """window starts exactly as in notebook 11 (alternating 62/63-sample."""
    win = round(win_s * sf)
    starts, i = [], 0
    while (a := round(i * stride_s * sf)) + win <= n_samples:
        starts.append(a)
        i += 1
    return np.asarray(starts), win


def load_config():
    return json.loads((ROOT / "08_controller_config.json").read_text())


def load_pipeline(cfg):
    """return the saved steering pipeline, its training window and sampling."""
    return bc.load_model(str(ROOT / cfg["steer_model"]))


def training_predictions(cfg, pipeline, window):
    """leave-one-run-out p_right on post-cue sliding windows of a01t."""
    from sklearn.base import clone
    X, y, runs, sf = bu.load_train_binary(str(ROOT / "02_A01_preprocessed.npz"),
                                          str(ROOT / "01_A01_trial_summary.csv"))
    starts, win = window_starts(X.shape[-1], sf, cfg["window_length_s"], cfg["decision_stride_s"])
    rows = []
    for run in np.unique(runs):
        train, test = runs != run, runs == run
        model = clone(pipeline).fit(bu.crop(X[train], sf, window), y[train])
        for trial in np.flatnonzero(test):
            windows = np.stack([X[trial][:, a:a + win] for a in starts])
            for a, p in zip(starts, bc.p_right(model, windows)):
                rows.append(dict(run=int(run), trial=int(trial), label=int(y[trial]),
                                 window_end_s=(a + win) / sf, p_right=float(p)))
    return pd.DataFrame(rows)


def window_scores(p, y, d, thr):
    """per-class window accuracy, before and after the confidence gate, for."""
    q = shift(p, d)
    pred = (q >= 0.5).astype(int)
    gated = np.maximum(q, 1 - q) >= thr
    out = {"offset": float(d)}
    for cls, name in ((0, "left"), (1, "right")):
        m = y == cls
        out[f"{name}_window_accuracy"] = float((pred[m] == cls).mean())
        g = m & gated
        out[f"{name}_gated_accuracy"] = float((pred[g] == cls).mean()) if g.any() else np.nan
        out[f"{name}_gated_share"] = float(g.sum() / m.sum())
    out["balanced_window_accuracy"] = (out["left_window_accuracy"] + out["right_window_accuracy"]) / 2
    return out


def choose_offset(oof, thr):
    """offset with the best balanced window accuracy on a01t; ties ->."""
    p, y = oof.p_right.values, oof.label.values
    grid = pd.DataFrame([window_scores(p, y, d, thr) for d in OFFSET_GRID])
    best = grid.balanced_window_accuracy.max()
    tied = grid[np.isclose(grid.balanced_window_accuracy, best)]
    d = float(tied.loc[tied.offset.abs().idxmin(), "offset"])
    return d, grid


def replay(cfg, model, detector, X, y, rest, sf, d, adaptive=False, alpha=ADAPT_ALPHA):
    """notebook 11's replay and rest-stop test, with p_right shifted by d."""
    win_s, stride_s = cfg["window_length_s"], cfg["decision_stride_s"]

    def new_controller():
        return bc.Controller(thr=cfg["steer_threshold"], thr_active=cfg["active_threshold"],
                             start_hits=cfg["start_hits"], stop_after=cfg["stop_after"])

    def probabilities(signal):
        starts, win = window_starts(signal.shape[-1], sf, win_s, stride_s)
        windows = np.stack([signal[:, a:a + win] for a in starts])
        return (starts + win) / sf, bc.p_right(model, windows), bc.p_right(detector, windows)

    def logit(p):
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p))

    rows, stops = [], []
    running_mean = None              # adaptive: mean logit of past active windows
    for trial in range(len(X)):
        expected = "right" if y[trial] == 1 else "left"
        t, raw_pr, pa = probabilities(np.concatenate([rest[trial], X[trial]], axis=1))
        offsets = np.full(len(raw_pr), d, dtype=float)
        if adaptive:                 # causal: each window uses only earlier windows
            for k, (z, a) in enumerate(zip(logit(raw_pr), pa)):
                offsets[k] = d if running_mean is None else -running_mean
                if a >= cfg["active_threshold"]:
                    running_mean = z if running_mean is None else (1 - alpha) * running_mean + alpha * z
        pr = shift(raw_pr, offsets)
        cue_t = t - rest.shape[-1] / sf
        ctrl, previous = new_controller(), bc.STOPPED
        false_start = moved = False
        starts, correct, wrong = [], 0, 0
        for s, p, a in zip(cue_t, pr, pa):
            state, steer = ctrl.update(p, a)
            moving = state == bc.MOVING
            false_start |= bool(s <= 0 and moving)
            if s > 0 and moving:
                moved = True
                if previous == bc.STOPPED:
                    starts.append(float(s))
                if steer in ("left", "right"):
                    correct += int(steer == expected)
                    wrong += int(steer != expected)
            previous = state
        rows.append(dict(trial=trial, label=expected, offset=float(offsets[0]), false_start=false_start,
                         post_cue_moving=moved, new_post_cue_start=bool(starts),
                         start_latency_s=starts[0] if starts else np.nan,
                         correct_steering=correct, incorrect_steering=wrong))
        rt, rp, ra = probabilities(rest[trial])
        rp = shift(rp, offsets[0])
        ctrl = new_controller()
        ctrl.reset(bc.MOVING)
        stop_at = np.nan
        for s, p, a in zip(rt, rp, ra):
            if ctrl.update(p, a)[0] == bc.STOPPED:
                stop_at = float(s)
                break
        stops.append(dict(trial=trial, stopped=bool(np.isfinite(stop_at)),
                          from_first_window_s=stop_at - rt[0] if np.isfinite(stop_at) else np.nan))
    return pd.DataFrame(rows), pd.DataFrame(stops)


def summarize(trial_df, stop_df, model, X, y, sf, window, d, adaptive=False):
    C, I = int(trial_df.correct_steering.sum()), int(trial_df.incorrect_steering.sum())
    p_trial = shift(bc.p_right(model, bu.crop(X, sf, window)), trial_df.offset.values)
    pred = (p_trial >= 0.5).astype(int)
    out = {
        "logit_offset": "adaptive" if adaptive else d,
        "mean_offset_used": float(trial_df.offset.mean()),
        "classification_accuracy": float((pred == y).mean()),
        "classification_left": float((pred[y == 0] == 0).mean()),
        "classification_right": float((pred[y == 1] == 1).mean()),
        "false_start_rate": float(trial_df.false_start.mean()),
        "post_cue_moving_rate": float(trial_df.post_cue_moving.mean()),
        "median_start_latency_s": float(trial_df.start_latency_s.median()),
        "post_cue_steering_accuracy": C / (C + I) if C + I else np.nan,
        "directional_commands": C + I,
        "rest_stop_success_rate": float(stop_df.stopped.mean()),
        "mean_stop_latency_from_first_window_s": float(stop_df.from_first_window_s.mean()),
    }
    for name in ("left", "right"):
        part = trial_df[trial_df.label == name]
        c, w = part.correct_steering.sum(), part.incorrect_steering.sum()
        out[f"steering_{name}"] = float(c / (c + w)) if c + w else np.nan
    return out


def plot(results, d, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    keys = [("steering_left", "Steering, left trials"), ("steering_right", "Steering, right trials"),
            ("post_cue_steering_accuracy", "Steering, all trials"),
            ("classification_accuracy", "Classification (trial)"),
            ("post_cue_moving_rate", "Post-cue movement"),
            ("rest_stop_success_rate", "Rest-only stop success"),
            ("false_start_rate", "False starts (lower is better)")]
    labels = [k[1] for k in keys]
    names = {"original": "Original controller",
             "balanced": f"Fixed offset {d:+.2f} (chosen on A01T)",
             "adaptive": "Adaptive bias (unsupervised, causal)"}
    yy = np.arange(len(keys))
    fig, ax = plt.subplots(figsize=(8, 5.6))
    h = 0.27
    for j, name in enumerate(results):
        vals = [100 * results[name][k] for k, _ in keys]
        bars = ax.barh(yy + (j - 1) * h, vals, h, label=names[name])
        ax.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=7)
    ax.set_yticks(yy, labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 112)
    ax.set_xlabel("Percent")
    ax.set_title("A01E: original vs balanced vs adaptive steering")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=1, fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main(data_dir=ROOT, train_only=False):
    cfg = load_config()
    pipeline, window, sf = load_pipeline(cfg)
    out = ROOT / "14_steering_balance_results" / datetime.now().strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=False)

    print("1) Choosing the offset on A01T (leave-one-run-out, 6 runs) ...", flush=True)
    oof = training_predictions(cfg, pipeline, window)
    d, grid = choose_offset(oof, cfg["steer_threshold"])
    before_t = window_scores(oof.p_right.values, oof.label.values, 0.0, cfg["steer_threshold"])
    after_t = window_scores(oof.p_right.values, oof.label.values, d, cfg["steer_threshold"])
    oof.to_csv(out / "a01t_loro_window_predictions.csv", index=False)
    grid.to_csv(out / "a01t_offset_grid.csv", index=False)
    print(f"   chosen offset d = {d:+.2f}")
    print(f"   A01T window accuracy  left {before_t['left_window_accuracy']:.1%} -> {after_t['left_window_accuracy']:.1%}"
          f" | right {before_t['right_window_accuracy']:.1%} -> {after_t['right_window_accuracy']:.1%}")

    new_cfg = dict(cfg, steer_logit_offset=d,
                   steer_logit_offset_note="p_right' = sigmoid(logit(p_right) + offset); chosen on A01T leave-one-run-out only")
    (ROOT / "14_controller_config.json").write_text(json.dumps(new_cfg, indent=2))
    summary = {"chosen_offset": d, "a01t_loro_before": before_t, "a01t_loro_after": after_t}

    if not train_only:
        print("2) Testing once on A01E (original vs fixed offset vs adaptive) ...", flush=True)
        model, _, _ = bc.load_model(str(ROOT / cfg["steer_model"]))
        detector, _, sf_det = bc.load_model(str(ROOT / cfg["rest_detector"]))
        assert sf == sf_det == cfg["sfreq"]
        d_dir = Path(data_dir)
        from nd_eval import data_file
        X, y, art, rest = bu.load_eval_with_rest(str(data_file("A01", "E", "gdf", d_dir)), str(data_file("A01", "E", "mat", d_dir)))
        keep = ~art & np.isfinite(X).all(axis=(1, 2)) & np.isfinite(rest).all(axis=(1, 2))
        X, y, rest = X[keep], y[keep], rest[keep]
        results = {}
        for name, offset, adaptive in (("original", 0.0, False), ("balanced", d, False),
                                       ("adaptive", 0.0, True)):
            trial_df, stop_df = replay(cfg, model, detector, X, y, rest, sf, offset, adaptive)
            trial_df.to_csv(out / f"a01e_{name}_trials.csv", index=False)
            results[name] = summarize(trial_df, stop_df, model, X, y, sf, window, offset, adaptive)
        table = pd.DataFrame(results)
        table.to_csv(out / "a01e_comparison.csv")
        plot(results, d, out / "a01e_comparison.png")
        summary["a01e"] = results
        print(table.to_string(float_format=lambda v: f"{v:.3f}"))

    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print("Saved:", out.relative_to(ROOT))
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=ROOT, help="folder containing A01E.gdf and A01E.mat")
    ap.add_argument("--train-only", action="store_true", help="only choose the offset on A01T")
    args = ap.parse_args()
    main(args.data_dir, args.train_only)
