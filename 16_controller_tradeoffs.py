"""16 - start/stop settings: a safety-versus-effort trade-off map."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

import nb05_bci_utils as bu
import nb07_bci_control as bc
import nd_eval as ne

GRID = dict(thr_active=[0.6, 0.7, 0.8, 0.9], start_hits=[1, 2, 3, 4], stop_after=[2, 3, 4, 6, 8])
MIN_MOVING, MIN_STOPS, MAX_START_S = 0.85, 0.85, 2.5


def training_streams(Xt, yt, rt, sf, cfg):
    """out-of-fold probabilities on the training session (6 time-ordered."""
    streams, labels = [None] * len(Xt), yt.copy()
    for test in ne.contiguous_folds(len(Xt), 6):
        train = np.setdiff1d(np.arange(len(Xt)), test)
        model = ne.csp_lda().fit(bu.crop(Xt[train], sf, (0.5, 2.5)), yt[train])
        det = bc.train_detector(Xt[train], rt[train], sf)
        for i, s in zip(test, ne.stream_probabilities(model, det, Xt[test], rt[test], sf, cfg)):
            streams[i] = s
    return streams, labels


def evaluate_grid(streams, y, cfg):
    rows = []
    for a, h, s in itertools.product(GRID["thr_active"], GRID["start_hits"], GRID["stop_after"]):
        settings = ne.controller_settings(cfg, thr_active=a, start_hits=h, stop_after=s)
        trials, stops = ne.replay(streams, y, settings)
        rows.append(dict(thr_active=a, start_hits=h, stop_after=s, **ne.summarize(trials, stops)))
    return pd.DataFrame(rows)


def choose(grid, cfg):
    orig = grid[(grid.thr_active == cfg["active_threshold"]) & (grid.start_hits == cfg["start_hits"])
                & (grid.stop_after == cfg["stop_after"])].iloc[0]
    ok = grid[(grid.post_cue_moving_rate >= MIN_MOVING) & (grid.rest_stop_success >= MIN_STOPS)
              & (grid.median_start_latency_s <= MAX_START_S)]
    if ok.empty:
        ok = grid[grid.post_cue_moving_rate >= 0.8]
    safest = ok.sort_values(["false_start_rate", "movement_per_imagery"], ascending=[True, False]).iloc[0]
    ok2 = grid[(grid.false_start_rate <= orig.false_start_rate) & (grid.rest_stop_success >= MIN_STOPS)
               & (grid.post_cue_moving_rate >= MIN_MOVING)]
    low = (ok2 if not ok2.empty else grid).sort_values(
        ["movement_per_imagery", "false_start_rate"], ascending=[False, True]).iloc[0]
    pick = lambda r: dict(thr_active=float(r.thr_active), start_hits=int(r.start_hits), stop_after=int(r.stop_after))
    return {"original": pick(orig), "safest": pick(safest), "low_effort": pick(low)}


def plot_map(grid, chosen, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    sc = ax.scatter(100 * grid.false_start_rate, grid.movement_per_imagery,
                    c=grid.mean_stop_latency_s, cmap="viridis", s=28, alpha=0.85)
    fig.colorbar(sc, ax=ax, label="Mean stop time from rest (s)")
    marks = {"original": ("o", "Original"), "safest": ("s", "Safest"),
             "low_effort": ("^", "Low effort")}
    for name, (m, label) in marks.items():
        c = chosen[name]
        r = grid[(grid.thr_active == c["thr_active"]) & (grid.start_hits == c["start_hits"])
                 & (grid.stop_after == c["stop_after"])].iloc[0]
        ax.scatter(100 * r.false_start_rate, r.movement_per_imagery, marker=m, s=150,
                   facecolors="none", edgecolors="red", linewidths=2,
                   label=f"{label}: {c['thr_active']:.1f} / {c['start_hits']} / {c['stop_after']}")
    ax.set_xlabel("False starts during rest (% of trials, lower is safer)")
    ax.set_ylabel("Movement per imagery (s/s, higher = less effort)")
    ax.set_title("A01T: start/stop settings (activity threshold / start windows / stop windows)", fontsize=9)
    ax.legend(fontsize=7, loc="best")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_test(results, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    keys = [("false_start_rate", "False starts (lower is better)", 100),
            ("rest_stop_success", "Stops from rest", 100),
            ("post_cue_moving_rate", "Movement after the cue", 100),
            ("steering_accuracy", "Steering accuracy", 100),
            ("movement_per_imagery", "Movement per imagery (x100)", 100)]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    h = 0.27
    for j, name in enumerate(results):
        vals = [f * results[name][k] for k, _, f in keys]
        bars = ax.barh(np.arange(len(keys)) + (j - 1) * h, vals, h, label=name)
        ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=7)
    ax.set_yticks(np.arange(len(keys)), [k[1] for k in keys])
    ax.invert_yaxis()
    ax.set_title("A01E (tested once): original vs settings chosen on A01T", fontsize=10)
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def run(subject="A01", data_dir=ne.ROOT):
    cfg = ne.load_config()
    sf = cfg["sfreq"]
    out = ne.new_run_folder("16_controller_tradeoffs_results")

    print(f"1) Replaying {np.prod([len(v) for v in GRID.values()])} settings on {subject}T ...", flush=True)
    Xt, yt, rt = ne.load_session(subject, "T", data_dir)
    streams, labels = training_streams(Xt, yt, rt, sf, cfg)
    grid = evaluate_grid(streams, labels, cfg)
    grid.to_csv(out / f"{subject}T_grid.csv", index=False)
    chosen = choose(grid, cfg)
    print("   chosen on training data:", chosen, flush=True)
    plot_map(grid, chosen, out / f"{subject}T_tradeoff_map.png")

    print(f"2) Testing once on {subject}E ...", flush=True)
    Xe, ye, re_ = ne.load_session(subject, "E", data_dir)
    model = ne.csp_lda().fit(bu.crop(Xt, sf, (0.5, 2.5)), yt)
    det = bc.train_detector(Xt, rt, sf)
    test_streams = ne.stream_probabilities(model, det, Xe, re_, sf, cfg)
    results = {}
    for name, c in chosen.items():
        trials, stops = ne.replay(test_streams, ye, ne.controller_settings(cfg, **c))
        trials.to_csv(out / f"{subject}E_{name}_trials.csv", index=False)
        results[name] = ne.summarize(trials, stops)
    table = pd.DataFrame(results)
    table.to_csv(out / f"{subject}E_comparison.csv")
    plot_test(results, out / f"{subject}E_comparison.png")
    (out / "summary.json").write_text(json.dumps(
        {"subject": subject, "grid": GRID, "rules": dict(min_moving=MIN_MOVING, min_stops=MIN_STOPS,
         max_start_s=MAX_START_S), "chosen_on_training": chosen, "test": results}, indent=2, default=float))
    print(table.round(3).to_string())
    print("Saved:", out.relative_to(ne.ROOT))
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subject", default="A01")
    ap.add_argument("--data-dir", type=Path, default=ne.ROOT)
    a = ap.parse_args()
    run(a.subject, a.data_dir)
