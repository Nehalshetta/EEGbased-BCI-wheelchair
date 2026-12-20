"""24 - navigation test (sorensen et al. 2026) and a projected errp."""
import argparse
import json
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd

import nd_eval as ne

drive = import_module("21_simulation").drive
DT = 0.25
WALL_X, WALL_Y_LO, WALL_Y_HI, TARGET_X = 2.5, -1.0, 4.0, 1.0
MI_END = 4.0
ERRP = {"start": (0.9519, 0.1444), "motion": (0.9445, 0.1852)}   # (tpr, fpr), soriano-segura et al. 2026
LATENCIES = (0.5, 1.0)
REFRACTORY_S = 2.0
N_REP = 200


def latest_traces():
    runs = sorted((ne.ROOT / "23_lindig_leon_rebound_stop_results").glob("*/traces.json"))
    if not runs:
        raise SystemExit("Run 23_lindig_leon_rebound_stop.py first (its traces.json is the input).")
    return runs[-1]


def episodes(mask):
    """(start, end) index pairs of consecutive true runs."""
    m = np.r_[False, np.asarray(mask, bool), False].astype(int)
    d = np.diff(m)
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def apply_errp(t, states, steers, expected, latency_s, rng):
    t = np.asarray(t)
    st, sv = list(states), list(steers)
    lat = int(round(latency_s / DT))
    ref = int(round(REFRACTORY_S / DT))
    tpr, fpr = ERRP["start"]
    blocked_until = -1
    for a, b in episodes([s == "MOVING" for s in st]):      # movement starts
        if a <= blocked_until:
            continue
        wrong = t[a] <= 0 or t[a] > MI_END
        if rng.random() < (tpr if wrong else fpr):
            cut = a + lat
            for j in range(cut, min(cut + ref, len(st))):
                st[j], sv[j] = "STOPPED", None
            blocked_until = cut + ref
    tpr, fpr = ERRP["motion"]
    for side in ("left", "right"):                           # turns
        for a, b in episodes([m == "MOVING" and s == side for m, s in zip(st, sv)]):
            if rng.random() < (tpr if side != expected else fpr):
                for j in range(a + lat, b):
                    sv[j] = None
    return st, sv


def navigate(t, states, steers, expected):
    t = np.asarray(t)
    path = drive(states, steers)
    x, y = path[:, 0], path[:, 1]
    step = np.r_[np.hypot(x[0], y[0]), np.hypot(np.diff(x), np.diff(y))]
    sign = 1 if expected == "right" else -1
    hit = np.flatnonzero(sign * x >= TARGET_X)
    wrong = np.flatnonzero(-sign * x >= TARGET_X)
    reached = len(hit) > 0 and (len(wrong) == 0 or hit[0] < wrong[0])
    return dict(
        completed=reached,
        completion_time_s=float(t[hit[0]]) if reached else np.nan,
        path_efficiency=float(TARGET_X / step[:hit[0] + 1].sum()) if reached else np.nan,
        wrong_target=len(wrong) > 0 and (len(hit) == 0 or wrong[0] < hit[0]),
        collision=bool(((np.abs(x) >= WALL_X) | (y <= WALL_Y_LO) | (y >= WALL_Y_HI)).any()),
        rest_distance=float(step[t <= 0].sum()), overrun_distance=float(step[t > MI_END].sum()))


def evaluate(trials, errp_latency=None, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for tr in trials:
        st, sv = tr["state"], tr["steer"]
        if errp_latency is not None:
            st, sv = apply_errp(tr["t"], st, sv, tr["label"], errp_latency, rng)
        rows.append(navigate(tr["t"], st, sv, tr["label"]))
    d = pd.DataFrame(rows)
    return dict(completion_rate=d.completed.mean(), completion_time_s=d.completion_time_s.median(),
                path_efficiency=d.path_efficiency.mean(), wrong_target_rate=d.wrong_target.mean(),
                collision_rate=d.collision.mean(), rest_distance=d.rest_distance.mean(),
                overrun_distance=d.overrun_distance.mean())


def run(traces_path=None):
    path = Path(traces_path) if traces_path else latest_traces()
    traces = json.loads(path.read_text())
    meta = path.parent / "summary.json"
    subject = json.loads(meta.read_text()).get("subject", "A01") if meta.is_file() else "A01"
    out = ne.new_run_folder("24_sorensen_soriano_navigation_results")
    stop_variants = {"original stop": traces["original"],
                     "rebound stop": next(v for k, v in traces.items() if k.startswith("rebound stop"))}
    rows = []
    for name, trials in stop_variants.items():
        rows.append(dict(controller=name, errp="none", **evaluate(trials)))
        for lat in LATENCIES:
            reps = pd.DataFrame([evaluate(trials, lat, seed) for seed in range(N_REP)])
            rows.append(dict(controller=name, errp=f"projected, {lat:.1f} s latency", **reps.mean().to_dict()))
            print(f"   {name:13s} + ErrP {lat:.1f} s done", flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(out / "navigation_comparison.csv", index=False)
    (out / "summary.json").write_text(json.dumps(
        {"subject": subject, "input": str(path.relative_to(ne.ROOT)) if path.is_relative_to(ne.ROOT) else str(path),
         "sources": {"navigation measures": "Sorensen et al. 2026, Appl. Sci. 16:10738",
                     "ErrP rates": "Soriano-Segura et al. 2026, J NeuroEng Rehabil 23:11 (Tables 3-4)"},
         "errp_rates_TPR_FPR": ERRP, "monte_carlo_seeds": N_REP,
         "note": "ErrP rows are projections with published detector rates, not measurements",
         "results": table.round(4).to_dict(orient="records")}, indent=2, default=float))
    plot(table, out / f"{subject}E_navigation_comparison.png", subject)
    print(table.round(3).to_string(index=False))
    print("Saved:", out.relative_to(ne.ROOT))
    return table


def plot(table, path, subject="A01"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    keys = [("completion_rate", "Target reached (%)", 100), ("wrong_target_rate", "Wrong target (%)", 100),
            ("collision_rate", "Wall contact (%)", 100), ("rest_distance", "Moved during rest (units x100)", 100),
            ("overrun_distance", "Moved after imagery (units x100)", 100)]
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    labels = [f"{r.controller}, ErrP {r.errp.replace('projected, ', '')}" for r in table.itertuples()]
    h = 0.8 / len(table)
    for j, (lab, (_, r)) in enumerate(zip(labels, table.iterrows())):
        vals = [s * r[k] for k, _, s in keys]
        bars = ax.barh(np.arange(len(keys)) + (j - (len(table) - 1) / 2) * h, vals, h, label=lab,
                       hatch="//" if r.errp != "none" else None, alpha=0.95 if r.errp == "none" else 0.7)
        ax.bar_label(bars, fmt="%.0f", padding=2, fontsize=6.5)
    ax.set_yticks(np.arange(len(keys)), [k[1] for k in keys])
    ax.invert_yaxis()
    ax.set_title(f"{subject}E navigation (Sorensen measures); hatched = projected ErrP layer", fontsize=10)
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--traces", default=None, help="traces.json from script 23 (default: latest run)")
    run(ap.parse_args().traces)
