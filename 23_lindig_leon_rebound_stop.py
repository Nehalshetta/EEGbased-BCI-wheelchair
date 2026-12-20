"""23 - active stop from the post-imagery rebound (lindig-leon et al.."""
import argparse
import json
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd

import nb07_bci_control as bc
import nd_eval as ne

train_detector = import_module("20_detector_upgrade").train_detector
TMIN, TMAX, MI_END = -3.0, 6.0, 4.0
GRID = [(thr, k) for thr in (0.7, 0.8, 0.9) for k in (1, 2)]
REFRACTORY_S = 2.0
TOL = 0.02


def seg(X, sf, start_s, end_s):
    """samples of continuous trials between start_s and end_s (s from the."""
    return X[..., int(round((start_s - TMIN) * sf)):int(round((end_s - TMIN) * sf))]


def window_stack(X, sf, ends, win=2.0):
    return np.concatenate([seg(X, sf, e - win, e) for e in ends])


def train_models(X, y, sf):
    steer = ne.build_model("FBCSP-LDA", sf).fit(seg(X, sf, 0.5, 2.5), y)
    detector = train_detector("CSP-LDA", seg(X, sf, 0.0, 4.0), seg(X, sf, TMIN, 0.0), sf)
    pos_ends = np.arange(MI_END + 0.75, TMAX + 1e-9, 0.25)     # contain the end of imagery
    neg_ends = np.arange(2.5, MI_END + 1e-9, 0.25)             # fully inside imagery
    Xr = np.concatenate([window_stack(X, sf, pos_ends), window_stack(X, sf, neg_ends)])
    yr = np.r_[np.ones(len(X) * len(pos_ends)), np.zeros(len(X) * len(neg_ends))].astype(int)
    rebound = ne.build_model("FBCSP-LDA", sf).set_params(filterbankcsp__reg="ledoit_wolf").fit(Xr, yr)
    return steer, detector, rebound


def streams(models, X, sf, cfg):
    steer, detector, rebound = models
    s, w = ne.window_starts(X.shape[-1], sf, cfg["window_length_s"], cfg["decision_stride_s"])
    t = (s + w) / sf + TMIN
    out = []
    for i in range(len(X)):
        win = np.stack([X[i][:, a:a + w] for a in s])
        out.append(dict(t=t, pr=bc.p_right(steer, win), pa=bc.p_right(detector, win),
                        pb=bc.p_right(rebound, win)))
    return out


def replay(strm, y, settings, stop_rule=None, refractory=False):
    """continuous replay in recording order (the bias tracker is shared."""
    tracker = ne.BiasTracker(**ne.ADAPTIVE_ROBUST)
    thr_a = settings["thr_active"]
    rows, traces = [], []
    for i, s in enumerate(strm):
        expected = "right" if y[i] == 1 else "left"
        ctrl = bc.Controller(**settings)
        hits, block_until = 0, -np.inf
        states, steers = [], []
        for t, p, a, b in zip(s["t"], s["pr"], s["pa"], s["pb"]):
            q = float(ne.shift(p, tracker.offset()))
            prev = ctrl.state
            if prev == bc.STOPPED and t < block_until:
                ctrl.hits = 0
                state, steer = bc.STOPPED, None
            else:
                state, steer = ctrl.update(q, a)
            tracker.update(p, a >= thr_a)
            if stop_rule is not None and state == bc.MOVING:
                hits = hits + 1 if b >= stop_rule[0] else 0
                if hits >= stop_rule[1]:
                    ctrl.reset(bc.STOPPED)
                    state, steer = bc.STOPPED, None
            if state != bc.MOVING:
                hits = 0
            if refractory and prev == bc.MOVING and state == bc.STOPPED:
                block_until = t + REFRACTORY_S
            states.append(state)
            steers.append(steer)
        rows.append(trial_measures(s["t"], states, steers, expected))
        rows[-1]["trial"] = i
        traces.append(dict(label=expected, t=[round(float(v), 3) for v in s["t"]], state=states, steer=steers))
    return pd.DataFrame(rows), traces


def trial_measures(t, states, steers, expected):
    t = np.asarray(t)
    mv = np.array([s == bc.MOVING for s in states])
    mi = (t > 0) & (t <= MI_END)
    after = t > MI_END
    stops = np.r_[False, mv[:-1] & ~mv[1:]]
    starts = np.r_[mv[0], ~mv[:-1] & mv[1:]]
    first_start = np.argmax(mv) if mv.any() else len(mv)
    moving_at_end = bool(mv[mi][-1]) if mi.any() else False
    stop_idx = np.flatnonzero(after & ~mv)
    latency = float(t[stop_idx[0]] - MI_END) if moving_at_end and len(stop_idx) else np.nan
    c = sum(1 for m, s, k in zip(mv, steers, mi) if m and k and s == expected)
    w = sum(1 for m, s, k in zip(mv, steers, mi) if m and k and s in ("left", "right") and s != expected)
    return dict(label=expected, false_start=bool((mv & (t <= 0)).any()), started_mi=bool((mv & mi).any()),
                interrupted=bool((stops & mi & (np.arange(len(t)) > first_start)).any()),
                moving_mi_windows=int((mv & mi).sum()), mi_windows=int(mi.sum()),
                moving_at_end=moving_at_end, overrun_s=float((mv & after).sum() * 0.25),
                stop_latency_s=latency, still_moving_2s=moving_at_end and not len(stop_idx),
                restarted_after_end=bool((starts & after).any()),
                correct_steering=c, incorrect_steering=w)


def summarize(df):
    m = df[df.moving_at_end]
    C, I = int(df.correct_steering.sum()), int(df.incorrect_steering.sum())
    return dict(false_start_rate=float(df.false_start.mean()),
                post_cue_moving_rate=float(df.started_mi.mean()),
                moving_during_mi=float(df.moving_mi_windows.sum() / max(df.mi_windows.sum(), 1)),
                interruption_rate=float(df.interrupted.mean()),
                trials_moving_at_imagery_end=int(len(m)),
                mean_overrun_s=float(m.overrun_s.mean()) if len(m) else np.nan,
                still_moving_2s=float(m.still_moving_2s.mean()) if len(m) else np.nan,
                median_stop_latency_s=float(m.stop_latency_s.median()) if len(m) else np.nan,
                restarts_after_end=float(df.restarted_after_end.mean()),
                steering_accuracy=C / (C + I) if C + I else np.nan)


def variants(rule):
    return {"original": dict(stop_rule=None, refractory=False),
            "original + refractory": dict(stop_rule=None, refractory=True),
            f"rebound stop (p>={rule[0]}, {rule[1]} win)": dict(stop_rule=rule, refractory=True)}


def run(subject="A01", data_dir=ne.ROOT):
    cfg = ne.load_config()
    sf = cfg["sfreq"]
    settings = ne.controller_settings(cfg)
    ne.available_subjects([subject], data_dir)
    out = ne.new_run_folder("23_lindig_leon_rebound_stop_results")
    Xt, yt = ne.load_session_continuous(subject, "T", data_dir, TMIN, TMAX)
    Xe, ye = ne.load_session_continuous(subject, "E", data_dir, TMIN, TMAX)
    print(f"Trials: {subject}T {len(Xt)}, {subject}E {len(Xe)} (continuous, {TMIN} to {TMAX} s)", flush=True)

    print(f"1) Choosing the rebound stop rule on {subject}T (6 folds, out-of-fold replay) ...", flush=True)
    oof = [None] * len(Xt)
    for test in ne.contiguous_folds(len(Xt), 6):
        tr = np.setdiff1d(np.arange(len(Xt)), test)
        for i, s in zip(test, streams(train_models(Xt[tr], yt[tr], sf), Xt[test], sf, cfg)):
            oof[i] = s
    base = summarize(replay(oof, yt, settings)[0])
    rows = [dict(rule="original", thr=np.nan, k=np.nan, **base)]
    for thr, k in GRID:
        rows.append(dict(rule="rebound", thr=thr, k=k,
                         **summarize(replay(oof, yt, settings, (thr, k), refractory=True)[0])))
    train = pd.DataFrame(rows)
    train.to_csv(out / f"{subject}T_rule_choice.csv", index=False)
    print(train[["rule", "thr", "k", "mean_overrun_s", "median_stop_latency_s", "interruption_rate",
                 "moving_during_mi", "false_start_rate"]].round(3).to_string(index=False), flush=True)
    reb = train[train.rule == "rebound"]
    ok = reb[(reb.interruption_rate <= base["interruption_rate"] + TOL)
             & (reb.moving_during_mi >= base["moving_during_mi"] - TOL)
             & (reb.false_start_rate <= base["false_start_rate"] + TOL)]
    best = (ok if not ok.empty else reb).sort_values(["mean_overrun_s", "interruption_rate"], kind="stable").iloc[0]
    rule = (float(best.thr), int(best.k))
    chosen = f"rebound stop (p>={rule[0]}, {rule[1]} win)" if not ok.empty else "original"
    print("   chosen on training data:", chosen,
          "" if not ok.empty else f"(no rebound setting met the rule; best by overrun was {rule})", flush=True)

    print(f"2) Testing once on {subject}E ...", flush=True)
    models = train_models(Xt, yt, sf)
    se = streams(models, Xe, sf, cfg)
    results, traces = {}, {}
    for name, kw in variants(rule).items():
        df, tr = replay(se, ye, settings, **kw)
        df.to_csv(out / f"{subject}E_{name.split(' (')[0].replace(' + ', '_').replace(' ', '_')}_trials.csv", index=False)
        results[name], traces[name] = summarize(df), tr
    table = pd.DataFrame(results)
    table.to_csv(out / f"{subject}E_comparison.csv")
    (out / "traces.json").write_text(json.dumps(traces))
    rebound_trace = dict(t=[float(v) for v in se[0]["t"]], mean_p=np.mean([s["pb"] for s in se], axis=0).tolist())
    (out / "summary.json").write_text(json.dumps(
        {"subject": subject, "sources": ["Lindig-Leon, Bougrain & Rimbert 2015, BMC Neurosci 16(S1):P207",
                                         "Adham et al. 2024, J NeuroEng Rehabil 21:114"],
         "chosen_on_training": chosen, "rule_tested": list(rule),
         "selection": f"lowest mean overrun with interruptions, moving_during_mi, false starts within {TOL} of original",
         "training": train.round(4).to_dict(orient="records"), "test": results,
         "rebound_detector_mean_probability": rebound_trace}, indent=2, default=float))
    plot(traces, se, out / f"{subject}E_rebound_stop.png", subject)
    print(table.round(3).to_string())
    print("Saved:", out.relative_to(ne.ROOT))
    return results


def plot(traces, se, path, subject):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7.4, 5.6), sharex=True, gridspec_kw=dict(height_ratios=[1.4, 1]))
    for name, tr in traces.items():
        t = np.asarray(tr[0]["t"])
        moving = np.mean([[s == bc.MOVING for s in x["state"]] for x in tr], axis=0)
        a1.plot(t, 100 * moving, lw=2, label=name)
    for a in (a1, a2):
        a.axvspan(0, MI_END, color="0.92", zorder=0)
        a.axvline(MI_END, color="0.4", lw=1, ls="--")
    a1.text(2.0, 103, "imagery", ha="center", fontsize=8, color="0.35")
    a1.text(5.0, 103, "user stopped", ha="center", fontsize=8, color="0.35")
    a1.set_ylabel("Trials moving (%)")
    a1.set_ylim(0, 110)
    a1.legend(fontsize=8, loc="upper left", frameon=False)
    a1.set_title(f"{subject}E: does the chair stop when imagery ends?", fontsize=10)
    t = se[0]["t"]
    pb = np.array([s["pb"] for s in se])
    a2.plot(t, pb.mean(axis=0), color="k", lw=1.8)
    a2.fill_between(t, np.percentile(pb, 25, axis=0), np.percentile(pb, 75, axis=0), color="0.6", alpha=0.35)
    a2.set_ylabel("Rebound detector p\n(mean, IQR)")
    a2.set_xlabel("Time from cue (s); decision = end of the 2 s window")
    a2.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subject", default="A01")
    ap.add_argument("--data-dir", type=Path, default=ne.ROOT)
    a = ap.parse_args()
    run(a.subject, a.data_dir)
