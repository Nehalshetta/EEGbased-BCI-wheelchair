"""21 - on-screen wheelchair simulation (the proposal's fallback demo)."""
import argparse
import json
from pathlib import Path

import numpy as np

import nb05_bci_utils as bu
import nb07_bci_control as bc
import nd_eval as ne

DT, SPEED, TURN_DEG_S, MAX_ACC = 0.25, 1.0, 45.0, 2.0
NAMES = {"original": "Original (CSP-LDA)", "final": "Final (FBCSP + robust bias)"}


def drive(states, steers):
    """integrate the simple wheelchair model; returns x, y, heading (deg),."""
    x = y = v = 0.0
    th = 90.0
    out = []
    for st, sv in zip(states, steers):
        target = SPEED if st == bc.MOVING else 0.0
        v += float(np.clip(target - v, -MAX_ACC * DT, MAX_ACC * DT))
        if st == bc.MOVING and sv == "left":
            th += TURN_DEG_S * DT
        elif st == bc.MOVING and sv == "right":
            th -= TURN_DEG_S * DT
        x += v * DT * np.cos(np.radians(th))
        y += v * DT * np.sin(np.radians(th))
        out.append((x, y, th, v))
    return np.array(out)


def run_controller(streams, y, settings, adaptive):
    tracker = ne.BiasTracker(**ne.ADAPTIVE_ROBUST) if adaptive else None
    trials = []
    for i, s in enumerate(streams):
        ctrl = bc.Controller(**settings)
        states, steers, cmds = [], [], []
        for t, p, a in zip(s["t"], s["pr"], s["pa"]):
            q = float(ne.shift(p, tracker.offset())) if tracker else float(p)
            st, sv = ctrl.update(q, a)
            if tracker:
                tracker.update(p, a >= settings["thr_active"])
            states.append(st)
            steers.append(sv)
            cmds.append("X" if st == bc.STOPPED else {"left": "A", "right": "D", None: "W"}[sv])
        path = drive(states, steers)
        trials.append(dict(trial=i, label="right" if y[i] == 1 else "left", t=s["t"].round(3).tolist(),
                           p_right=np.round(s["pr"], 3).tolist(), p_active=np.round(s["pa"], 3).tolist(),
                           command=cmds, x=path[:, 0].round(3).tolist(), y=path[:, 1].round(3).tolist(),
                           heading=path[:, 2].round(1).tolist()))
    return trials


def summarize(trials):
    rows = []
    for tr in trials:
        t, x, y = np.array(tr["t"]), np.array(tr["x"]), np.array(tr["y"])
        rest_move = float(np.hypot(x[t <= 0], y[t <= 0]).max()) if (t <= 0).any() else 0.0
        moved = abs(x[-1]) + abs(y[-1]) > 0.05
        side = "left" if x[-1] < -0.05 else "right" if x[-1] > 0.05 else "straight"
        rows.append(dict(label=tr["label"], moved=moved, side=side, rest_move=rest_move))
    n = len(rows)
    return dict(
        trials=n,
        ended_on_cued_side=sum(r["side"] == r["label"] for r in rows) / n,
        ended_on_wrong_side=sum(r["side"] not in (r["label"], "straight") for r in rows) / n,
        no_turn_or_no_movement=sum(r["side"] == "straight" for r in rows) / n,
        moved_during_rest=sum(r["rest_move"] > 0.05 for r in rows) / n,
        left_trials_ended_left=sum(r["side"] == "left" for r in rows if r["label"] == "left")
        / max(1, sum(r["label"] == "left" for r in rows)),
        right_trials_ended_right=sum(r["side"] == "right" for r in rows if r["label"] == "right")
        / max(1, sum(r["label"] == "right" for r in rows)))


def plot_end_positions(results, path, subject):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharex=True, sharey=True)
    for ax, (name, trials) in zip(axes, results.items()):
        for tr in trials:
            c = "#2b8cbe" if tr["label"] == "left" else "#e34a33"
            ax.plot(tr["x"], tr["y"], color=c, alpha=0.18, lw=0.8)
            ax.scatter(tr["x"][-1], tr["y"][-1], color=c, s=10)
        s = ne_summary[name]
        ax.set_title(f"{NAMES[name]}\nended on cued side: {100 * s['ended_on_cued_side']:.1f}%  "
                     f"(L {100 * s['left_trials_ended_left']:.0f}% / R {100 * s['right_trials_ended_right']:.0f}%)",
                     fontsize=9)
        ax.axvline(0, color="gray", lw=0.8, ls="--")
        ax.scatter([0], [0], marker="^", color="black", s=40)
        ax.set_aspect("equal")
        ax.grid(alpha=0.3)
        ax.set_xlabel("x (units; negative = left)")
    axes[0].set_ylabel("y (units forward)")
    axes[0].plot([], [], color="#2b8cbe", label="left-hand trials")
    axes[0].plot([], [], color="#e34a33", label="right-hand trials")
    axes[0].legend(fontsize=8, loc="lower left")
    fig.suptitle(f"{subject}E: simulated paths of all trials (start = black triangle)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)


def make_gif(results, picks, path, subject):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    frames = [(k, w) for k in picks for w in range(len(results["original"][k]["t"]))]
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.6))
    artists = []
    for ax, name in zip(axes, results):
        ax.set_xlim(-4.2, 4.2)
        ax.set_ylim(-1.2, 4.8)
        ax.set_aspect("equal")
        ax.grid(alpha=0.25)
        ax.set_title(NAMES[name], fontsize=10)
        ax.axvline(0, color="gray", lw=0.6, ls="--")
        trail, = ax.plot([], [], lw=2)
        chair, = ax.plot([], [], marker=(3, 0, 0), ms=16, color="black")
        txt = ax.text(-4.0, 4.6, "", va="top", fontsize=8, family="monospace")
        artists.append((name, trail, chair, txt))
    banner = fig.text(0.5, 0.04, "", ha="center", fontsize=11, weight="bold")

    def update(f):
        k, w = frames[f]
        for name, trail, chair, txt in artists:
            tr = results[name][k]
            color = "#2b8cbe" if tr["label"] == "left" else "#e34a33"
            trail.set_data(tr["x"][:w + 1], tr["y"][:w + 1])
            trail.set_color(color)
            chair.set_data([tr["x"][w]], [tr["y"][w]])
            chair.set_marker((3, 0, tr["heading"][w] - 90))
            txt.set_text(f"t = {tr['t'][w]:+.2f} s\ncommand {tr['command'][w]}\n"
                         f"p_active {tr['p_active'][w]:.2f}\np_right  {tr['p_right'][w]:.2f}")
        tr = results["original"][k]
        phase = "REST - should stay still" if tr["t"][w] <= 0 else f"CUE: imagine {tr['label'].upper()} hand"
        banner.set_text(f"Trial {k}   {phase}")
        return []

    anim = FuncAnimation(fig, update, frames=len(frames), interval=125, blit=False)
    anim.save(path, writer=PillowWriter(fps=8))
    plt.close(fig)


ne_summary = {}


def run(subject="A01", data_dir=ne.ROOT, gif=True):
    cfg = ne.load_config()
    sf = cfg["sfreq"]
    settings = ne.controller_settings(cfg)
    ne.available_subjects([subject], data_dir)
    out = ne.new_run_folder("21_simulation_results")
    Xt, yt, rt = ne.load_session(subject, "T", data_dir)
    Xe, ye, re_ = ne.load_session(subject, "E", data_dir)
    det = bc.train_detector(Xt, rt, sf)
    results = {}
    for name, model_name, adaptive in (("original", "CSP-LDA", False), ("final", "FBCSP-LDA", True)):
        model = ne.build_model(model_name, sf).fit(bu.crop(Xt, sf, (0.5, 2.5)), yt)
        results[name] = run_controller(ne.stream_probabilities(model, det, Xe, re_, sf, cfg), ye, settings, adaptive)
        ne_summary[name] = summarize(results[name])
        s = ne_summary[name]
        print(f"{NAMES[name]:30s} ended on cued side {s['ended_on_cued_side']:.3f} "
              f"(L {s['left_trials_ended_left']:.3f} / R {s['right_trials_ended_right']:.3f})  "
              f"moved during rest {s['moved_during_rest']:.3f}", flush=True)
    (out / "traces.json").write_text(json.dumps(results))
    (out / "summary.json").write_text(json.dumps(
        {"subject": subject, "model": dict(dt=DT, speed=SPEED, turn_deg_s=TURN_DEG_S, max_acc=MAX_ACC),
         "summary": ne_summary}, indent=2))
    plot_end_positions(results, out / "end_positions.png", subject)
    labels = [tr["label"] for tr in results["original"]]
    picks = ([i for i in range(20, len(labels)) if labels[i] == "left"][:4]
             + [i for i in range(20, len(labels)) if labels[i] == "right"][:4])
    picks.sort()
    if gif:
        print("Rendering simulation.gif (about a minute) ...", flush=True)
        make_gif(results, picks, out / "simulation.gif", subject)
    print("Animated trials:", picks)
    print("Saved:", out.relative_to(ne.ROOT))
    return ne_summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subject", default="A01")
    ap.add_argument("--data-dir", type=Path, default=ne.ROOT)
    ap.add_argument("--no-gif", action="store_true")
    a = ap.parse_args()
    run(a.subject, a.data_dir, not a.no_gif)
