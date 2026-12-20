"""25 - neurodrive simulator: recorded eeg in, model predictions out, a."""
import argparse
from importlib import import_module
from pathlib import Path

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter, PillowWriter
from matplotlib.patches import Polygon, Rectangle

import nd_eval as ne
from neurodrive_core import ROOT, load_replay, replay_trial

sim21 = import_module("21_simulation")
DT, SPEED, TURN, MAX_ACC = sim21.DT, sim21.SPEED, sim21.TURN_DEG_S, sim21.MAX_ACC
CHANNELS = {"C3": 7, "Cz": 9, "C4": 11}          # bci iv 2a channel order
REST_S = 3.0                                    # replay = 3 s rest, then the cue, then 4 s imagery
SUB = 5                                         # animation frames per 0.25 s decision (20 fps, real time)
RED, DARK, GRAY, LINE, BLUE, LIGHT = "#8B1838", "#222B33", "#53606A", "#D8DDE0", "#2F6F8F", "#C9CED2"
CMD_COL = {"X": GRAY, "W": DARK, "A": RED, "D": BLUE}
CMD_TXT = {"X": "X  stop", "W": "W  forward", "A": "A  left", "D": "D  right"}


def find_data_dir(data_dir):
    """neurodrive_core expects a01e.gdf/.mat in one folder; use nd_eval's."""
    gdf, mat = ne.data_file("A01", "E", "gdf", data_dir), ne.data_file("A01", "E", "mat", data_dir)
    if not (gdf.is_file() and mat.is_file()):
        raise SystemExit(f"A01E files not found (looked for {gdf} and {mat})")
    if gdf.parent != mat.parent:                # different folders: point neurodrive_core at both
        import nb05_bci_utils as bu
        original = bu.load_eval_with_rest
        bu.load_eval_with_rest = lambda g, m, *a, **k: original(str(gdf), str(mat), *a, **k)
    return gdf.parent


def run_trials(loaded, trials):
    """replay trials 0..max(trials) in order (the bias tracker keeps."""
    cfg, model, det, sf, X, y, r, *_ = loaded
    out = {}
    for t in range(max(trials) + 1):
        rows = list(replay_trial(loaded, t))
        if t in trials:
            out[t] = dict(rows=rows, eeg=np.concatenate([r[t], X[t]], axis=1), label="right" if y[t] == 1 else "left", sf=sf,
                          win=cfg["window_length_s"])
        elif t % 10 == 0:
            print(f"   ... replaying trial {t} (bias tracker learning)", flush=True)
    return out


def drive(cmds):
    """wheelchair model of script 21, one step per 0.25 s decision."""
    x = y = v = 0.0; th = 90.0; path = [(0.0, 0.0, th)]
    for c in cmds:
        target = SPEED if c != "X" else 0.0
        v += float(np.clip(target - v, -MAX_ACC * DT, MAX_ACC * DT))
        th += TURN * DT if c == "A" else -TURN * DT if c == "D" else 0.0
        x += v * DT * np.cos(np.radians(th)); y += v * DT * np.sin(np.radians(th))
        path.append((x, y, th))
    return np.array(path)


def car_polygons(x, y, heading_deg, scale=0.35):
    """a small car: body and four wheels, rotated to the heading."""
    th = np.radians(heading_deg)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    body = np.array([[1.0, 0.45], [-1.0, 0.45], [-1.0, -0.45], [1.0, -0.45]]) * scale
    nose = np.array([[1.0, 0.45], [1.35, 0.0], [1.0, -0.45]]) * scale
    wheels = [np.array([[cx + 0.25, cy + 0.12], [cx - 0.25, cy + 0.12], [cx - 0.25, cy - 0.12], [cx + 0.25, cy - 0.12]]) * scale
              for cx in (0.6, -0.6) for cy in (0.55, -0.55)]
    move = lambda pts: pts @ R.T + [x, y]
    return move(body), move(nose), [move(w) for w in wheels]


def animate(trials_data, title, save=None):
    seq = []
    for t, d in trials_data.items():
        cmds = [row["command"] for row in d["rows"]]
        d["path"] = drive(cmds)
        for i in range(len(cmds)):
            for s in range(SUB): seq.append((t, i, s / SUB))
        for _ in range(2 * SUB): seq.append((t, len(cmds) - 1, 1.0))
    fig = plt.figure(figsize=(14, 7.2), facecolor="white")
    axE = fig.add_axes([0.05, 0.61, 0.53, 0.33]); axP = fig.add_axes([0.05, 0.10, 0.53, 0.36]); axC = fig.add_axes([0.63, 0.08, 0.35, 0.85])

    def draw(k):
        t, i, frac = seq[k]; d = trials_data[t]; rows = d["rows"]; sf = d["sf"]
        now = rows[i]["time"] + (frac * DT if i + 1 < len(rows) else 0.0)
        for ax in (axE, axP, axC): ax.clear()
        # 1) eeg stream: last 4 s, current 2 s window shaded
        eeg = d["eeg"]; n_now = int(min(now, eeg.shape[1] / sf) * sf); n0 = max(0, n_now - int(4 * sf))
        tt = np.arange(n0, n_now) / sf - REST_S
        scale = np.percentile(np.abs(eeg[list(CHANNELS.values())]), 99) or 1.0
        for j, (name, ch) in enumerate(CHANNELS.items()):
            axE.plot(tt, eeg[ch, n0:n_now] / scale * 0.4 + (2 - j), lw=0.8, color=DARK)
            axE.text(now - REST_S - 4.0, 2 - j + 0.18, name, fontsize=9, color=GRAY)
        axE.axvspan(now - REST_S - d["win"], now - REST_S, color=RED, alpha=0.08, lw=0)
        axE.axvline(0, color=GRAY, ls="--", lw=1)
        axE.set_xlim(now - REST_S - 4.0, now - REST_S); axE.set_ylim(-0.8, 2.8); axE.set_yticks([])
        axE.set_title("EEG stream (shaded = the 2 s window the models see)", loc="left", fontsize=11, color=DARK)
        axE.tick_params(labelsize=9, colors=GRAY)
        # 2) model outputs
        T = np.array([r_["time"] for r_ in rows[:i + 1]]) - REST_S
        PA = [r_["active_probability"] for r_ in rows[:i + 1]]; PR = [r_["right_probability"] for r_ in rows[:i + 1]]
        for j_, r_ in enumerate(rows[:i + 1]):
            if r_["command"] != "X": axP.axvspan(T[j_] - DT, T[j_], color=CMD_COL[r_["command"]], alpha=0.12, lw=0)
        axP.plot(T, PA, color=RED, lw=2.2, marker="o", ms=3, label="p(active): start at 0.8")
        axP.plot(T, PR, color=DARK, lw=2.2, marker="o", ms=3, label="p(right): steer above 0.7, below 0.3")
        axP.axhline(0.8, color=RED, ls=":", lw=1); axP.axhline(0.7, color=BLUE, ls=":", lw=1); axP.axhline(0.3, color=RED, ls=":", lw=1)
        axP.axvline(0, color=GRAY, ls="--", lw=1); axP.text(0.03, -0.12, "cue", fontsize=9, color=GRAY)
        t_end = rows[-1]["time"] - REST_S
        axP.set_xlim(-REST_S + d["win"] - DT, t_end + 0.05); axP.set_ylim(-0.15, 1.05)
        axP.set_xlabel("time from cue (s)", fontsize=10, color=GRAY); axP.tick_params(labelsize=9, colors=GRAY)
        axP.set_title("Model outputs every 0.25 s (shading = command sent)", loc="left", fontsize=11, color=DARK, pad=28)
        axP.legend(loc="lower left", bbox_to_anchor=(0, 1.01), ncol=2, fontsize=9, frameon=False)
        # 3) car
        P = d["path"]; a, b = P[i], P[min(i + 1, len(P) - 1)]
        x, y_, h = a + frac * (b - a)
        axC.set_xlim(-3, 3); axC.set_ylim(-1, 5); axC.set_aspect("equal"); axC.set_xticks([]); axC.set_yticks([])
        side = -1 if d["label"] == "left" else 1
        axC.axvspan(1.0 if side > 0 else -3, 3 if side > 0 else -1.0, color=RED if side < 0 else BLUE, alpha=0.07, lw=0)
        axC.text(side * 2.0, 4.6, "target side", ha="center", fontsize=10, color=RED if side < 0 else BLUE)
        axC.plot(P[:i + 1, 0], P[:i + 1, 1], color=LIGHT, lw=2)
        cmd = rows[i]["command"]; body, nose, wheels = car_polygons(x, y_, h)
        for w in wheels: axC.add_patch(Polygon(w, closed=True, color=DARK))
        axC.add_patch(Polygon(body, closed=True, color=CMD_COL[cmd])); axC.add_patch(Polygon(nose, closed=True, color=CMD_COL[cmd]))
        axC.set_title(f"Trial {t}  ·  cue: {d['label'].upper()}", fontsize=13, fontweight="bold", color=DARK)
        axC.text(0.5, -0.05, f"t = {now - REST_S:+.2f} s    command: {CMD_TXT[cmd]}", transform=axC.transAxes, ha="center",
                 fontsize=12, fontweight="bold", color=CMD_COL[cmd])
        return []

    anim = FuncAnimation(fig, draw, frames=len(seq), interval=1000 * DT / SUB, blit=False, repeat=False)
    if save:
        save = Path(save)
        if save.suffix == ".mp4" and FFMpegWriter.isAvailable():
            anim.save(save, writer=FFMpegWriter(fps=SUB / DT, extra_args=["-pix_fmt", "yuv420p"]))
        else:
            if save.suffix == ".mp4": print("ffmpeg not found: saving a GIF instead"); save = save.with_suffix(".gif")
            anim.save(save, writer=PillowWriter(fps=SUB / DT))
        print("Saved:", save)
    else:
        plt.show()
    return anim


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trials", type=int, nargs="+", default=[20, 21, 23, 24])
    ap.add_argument("--original", action="store_true", help="original controller instead of the final one")
    ap.add_argument("--consensus-start", action="store_true", help="hybrid start (script 22)")
    ap.add_argument("--save", default="neurodrive_simulation.mp4", help="video file to write (.mp4, or .gif; default neurodrive_simulation.mp4)")
    ap.add_argument("--show", action="store_true", help="open a live window instead of saving a video")
    ap.add_argument("--data-dir", type=Path, default=ROOT)
    a = ap.parse_args()
    if a.show: a.save = None
    else: matplotlib.use("Agg")
    data_dir = find_data_dir(a.data_dir)
    print("Loading A01E and models ...", flush=True)
    loaded = load_replay(data_dir, final=not a.original, consensus_start=a.consensus_start)
    trials = sorted(set(a.trials)); n = len(loaded[4])
    if max(trials) >= n: raise SystemExit(f"Trials must be below {n}")
    print(f"Replaying trials 0-{max(trials)} ...", flush=True)
    data = run_trials(loaded, trials)
    name = "original controller" if a.original else "final controller (filter-bank CSP + bias correction)"
    if a.consensus_start: name += " + hybrid start"
    print(f"Controller: {name}. Rendering" + (f" {a.save} (takes about a minute) ..." if a.save else " ..."), flush=True)
    animate(data, name, a.save)


if __name__ == "__main__":
    main()
