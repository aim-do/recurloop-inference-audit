"""Draws the two figures of docs/recurloop.md from the stored result files.

usage: python3 figures/make_figures.py        (from the repository root; needs numpy and matplotlib)
writes figures/history.png and figures/request_time.png
"""
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import PathPatch, Patch  # noqa: E402
from matplotlib.path import Path as MPath  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
SURFACE, INK, INK2, GRID, AXIS = "#ffffff", "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE = "#257de0", "#f47230"                      # categorical slots 1 and 2
RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]      # one hue, light to dark
DPI = 200
plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "text.color": INK, "axes.edgecolor": AXIS, "axes.linewidth": 0.6,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.labelcolor": INK2, "savefig.facecolor": SURFACE, "figure.facecolor": SURFACE})


def contrast(rgb, ink):
    """WCAG contrast ratio between a fill and a text colour, both as (r, g, b) in 0..1."""
    def lum(c):
        c = [v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4 for v in c]
        return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
    hi, lo = sorted((lum(rgb), lum(ink)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


def clean(ax, grid=None):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)
    ax.set_axisbelow(True)
    if grid:
        ax.grid(axis=grid, color=GRID, linewidth=0.6)


# ---------------------------------------------------------------------------------------------- figure 1: who built the history
rows = []
for line in (RES / "cpu/long_generation/buildup.txt").read_text().split("far4:")[0].splitlines():
    m = re.match(r"\s+(\d+)\s+(\d+) / 1792\s+\d+%\s+[\d.]+\s+[\d.]+\s+([\d.]+) \[([\d.]+), ([\d.]+)\]", line)
    if m:
        rows.append(tuple(float(v) for v in m.groups()))          # built tokens, exact prefix, ratio, low, high
rows.sort()
assert [int(r[0]) for r in rows] == [256, 768, 1536], rows
x, ratio, lo, hi = (np.array([r[i] for r in rows]) for i in (0, 2, 3, 4))

names = ["exact", "last", "first_last"]
kl = np.array([[np.load(RES / f"cpu/reader_writer/{w}__{r}.npz")["kl"].astype(np.float64).mean() for r in names] for w in names])

fig, (a, b) = plt.subplots(1, 2, figsize=(9.6, 3.9), dpi=DPI, gridspec_kw={"width_ratios": [1.25, 1], "wspace": 0.5, "top": 0.74})
clean(a, "y")
a.axhline(1.0, color=INK2, linewidth=1.1, dashes=(4, 3))
a.text(1660, 1.012, "history written by the full model = 1", color=INK2, ha="right", va="bottom", fontsize=8)
a.vlines(x, lo, hi, color=BLUE, linewidth=1.0)
a.plot(x, ratio, color=BLUE, linewidth=1.6, solid_capstyle="round", marker="o", markersize=6.5, markeredgecolor=SURFACE, markeredgewidth=1.4)
a.annotate(f"{ratio[-1]:.2f}×", (x[-1], ratio[-1]), xytext=(-9, 3), textcoords="offset points", ha="right", va="bottom", fontsize=9.5, color=INK)
a.set_xlim(0, 1700)
a.set_ylim(0.95, 1.85)
a.set_xticks([0, 256, 768, 1536])
a.set_yticks([1.0, 1.2, 1.4, 1.6, 1.8])
a.set_xlabel("tokens of history built by the last-loop decoder")
a.set_ylabel("median KL on the same 255 predictions,\nrelative to a full-model history")
fig.text(0.035, 0.95, "The median error grows with the self-built history", fontsize=10.5, color=INK, ha="left", va="center")
fig.text(0.035, 0.885, "Recurloop-113M · C4 · 16 documents · ratio of medians", fontsize=8.5, color=INK2, ha="left", va="center")

cmap = LinearSegmentedColormap.from_list("blue", RAMP)
vmax = kl.max()
b.imshow(kl, cmap=cmap, vmin=0, vmax=vmax, aspect="auto")
for i in range(3):
    for j in range(3):
        v = kl[i, j]
        r, g, bl = cmap(v / vmax)[:3]
        white, black = (1.0, 1.0, 1.0), (11 / 255, 11 / 255, 11 / 255)      # the ink with the higher contrast on this cell
        ink = "#ffffff" if contrast((r, g, bl), white) > contrast((r, g, bl), black) else "#0b0b0b"
        b.text(j, i, "0" if v < 5e-5 else f"{v:.4f}", ha="center", va="center", fontsize=10, color=ink)
b.set_xticks(np.arange(3) - 0.5, minor=True)
b.set_yticks(np.arange(3) - 0.5, minor=True)
b.grid(which="minor", color=SURFACE, linewidth=2.5)
b.tick_params(which="both", length=0)
for side in b.spines.values():
    side.set_visible(False)
labels = ["full model", "last loop", "first + last"]
b.set_xticks(range(3), labels)
b.set_yticks(range(3), ["full model", "last-loop cache", "first + last cache"])
b.xaxis.tick_top()
b.xaxis.set_label_position("top")
b.set_xlabel("scored tokens continued by", labelpad=6)
b.text(-0.58, -0.72, "history written by", ha="right", va="center", fontsize=9, color=INK2)
fig.text(0.56, 0.95, "Who wrote the history × who continued it", fontsize=10.5, color=INK, ha="left", va="center")
fig.text(0.56, 0.885, "Recurloop-113M · C4 · mean KL in nats on the same 255 predictions", fontsize=8.5, color=INK2, ha="left", va="center")
fig.savefig(ROOT / "figures/history.png", bbox_inches="tight", pad_inches=0.15)
plt.close(fig)

# ---------------------------------------------------------------------------------------------- figure 2: where the request time goes
runs = []
for gpu, f in (("L4", "t2a_growing_fixed_l4_v2.json"), ("A100", "t2a_growing_fixed_a100_v2.json")):
    for cfg, arms in json.load(open(RES / "gpu/fast_infer" / f))["results"].items():
        batch = int(cfg.split("_")[0][1:])
        for key, name in (("eager_hoisted_last", "PyTorch decoder"), ("cudagraph_growing_last", "graph decoder"), ("cudagraph_growing_3anc", "graph decoder, middle read on loops 1, 3, 5")):
            runs.append((f"{gpu}, batch {batch}", name, arms[key]["ttft_ms"] / 1000, arms[key]["decode_127steps_ms"] / 1000))
groups = list(dict.fromkeys(r[0] for r in runs))
fig, ax = plt.subplots(figsize=(9.6, 4.4), dpi=DPI, gridspec_kw={"top": 0.8, "left": 0.3, "right": 0.97})
clean(ax, "x")
ax.spines["left"].set_visible(False)
ypos, y = {}, 0.0
ticks, ticklabels = [], []
for g in groups:
    ax.text(0, y - 0.66, g, ha="left", va="center", fontsize=9.5, color=INK, fontweight="bold")
    for r in [r for r in runs if r[0] == g]:
        ypos[r[:2]] = y
        ticks.append(y)
        ticklabels.append(r[1])
        y += 1.0
    y += 1.15
xmax = max(r[2] + r[3] for r in runs)
ax.set_xlim(0, xmax * 1.12)
ax.set_ylim(y - 1.6, -1.25)
fig.canvas.draw()
p0, p1 = ax.transData.transform((0, 0)), ax.transData.transform((1, 1))
px_x, px_y = abs(p1[0] - p0[0]), abs(p1[1] - p0[1])           # pixels per second and per row
H = 0.56                                                       # bar thickness in rows
gap = 2.0 * DPI / 100 / px_x                                   # a 2 px gap in the surface colour between the two segments
rx, ry = 4.0 * DPI / 100 / px_x, 4.0 * DPI / 100 / px_y        # 4 px rounding of the data end


def rounded_end(x0, x1, yc):
    t, bt = yc - H / 2, yc + H / 2
    k = 0.5523
    verts = [(x0, t), (x1 - rx, t), (x1 - rx + k * rx, t), (x1, t + ry - k * ry), (x1, t + ry), (x1, bt - ry),
             (x1, bt - ry + k * ry), (x1 - rx + k * rx, bt), (x1 - rx, bt), (x0, bt), (x0, t)]
    codes = [MPath.MOVETO, MPath.LINETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4, MPath.LINETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4, MPath.LINETO, MPath.CLOSEPOLY]
    return PathPatch(MPath(verts, codes), facecolor=ORANGE, edgecolor="none")


for g, name, prompt, decode in runs:
    yc = ypos[(g, name)]
    ax.barh(yc, prompt - gap / 2, height=H, color=BLUE, edgecolor="none")
    ax.add_patch(rounded_end(prompt + gap / 2, prompt + decode, yc))
    label = f"{prompt + decode:.1f} s"
    if name.endswith("1, 3, 5"):                           # the change from reading less, inside the same graph decoder
        base = next(r[2] + r[3] for r in runs if r[0] == g and r[1] == "graph decoder")
        label += f"   {((prompt + decode) / base - 1) * 100:+.1f}% against the row above".replace("-", "−")
    ax.text(prompt + decode + xmax * 0.012, yc, label, ha="left", va="center", fontsize=9, color=INK)
ax.set_yticks(ticks, ticklabels)
ax.tick_params(axis="y", pad=4)
ax.set_xlabel("seconds for a request of 8,064 prompt tokens and 128 generated, Recurloop-1.3B, last-loop cache")
fig.legend(handles=[Patch(facecolor=BLUE, label="prompt pass, to the first token"), Patch(facecolor=ORANGE, label="127 decoding steps")], loc="upper left",
           bbox_to_anchor=(0.02, 0.905), ncol=2, frameon=False, fontsize=9, labelcolor=INK2, handlelength=1.1, handleheight=0.9, columnspacing=1.6, borderaxespad=0)
fig.text(0.025, 0.95, "Where time went on an 8K request", fontsize=10.5, color=INK, ha="left", va="center")
fig.savefig(ROOT / "figures/request_time.png", bbox_inches="tight", pad_inches=0.15)
plt.close(fig)
print("written: figures/history.png, figures/request_time.png")
