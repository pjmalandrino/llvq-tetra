#!/usr/bin/env python3
"""Frame strip of one PushT episode under four weight formats (illustration).

Reads the four planning videos of episode 327 recorded on 2026-12-16 under
~/lewm-work/video-promo/<arm>/env_0.mp4 (eval_local.py --only-episodes 327
--video ...). Those files are not in the repository, so the output PNG is
committed as an asset: preprint-lewm/assets/fig_frames.png.

The episode was picked because GPTQ 2-bit g192 fails it visibly while the other
three succeed. It was searched among 58 episodes where g192 fails; it says
nothing about rates, which are in fig_success.

The goal is drawn as an orange outline. It is the dataset state 25 steps ahead,
not the green T of the renderer's default goal pose, which we erase. The
renderer draws the goal image in the right half of each frame; we take the
outline from there.
"""

from pathlib import Path

import imageio.v3 as iio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage as ndi

V = Path.home() / "lewm-work" / "video-promo"
OUT = Path(__file__).resolve().parents[1] / "assets" / "fig_frames.png"
ARMS = [
    ("f32", "f32, 32 b/weight"),
    ("gptq3g64", "GPTQ 3-bit, 3.30"),
    ("tetra", "Tetra, 2.08"),
    ("gptq2g192", "GPTQ 2-bit, 2.10"),
]
C0, C1 = 46, 186  # crop on the action, in the 224 px render
ORANGE = np.array([230, 159, 0])
INK = "#1A1A1A"

plt.rcParams.update({"font.family": "serif", "font.size": 7.5})


def crop_left(f):
    return f[16 + C0:16 + C1, 16 + C0:16 + C1]


def goal_ring():
    g = iio.imread(V / "f32" / "env_0.mp4")[0][16 + C0:16 + C1, 491 + C0:491 + C1].astype(int)
    m = (g[..., 2] - g[..., 0] > 15) & (g[..., 2] - g[..., 0] < 80) & (g[..., 0] > 70) & (g[..., 0] < 180)
    m = ndi.binary_closing(m, iterations=2)
    lab, n = ndi.label(m)
    m = lab == (1 + np.argmax(ndi.sum(m, lab, range(1, n + 1))))
    m = ndi.binary_fill_holes(m)
    return m & ~ndi.binary_erosion(m, iterations=2)


def main():
    ring = goal_ring()
    vids = {a: iio.imread(V / a / "env_0.mp4") for a, _ in ARMS}
    cols = 5
    fig, axs = plt.subplots(len(ARMS), cols, figsize=(5.5, 4.6))
    for r, (a, lab) in enumerate(ARMS):
        v = vids[a]
        n = len(v)
        idx = np.linspace(0, n - 1, cols).round().astype(int)
        for c, k in enumerate(idx):
            img = crop_left(v[k]).copy()
            i = img.astype(int)
            green = (i[..., 1] - i[..., 0] > 10) & (i[..., 1] - i[..., 2] > 10)
            bluish = i[..., 2] - i[..., 0] > 15  # block and agent, never erased
            green = ndi.binary_dilation(green, iterations=1) & ~bluish
            img[green] = 255  # the renderer's decorative default goal, not the evaluated goal
            img[ring] = ORANGE
            ax = axs[r, c]
            ax.imshow(img, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color("#C8C8C8")
                sp.set_linewidth(0.5)
            ax.set_title(f"frame {k}" + (" (end)" if c == cols - 1 else ""), fontsize=6.5,
                             color="#7F7F7F", pad=2)
            if c == 0:
                ax.set_ylabel(lab, fontsize=7.5, color=INK)
        ok = n < len(vids["gptq2g192"]) or a != "gptq2g192"
        axs[r, -1].text(1.06, 0.5, "success" if ok else "fails", transform=axs[r, -1].transAxes,
                        rotation=90, va="center", fontsize=7.5,
                        color="#009E73" if ok else "#D55E00", fontweight="bold")
    fig.subplots_adjust(wspace=0.04, hspace=0.18, left=0.08, right=0.95, top=0.95, bottom=0.01)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=300)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
