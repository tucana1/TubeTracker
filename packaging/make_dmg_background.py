"""Draws what the Mac's disk image window shows (packaging/dmg_background.png, @2x: twice the size)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
W, H = 640, 330
for scale, name in ((1, "dmg_background.png"), (2, "dmg_background@2x.png")):
    fig = plt.figure(figsize=(W / 72, H / 72), dpi=72 * scale, facecolor="#f5f6f8")
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set(xlim=(0, W), ylim=(H, 0))
    ax.axis("off")
    dark, grey = "#111827", "#4b5563"
    ax.text(W / 2, 40, "Drag TubeTracker onto Applications", ha="center", va="center", fontsize=20, weight="bold",
            color=dark, family="Helvetica")
    ax.annotate("", xy=(392, 160), xytext=(248, 160), arrowprops=dict(arrowstyle="-|>,head_width=.5,head_length=.8",
                                                                      lw=5, color="#db2777"))
    ax.text(W / 2, 290, "If your Mac blocks it: System Settings > Privacy & Security > Open Anyway", ha="center",
            va="center", fontsize=12, color=grey, family="Helvetica")
    fig.savefig(HERE / name, dpi=72 * scale, facecolor=fig.get_facecolor())
    plt.close(fig)
