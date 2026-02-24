import numpy as np
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

def plot_final_formation(targets, final_positions, bg_img, W, H, save_path):
    fig, ax = plt.subplots(figsize=(16, 6), facecolor="white")
    ax.imshow(bg_img, cmap="gray", alpha=0.18, origin="lower", extent=[0, W, 0, H])
    ax.scatter(targets[:, 0], targets[:, 1], s=60, alpha=0.22, label="Targets")
    ax.scatter(final_positions[:, 0], final_positions[:, 1], s=24, edgecolors="navy", linewidths=0.6, alpha=0.95, label="Drones")
    ax.set_aspect("equal")
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    ax.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(save_path, dpi=160, facecolor="white")
    plt.close()

def plot_paths(trajectories, bg_img, W, H, save_path):
    fig, ax = plt.subplots(figsize=(16, 6), facecolor="white")
    ax.imshow(bg_img, cmap="gray", alpha=0.18, origin="lower", extent=[0, W, 0, H])
    for i in range(trajectories.shape[1]):
        p = trajectories[:, i, :]
        ax.plot(p[:, 0], p[:, 1], alpha=0.07, linewidth=0.6)
    ax.set_aspect("equal")
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(save_path, dpi=160, facecolor="white")
    plt.close()

def create_animation(trajectories, bg_img, W, H, save_path, title_prefix=""):
    fig, ax = plt.subplots(figsize=(16, 6), facecolor="white")
    ax.imshow(bg_img, cmap="gray", alpha=0.18, origin="lower", extent=[0, W, 0, H])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.set_aspect("equal")
    ax.axis("off")

    drones = ax.scatter([], [], s=24, edgecolors="navy", linewidths=0.6, alpha=0.95)
    title = ax.text(0.5, 0.98, "", transform=ax.transAxes, ha="center", va="top", fontsize=13)

    def init():
        drones.set_offsets(np.empty((0, 2)))
        title.set_text("")
        return drones, title

    def update(k):
        drones.set_offsets(trajectories[k])
        title.set_text(f"{title_prefix}  Frame {k}")
        return drones, title

    anim = FuncAnimation(fig, update, init_func=init, frames=trajectories.shape[0], interval=50, blit=False, repeat=True)
    anim.save(save_path, writer=PillowWriter(fps=20), dpi=160)
    plt.close()
