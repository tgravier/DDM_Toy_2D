from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns


COLORS = {
    "mse": "#d62728",
    "ddm": "#2ca02c",
}


def setup_figure():

    sns.set_theme(
        style="whitegrid",
        context="talk",
    )

    plt.rcParams["figure.dpi"] = 150

    plt.rcParams["savefig.dpi"] = 300

    plt.rcParams["font.size"] = 12

    plt.rcParams["axes.spines.top"] = False

    plt.rcParams["axes.spines.right"] = False

    plt.rcParams["axes.linewidth"] = 1.2

    plt.rcParams["grid.alpha"] = 0.3


def save_figure(
    cfg,
    name,
):

    figure_dir = (
        Path(cfg.output_dir)
        / "figures"
    )

    figure_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    path = (
        figure_dir
        / f"{name}.png"
    )

    plt.savefig(
        path,
        bbox_inches="tight",
    )

    print(f"Saved figure to: {path}")

def setup_heatmap():

    sns.set_theme(
        style="white",
        context="talk",
    )