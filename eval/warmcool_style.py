from __future__ import annotations

import matplotlib as mpl


def apply_warmcool_style() -> None:
    """Apply a consistent warm-cool plotting style across scripts."""

    mpl.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "figure.figsize": (8.0, 4.5),
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "axes.titlesize": 12,
            "legend.frameon": False,
            "font.size": 11,
            "font.sans-serif": [
                "Microsoft YaHei",
                "SimHei",
                "Arial Unicode MS",
                "DejaVu Sans",
            ],
            "axes.unicode_minus": False,
        }
    )


def get_warmcool_colors(n: int):
    """Return N distinct colors sampled from coolwarm colormap."""
    if n <= 1:
        return [mpl.colormaps["coolwarm"](0.5)]
    cmap = mpl.colormaps["coolwarm"]
    return [cmap(x) for x in [0.12 + i * (0.76 / (n - 1)) for i in range(n)]]
