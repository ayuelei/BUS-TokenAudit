from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Rectangle


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "paper" / "figures"
TABLE_OUTPUT = ROOT / "paper" / "tables"

COLORS = {
    "dino": "#0072B2",
    "qwen": "#D55E00",
    "lesion": "#CC3311",
    "near": "#EE7733",
    "far": "#009988",
    "random": "#888888",
    "control": "#4477AA",
    "donor": "#228833",
    "negative": "#AA3377",
    "ink": "#202124",
    "muted": "#5F6368",
    "grid": "#DADCE0",
    "panel": "#F6F8FA",
}

COMBINATION_LABELS = {
    "dino_breast": "DINOv2 / BrEaST",
    "qwen_breast": "Qwen2.5-VL / BrEaST",
    "dino_bus_uclm": "DINOv2 / BUS-UCLM",
    "qwen_bus_uclm": "Qwen2.5-VL / BUS-UCLM",
}
COMBINATION_ORDER = [
    "dino_breast",
    "qwen_breast",
    "dino_bus_uclm",
    "qwen_bus_uclm",
]


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 11,
            "axes.labelsize": 9,
            "axes.linewidth": 0.8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "figure.dpi": 150,
            "savefig.dpi": 600,
            "savefig.bbox": "tight",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def save_figure(fig: Figure, output_dir: Path, stem: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf", "svg"):
        path = output_dir / f"{stem}.{suffix}"
        fig.savefig(path, dpi=600, facecolor="white")
        if suffix == "svg":
            normalize_svg_whitespace(path)
    plt.close(fig)


def normalize_svg_whitespace(path: Path) -> None:
    """Keep generated SVG exports free of trailing whitespace."""
    content = path.read_text(encoding="utf-8")
    path.write_text("\n".join(line.rstrip() for line in content.splitlines()) + "\n", encoding="utf-8")


def save_axis_panel(fig: Figure, ax: Axes, output_dir: Path, stem: str) -> None:
    """Export one panel from a composed figure without raster cropping."""
    output_dir.mkdir(parents=True, exist_ok=True)
    other_axes = [other for other in fig.axes if other is not ax]
    figure_texts = list(fig.texts)
    for other in other_axes:
        other.set_visible(False)
    for artist in figure_texts:
        artist.set_visible(False)
    try:
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        extent = ax.get_tightbbox(renderer).transformed(fig.dpi_scale_trans.inverted())
        extent = extent.padded(0.10)
        for suffix in ("png", "pdf", "svg"):
            path = output_dir / f"{stem}.{suffix}"
            fig.savefig(
                path,
                dpi=600,
                facecolor="white",
                bbox_inches=extent,
                pad_inches=0,
            )
            if suffix == "svg":
                normalize_svg_whitespace(path)
    finally:
        for other in other_axes:
            other.set_visible(True)
        for artist in figure_texts:
            artist.set_visible(True)


def clean_axis(ax: Axes, *, xgrid: bool = True) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    if xgrid:
        ax.grid(axis="x", color=COLORS["grid"], linewidth=0.7, zorder=0)
    ax.set_axisbelow(True)


def panel_label(
    ax: Axes,
    label: str,
    *,
    x: float = -0.08,
    y: float = 1.04,
) -> None:
    ax.text(
        x,
        y,
        label,
        transform=ax.transAxes,
        fontsize=12,
        fontweight="bold",
        va="top",
    )


def box(
    ax: Axes,
    xy: tuple[float, float],
    width: float,
    height: float,
    text: str,
    *,
    facecolor: str = "white",
    edgecolor: str = COLORS["grid"],
    textcolor: str = COLORS["ink"],
    fontsize: float = 9,
    linewidth: float = 1.2,
) -> FancyBboxPatch:
    patch = FancyBboxPatch(
        xy,
        width,
        height,
        boxstyle="round,pad=0.018,rounding_size=0.025",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=linewidth,
    )
    ax.add_patch(patch)
    ax.text(
        xy[0] + width / 2,
        xy[1] + height / 2,
        text,
        ha="center",
        va="center",
        color=textcolor,
        fontsize=fontsize,
        linespacing=1.25,
    )
    return patch


def arrow(ax: Axes, start: tuple[float, float], end: tuple[float, float], *, color: str = "#6B7280") -> None:
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=12,
            color=color,
            linewidth=1.3,
            shrinkA=2,
            shrinkB=2,
        )
    )


def section_kicker(ax: Axes, x: float, y: float, number: str, label: str, color: str) -> None:
    ax.add_patch(Circle((x, y), 0.014, facecolor=color, edgecolor="none", zorder=5))
    ax.text(x, y, number, ha="center", va="center", fontsize=7.2, fontweight="bold", color="white", zorder=6)
    ax.text(x + 0.022, y, label.upper(), ha="left", va="center", fontsize=7.5, fontweight="bold", color=COLORS["muted"])


def token_grid(
    ax: Axes,
    xy: tuple[float, float],
    width: float,
    height: float,
    *,
    accent: str,
    highlighted: set[tuple[int, int]],
    rows: int = 4,
    cols: int = 6,
) -> None:
    x0, y0 = xy
    gap = min(width / cols, height / rows) * 0.12
    cell_width = (width - gap * (cols - 1)) / cols
    cell_height = (height - gap * (rows - 1)) / rows
    for row in range(rows):
        for col in range(cols):
            active = (row, col) in highlighted
            ax.add_patch(
                FancyBboxPatch(
                    (x0 + col * (cell_width + gap), y0 + (rows - row - 1) * (cell_height + gap)),
                    cell_width,
                    cell_height,
                    boxstyle="round,pad=0.001,rounding_size=0.003",
                    facecolor=accent if active else "#E9EDF2",
                    edgecolor="white",
                    linewidth=0.5,
                )
            )


def study_card(
    ax: Axes,
    xy: tuple[float, float],
    width: float,
    height: float,
    *,
    number: str,
    title: str,
    body: str,
    accent: str,
    status: str,
    status_face: str,
) -> None:
    x0, y0 = xy
    ax.add_patch(
        FancyBboxPatch(
            xy,
            width,
            height,
            boxstyle="round,pad=0.012,rounding_size=0.018",
            facecolor="white",
            edgecolor="#D9E0E7",
            linewidth=1.0,
        )
    )
    ax.add_patch(Rectangle((x0, y0 + height - 0.012), width, 0.012, facecolor=accent, edgecolor="none"))
    ax.add_patch(Circle((x0 + 0.030, y0 + height - 0.048), 0.017, facecolor=accent, edgecolor="none"))
    ax.text(x0 + 0.030, y0 + height - 0.048, number, ha="center", va="center", fontsize=8, fontweight="bold", color="white")
    ax.text(x0 + 0.058, y0 + height - 0.048, title, ha="left", va="center", fontsize=9.0, fontweight="bold", color=COLORS["ink"], linespacing=1.05)
    ax.text(x0 + 0.025, y0 + height - 0.090, body, ha="left", va="top", fontsize=8.3, color=COLORS["muted"], linespacing=1.35)
    badge_width = max(0.062, 0.0085 * len(status) + 0.026)
    ax.add_patch(
        FancyBboxPatch(
            (x0 + 0.022, y0 + 0.022),
            badge_width,
            0.034,
            boxstyle="round,pad=0.004,rounding_size=0.014",
            facecolor=status_face,
            edgecolor="none",
        )
    )
    ax.text(x0 + 0.022 + badge_width / 2, y0 + 0.039, status, ha="center", va="center", fontsize=7.2, fontweight="bold", color=accent)


def figure_graphical_abstract(output_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(13.2, 5.8))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.add_patch(Rectangle((0, 0), 1, 1, facecolor="#FBFCFE", edgecolor="none", zorder=-10))
    ax.text(
        0.035,
        0.945,
        "BUS-TokenAudit",
        fontsize=20,
        fontweight="bold",
        color=COLORS["ink"],
        va="top",
    )
    ax.text(
        0.035,
        0.875,
        "Matched lesion-background perturbation analysis of visual tokens in breast-ultrasound foundation models",
        fontsize=10,
        color=COLORS["muted"],
        va="top",
    )
    ax.plot([0.035, 0.965], [0.825, 0.825], color="#DDE3EA", linewidth=0.9)

    section_kicker(ax, 0.045, 0.785, "1", "Input", COLORS["ink"])
    section_kicker(ax, 0.295, 0.785, "2", "Model tokens", COLORS["dino"])
    section_kicker(ax, 0.515, 0.785, "3", "Matched perturbation", COLORS["lesion"])
    section_kicker(ax, 0.785, 0.785, "4", "Replicated result", COLORS["donor"])

    # Stylized ultrasound: schematic only, deliberately not patient data.
    x0, y0, w, h = 0.035, 0.255, 0.195, 0.455
    rng = np.random.default_rng(42)
    yy, xx = np.mgrid[0:220, 0:180]
    depth = 0.15 + 0.42 * (yy / yy.max())
    speckle = rng.rayleigh(0.42, size=xx.shape)
    banding = 0.06 * np.sin(yy / 7.5) + 0.03 * np.sin(xx / 11.0)
    image = np.clip(depth * speckle + banding, 0, 1)
    lesion_field = ((xx - 105) / 35) ** 2 + ((yy - 122) / 26) ** 2 < 1
    image[lesion_field] *= 0.18
    ax.imshow(image, extent=(x0, x0 + w, y0, y0 + h), origin="lower", cmap="gray", aspect="auto", zorder=1)
    ax.add_patch(Rectangle((x0, y0), w, h, facecolor="none", edgecolor="#24303D", linewidth=1.1, zorder=3))
    for gx in np.linspace(x0, x0 + w, 8):
        ax.plot([gx, gx], [y0, y0 + h], color="white", alpha=0.15, linewidth=0.45, zorder=2)
    for gy in np.linspace(y0, y0 + h, 10):
        ax.plot([x0, x0 + w], [gy, gy], color="white", alpha=0.15, linewidth=0.45, zorder=2)
    ax.add_patch(Ellipse((x0 + 0.114, y0 + 0.252), 0.075, 0.090, facecolor="none", edgecolor=COLORS["lesion"], linewidth=2.2, zorder=4))
    ax.text(x0 + w / 2, 0.225, "Ultrasound + lesion mask", ha="center", fontsize=9, fontweight="bold")
    ax.text(x0 + w / 2, 0.198, "tokenized without pixel editing", ha="center", fontsize=7.8, color=COLORS["muted"])

    arrow(ax, (0.242, 0.485), (0.282, 0.485), color="#9AA3AE")
    for y, label, accent, face in [
        (0.535, "DINOv2-Base", COLORS["dino"], "#EAF4FB"),
        (0.355, "Qwen2.5-VL-3B", COLORS["qwen"], "#FCF0E9"),
    ]:
        ax.add_patch(FancyBboxPatch((0.29, y), 0.165, 0.120, boxstyle="round,pad=0.012,rounding_size=0.020", facecolor=face, edgecolor="none"))
        ax.add_patch(Circle((0.318, y + 0.060), 0.016, facecolor=accent, edgecolor="none"))
        ax.text(0.345, y + 0.075, label, fontsize=9, fontweight="bold", color=COLORS["ink"], va="center")
        ax.text(0.345, y + 0.043, "visual tokens · 3 seeds", fontsize=7.6, color=COLORS["muted"], va="center")

    arrow(ax, (0.466, 0.485), (0.500, 0.485), color="#9AA3AE")
    ax.add_patch(FancyBboxPatch((0.505, 0.255), 0.225, 0.455, boxstyle="round,pad=0.012,rounding_size=0.020", facecolor="white", edgecolor="#D9E0E7", linewidth=1.0))
    token_grid(ax, (0.525, 0.515), 0.085, 0.125, accent=COLORS["lesion"], highlighted={(1, 2), (1, 3), (2, 2), (2, 3)})
    token_grid(ax, (0.625, 0.515), 0.085, 0.125, accent=COLORS["control"], highlighted={(0, 0), (0, 1), (1, 0), (1, 1)})
    ax.text(0.568, 0.485, "lesion", fontsize=7.8, ha="center", color=COLORS["lesion"], fontweight="bold")
    ax.text(0.668, 0.485, "matched background", fontsize=7.8, ha="center", color=COLORS["control"], fontweight="bold")
    ax.text(0.618, 0.445, "same count  •  same geometry", fontsize=7.6, ha="center", color=COLORS["muted"])
    ax.plot([0.53, 0.705], [0.415, 0.415], color="#E1E6EC", linewidth=0.8)
    ax.add_patch(FancyBboxPatch((0.535, 0.315), 0.165, 0.062, boxstyle="round,pad=0.008,rounding_size=0.016", facecolor="#EAF6EE", edgecolor="none"))
    ax.text(0.618, 0.346, "same-image background replacement", fontsize=8.2, ha="center", va="center", color=COLORS["donor"], fontweight="bold")

    arrow(ax, (0.742, 0.485), (0.770, 0.485), color="#9AA3AE")
    ax.add_patch(FancyBboxPatch((0.775, 0.255), 0.190, 0.455, boxstyle="round,pad=0.012,rounding_size=0.020", facecolor="white", edgecolor="#D9E0E7", linewidth=1.0))
    labels = ["Lesion", "Perilesional", "Distant"]
    values = [0.87, 0.59, 0.34]
    colors = [COLORS["lesion"], COLORS["near"], COLORS["far"]]
    for index, (label, value, color) in enumerate(zip(labels, values, colors, strict=True)):
        y = 0.630 - index * 0.080
        ax.text(0.790, y, label, fontsize=7.3, color=COLORS["muted"], va="center")
        ax.add_patch(FancyBboxPatch((0.860, y - 0.012), 0.080, 0.024, boxstyle="round,pad=0,rounding_size=0.010", facecolor="#EDF0F3", edgecolor="none"))
        ax.add_patch(FancyBboxPatch((0.860, y - 0.012), 0.080 * value, 0.024, boxstyle="round,pad=0,rounding_size=0.010", facecolor=color, edgecolor="none"))
    ax.text(0.870, 0.382, "replicated across", ha="center", fontsize=7.5, color=COLORS["muted"])
    ax.text(0.870, 0.350, "2 models × 2 cohorts", ha="center", fontsize=8.7, fontweight="bold", color=COLORS["ink"])
    ax.plot([0.795, 0.945], [0.320, 0.320], color="#E1E6EC", linewidth=0.8)
    ax.text(0.870, 0.285, "Reliance  ≠  correctness", ha="center", fontsize=8.4, fontweight="bold", color=COLORS["negative"])

    ax.add_patch(FancyBboxPatch((0.185, 0.060), 0.630, 0.080, boxstyle="round,pad=0.010,rounding_size=0.020", facecolor="#F1F4F7", edgecolor="none"))
    ax.text(0.500, 0.100, "The model may look at the right region and still interpret it incorrectly.", ha="center", va="center", fontsize=10.2, fontweight="bold", color=COLORS["ink"])
def figure_study_design(output_dir: Path) -> None:
    """Show data roles and analysis paths, not experiment verdicts."""
    fig, ax = plt.subplots(figsize=(10.6, 5.8))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(0.025, 0.975, "Data and analysis workflow", fontsize=16, fontweight="bold", va="top")

    def flow_card(
        xy: tuple[float, float],
        width: float,
        height: float,
        title: str,
        body: str,
        accent: str,
        face: str,
    ) -> None:
        x, y = xy
        ax.add_patch(FancyBboxPatch(
            xy, width, height, boxstyle="round,pad=0.010,rounding_size=0.012",
            facecolor=face, edgecolor="#D9E0E7", linewidth=0.9,
        ))
        ax.plot([x + 0.009, x + width - 0.009], [y + height - 0.010] * 2, color=accent, linewidth=2.3)
        ax.text(x + 0.012, y + height - 0.034, title, fontsize=10.4,
                fontweight="bold", va="top", color=COLORS["ink"])
        ax.text(x + 0.012, y + height - 0.089, body, fontsize=9.8,
                va="top", linespacing=1.35, color=COLORS["muted"])

    for x, letter, label in [
        (0.025, "a", "Data"),
        (0.295, "b", "Models and geometry"),
        (0.565, "c", "Perturbation"),
        (0.795, "d", "Evaluation"),
    ]:
        ax.text(x, 0.864, letter, fontsize=12, fontweight="bold", va="center")
        ax.text(x + 0.020, 0.864, label, fontsize=10.2, fontweight="bold", va="center")

    flow_card((0.025, 0.520), 0.215, 0.275, "Development data",
              "BUS-CoT development\nImages: train / validation\nDINOv2: 3,636 / 394\nQwen: 512 / 128",
              COLORS["dino"], "#EAF4FB")
    flow_card((0.025, 0.140), 0.215, 0.305, "Audit cohorts",
              "BrEaST: 252 cases\nBUS-UCLM: 264 images\n36 patient codes\nImages + lesion masks",
              COLORS["control"], "#F0F4F8")
    flow_card((0.295, 0.520), 0.215, 0.275, "Adapted models",
              "DINOv2-Base\nQwen2.5-VL-3B\n3 seeds per family\nFixed audit weights",
              COLORS["qwen"], "#FCF0E9")
    flow_card((0.295, 0.140), 0.215, 0.305, "Region mapping",
              "Model-specific grids\nLesion-mask mapping\nGeometry eligibility\n4 matched backgrounds",
              COLORS["control"], "#F0F4F8")
    flow_card((0.565, 0.260), 0.185, 0.395, "Replacement",
              "Lesion / background\nWithin-image mean\nSame-image\nbackground tokens\nProbability changes",
              COLORS["donor"], "#EAF6EE")
    flow_card((0.795, 0.580), 0.180, 0.210, "Primary effect",
              "Effect difference\nPatient clustering\n95% bootstrap CI",
              COLORS["dino"], "#EAF4FB")
    flow_card((0.795, 0.320), 0.180, 0.210, "Sensitivity",
              "Spatial / boundary\nReplacement values\nNorm / cosine shift",
              COLORS["qwen"], "#FCF0E9")
    flow_card((0.795, 0.060), 0.180, 0.210, "Case-level utility",
              "Correctness AUROC\nSelective prediction\nBrEaST subset",
              COLORS["negative"], "#F6EAF1")

    arrow(ax, (0.246, 0.650), (0.282, 0.650))
    arrow(ax, (0.246, 0.290), (0.282, 0.290))
    arrow(ax, (0.518, 0.650), (0.553, 0.568))
    arrow(ax, (0.518, 0.290), (0.553, 0.355))
    ax.plot([0.759, 0.776], [0.455, 0.455], color="#6B7280", linewidth=1.1)
    ax.plot([0.776, 0.776], [0.165, 0.685], color="#6B7280", linewidth=1.1)
    for y in (0.685, 0.425, 0.165):
        arrow(ax, (0.776, y), (0.787, y))
    ax.text(0.025, 0.015,
            "External cohorts are not used for training, calibration, or model selection.",
            fontsize=9.7, color=COLORS["muted"], va="center")
    save_figure(fig, output_dir, "fig2_study_design")


def figure_primary_effects(output_dir: Path, spatial: dict[str, Any], donor: dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.2), gridspec_kw={"wspace": 0.35})
    y = np.arange(len(COMBINATION_ORDER))[::-1]

    for ax, source, endpoint, title, color in [
        (axes[0], spatial, ("variants", "original", "multi_background_gap"), "Within-image mean replacement", COLORS["control"]),
        (axes[1], donor, ("donor_effects", "median_paired_gap"), "Same-image background-token replacement", COLORS["donor"]),
    ]:
        means: list[float] = []
        lows: list[float] = []
        highs: list[float] = []
        for key in COMBINATION_ORDER:
            node: Any = source["combinations"][key]
            for part in endpoint:
                node = node[part]
            means.append(node["mean"])
            lows.append(node["ci95"][0])
            highs.append(node["ci95"][1])
        means_array = np.asarray(means)
        ax.errorbar(
            means_array,
            y,
            xerr=np.vstack([means_array - np.asarray(lows), np.asarray(highs) - means_array]),
            fmt="o",
            color=color,
            ecolor=color,
            markersize=6,
            capsize=3,
            linewidth=1.5,
            zorder=3,
        )
        for yi, key, mean in zip(y, COMBINATION_ORDER, means, strict=True):
            model_color = COLORS["dino"] if key.startswith("dino") else COLORS["qwen"]
            ax.scatter(mean, yi, s=44, color=model_color, edgecolor="white", linewidth=0.7, zorder=4)
        ax.axvline(0, color=COLORS["ink"], linewidth=0.9)
        ax.set_yticks(y, [COMBINATION_LABELS[key] for key in COMBINATION_ORDER])
        ax.set_xlabel("Lesion–background effect difference (95% CI)")
        ax.set_title(title, loc="left", fontweight="bold")
        clean_axis(ax)

    panel_label(axes[0], "a")
    panel_label(axes[1], "b")
    fig.text(
        0.5,
        0.01,
        "Cluster bootstrap: 2,000 resamples; BrEaST uses case IDs, BUS-UCLM uses patient codes.",
        ha="center",
        fontsize=8,
        color=COLORS["muted"],
    )
    save_axis_panel(fig, axes[0], output_dir, "fig3a_mean_replacement")
    save_axis_panel(fig, axes[1], output_dir, "fig3b_donor_replacement")
    save_figure(fig, output_dir, "fig3_primary_effects")


def figure_spatial_and_boundary(output_dir: Path, spatial: dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.5), gridspec_kw={"wspace": 0.32})
    ax = axes[0]
    x = np.arange(4)
    xlabels = ["Lesion", "Perilesional", "Distant background", "Random background"]
    for index, key in enumerate(COMBINATION_ORDER):
        combo = spatial["combinations"][key]
        values = [
            combo["variants"]["original"]["lesion_effect"]["mean"],
            combo["spatial_gradient"]["near_effect"]["mean"],
            combo["spatial_gradient"]["far_effect"]["mean"],
            combo["spatial_gradient"]["mean_random_effect"]["mean"],
        ]
        color = COLORS["dino"] if key.startswith("dino") else COLORS["qwen"]
        linestyle = "-" if key.endswith("breast") else "--"
        marker = "o" if key.endswith("breast") else "s"
        ax.plot(x, values, marker=marker, color=color, linestyle=linestyle, linewidth=1.8, markersize=5, label=COMBINATION_LABELS[key])
    ax.set_xticks(x, xlabels, rotation=14, ha="right")
    ax.set_ylabel("Mean absolute probability change")
    ax.set_title("Perturbation effect by distance from lesion", loc="left", fontweight="bold")
    ax.legend(frameon=False, loc="upper right")
    clean_axis(ax, xgrid=False)
    ax.grid(axis="y", color=COLORS["grid"], linewidth=0.7)
    panel_label(ax, "a")

    ax = axes[1]
    variants = ["erode1", "original", "dilate1", "dilate2"]
    variant_labels = ["Erode 1 layer", "Original", "Dilate 1 layer", "Dilate 2 layers*"]
    offsets = np.linspace(-0.24, 0.24, len(COMBINATION_ORDER))
    for offset, key in zip(offsets, COMBINATION_ORDER, strict=True):
        means = np.array([spatial["combinations"][key]["variants"][variant]["multi_background_gap"]["mean"] for variant in variants])
        lows = np.array([spatial["combinations"][key]["variants"][variant]["multi_background_gap"]["ci95"][0] for variant in variants])
        highs = np.array([spatial["combinations"][key]["variants"][variant]["multi_background_gap"]["ci95"][1] for variant in variants])
        color = COLORS["dino"] if key.startswith("dino") else COLORS["qwen"]
        marker = "o" if key.endswith("breast") else "s"
        ax.errorbar(
            np.arange(4) + offset,
            means,
            yerr=np.vstack([means - lows, highs - means]),
            fmt=marker,
            color=color,
            ecolor=color,
            capsize=2,
            markersize=4.8,
            linewidth=1,
            label=COMBINATION_LABELS[key],
        )
    ax.axhline(0, color=COLORS["ink"], linewidth=0.9)
    ax.set_xticks(np.arange(4), variant_labels, fontsize=7.5)
    ax.set_ylabel("Lesion–background effect difference")
    ax.set_xlabel("Mask change on the token grid")
    ax.set_title("Mask-boundary sensitivity", loc="left", fontweight="bold")
    ax.set_ylim(-0.009, 0.150)
    clean_axis(ax, xgrid=False)
    ax.grid(axis="y", color=COLORS["grid"], linewidth=0.7)
    ax.text(0.99, 0.02, "* descriptive only: limited eligible sample size", transform=ax.transAxes, ha="right", fontsize=7.5, color=COLORS["muted"])
    panel_label(ax, "b")
    ax.legend(frameon=False, loc="upper right", fontsize=7)
    save_axis_panel(fig, axes[0], output_dir, "fig4a_spatial_gradient")
    save_axis_panel(fig, axes[1], output_dir, "fig4b_boundary_sensitivity")
    save_figure(fig, output_dir, "fig4_spatial_gradient_and_boundary")


def figure_distribution_diagnostic(output_dir: Path, donor: dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.8), gridspec_kw={"wspace": 0.38})
    fig.subplots_adjust(bottom=0.23)
    x = np.arange(len(COMBINATION_ORDER))
    xlabels = ["DINOv2\nBrEaST", "Qwen2.5-VL\nBrEaST", "DINOv2\nBUS-UCLM", "Qwen2.5-VL\nBUS-UCLM"]
    width = 0.34

    lesion = [donor["combinations"][key]["donor_effects"]["lesion_effect"]["mean"] for key in COMBINATION_ORDER]
    background = [donor["combinations"][key]["donor_effects"]["background_effect"]["mean"] for key in COMBINATION_ORDER]
    axes[0].bar(x - width / 2, lesion, width, color=COLORS["lesion"], label="Lesion positions")
    axes[0].bar(x + width / 2, background, width, color=COLORS["control"], label="Matched background")
    axes[0].set_ylabel("Mean absolute probability change")
    axes[0].set_xticks(x, xlabels, fontsize=7)
    axes[0].set_title("Background-token replacement", loc="left", fontweight="bold")
    axes[0].set_ylim(0, max(lesion + background) * 1.30)
    axes[0].legend(frameon=False)
    clean_axis(axes[0], xgrid=False)
    axes[0].grid(axis="y", color=COLORS["grid"], linewidth=0.7)
    panel_label(axes[0], "a", y=1.10)

    mean_norm = [donor["combinations"][key]["embedding_diagnostics"]["mean_relative_norm_change"]["mean"] for key in COMBINATION_ORDER]
    donor_norm = [donor["combinations"][key]["embedding_diagnostics"]["donor_relative_norm_change"]["mean"] for key in COMBINATION_ORDER]
    axes[1].bar(x - width / 2, mean_norm, width, color="#999999", label="Within-image mean")
    axes[1].bar(x + width / 2, donor_norm, width, color=COLORS["donor"], label="Same-image background tokens")
    axes[1].set_ylabel("Mean relative norm change")
    axes[1].set_xticks(x, xlabels, fontsize=7)
    axes[1].set_title("Relative norm change", loc="left", fontweight="bold")
    axes[1].set_ylim(0, max(mean_norm + donor_norm) * 1.25)
    axes[1].legend(frameon=False, fontsize=7)
    clean_axis(axes[1], xgrid=False)
    axes[1].grid(axis="y", color=COLORS["grid"], linewidth=0.7)
    panel_label(axes[1], "b", y=1.10)

    mean_cos = [donor["combinations"][key]["embedding_diagnostics"]["mean_cosine_distance"]["mean"] for key in COMBINATION_ORDER]
    donor_cos = [donor["combinations"][key]["embedding_diagnostics"]["donor_cosine_distance"]["mean"] for key in COMBINATION_ORDER]
    axes[2].bar(x - width / 2, mean_cos, width, color="#999999", label="Within-image mean")
    axes[2].bar(x + width / 2, donor_cos, width, color=COLORS["donor"], label="Same-image background tokens")
    axes[2].set_ylabel("Mean cosine distance")
    axes[2].set_xticks(x, xlabels, fontsize=7)
    axes[2].set_title("Cosine distance", loc="left", fontweight="bold")
    axes[2].set_ylim(0, max(mean_cos + donor_cos) * 1.25)
    axes[2].legend(frameon=False, fontsize=7)
    clean_axis(axes[2], xgrid=False)
    axes[2].grid(axis="y", color=COLORS["grid"], linewidth=0.7)
    panel_label(axes[2], "c", y=1.10)
    fig.text(
        0.5,
        0.005,
        "Same-image background tokens reproduce the larger lesion effect, but relocation is not guaranteed to remain in-distribution.",
        ha="center",
        fontsize=8,
        color=COLORS["muted"],
    )
    save_axis_panel(fig, axes[0], output_dir, "fig5a_donor_effects")
    save_axis_panel(fig, axes[1], output_dir, "fig5b_norm_displacement")
    save_axis_panel(fig, axes[2], output_dir, "fig5c_directional_displacement")
    save_figure(fig, output_dir, "fig5_distribution_diagnostic")


def figure_reliability_boundary(output_dir: Path, reliability: dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.7, 4.8), gridspec_kw={"wspace": 0.35})
    fig.subplots_adjust(bottom=0.28)

    auc = reliability["correctness_auroc"]["cross_model_evidence"]
    ci = reliability["bootstrap"]["estimates"]["evidence_correctness_auroc"]["ci95"]
    axes[0].errorbar(
        [auc],
        [0],
        xerr=[[auc - ci[0]], [ci[1] - auc]],
        fmt="o",
        markersize=7,
        color=COLORS["negative"],
        ecolor=COLORS["negative"],
        capsize=4,
    )
    axes[0].axvline(0.5, color=COLORS["ink"], linestyle="--", linewidth=1, label="Chance")
    axes[0].set_xlim(0.42, 0.66)
    axes[0].set_yticks([0], ["Mean percentile rank\nof effect differences"])
    axes[0].set_xlabel("AUROC for correct vs incorrect diagnosis")
    axes[0].set_title("Correctness discrimination", loc="left", fontweight="bold")
    axes[0].legend(frameon=False, loc="lower right")
    clean_axis(axes[0])
    panel_label(axes[0], "a", y=1.12)

    all_ba = reliability["ensemble_all"]["balanced_accuracy"]
    policies = reliability["policies_at_80_percent"]
    coverage_label = f"{100 * policies['evidence']['realized_coverage']:.1f}%"
    labels = ["All cases\n(100%)", f"Effect rank\n({coverage_label})", f"Confidence\n({coverage_label})", f"Effect + confidence\n({coverage_label})"]
    values = [
        all_ba,
        policies["evidence"]["retained"]["balanced_accuracy"],
        policies["confidence"]["retained"]["balanced_accuracy"],
        policies["combined"]["retained"]["balanced_accuracy"],
    ]
    bar_colors = ["#999999", COLORS["negative"], COLORS["control"], COLORS["donor"]]
    axes[1].bar(np.arange(4), values, color=bar_colors, width=0.68)
    axes[1].set_ylim(0.60, 0.68)
    axes[1].set_xticks(np.arange(4), labels, fontsize=7)
    axes[1].set_ylabel("Balanced accuracy")
    axes[1].set_title("All cases vs selected cases", loc="left", fontweight="bold")
    clean_axis(axes[1], xgrid=False)
    axes[1].grid(axis="y", color=COLORS["grid"], linewidth=0.7)
    for xi, value in enumerate(values):
        axes[1].text(xi, value + 0.002, f"{value:.3f}", ha="center", fontsize=8)
    panel_label(axes[1], "b", x=-0.14, y=1.12)
    fig.text(
        0.5,
        0.005,
        "Case-level reliability was not supported: looking at the lesion is not equivalent to interpreting it correctly.",
        ha="center",
        fontsize=8.5,
        fontweight="bold",
        color=COLORS["negative"],
    )
    save_axis_panel(fig, axes[0], output_dir, "fig6a_error_identification")
    save_axis_panel(fig, axes[1], output_dir, "fig6b_fixed_coverage")
    save_figure(fig, output_dir, "fig6_reliability_boundary")


def write_csv(path: Path, header: list[str], rows: list[list[Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def write_tables(spatial: dict[str, Any], donor: dict[str, Any], reliability: dict[str, Any]) -> None:
    primary_rows: list[list[Any]] = []
    boundary_rows: list[list[Any]] = []
    donor_rows: list[list[Any]] = []
    for key in COMBINATION_ORDER:
        original = spatial["combinations"][key]["variants"]["original"]
        gap = original["multi_background_gap"]
        primary_rows.append(
            [
                COMBINATION_LABELS[key],
                original["lesion_effect"]["mean"],
                original["median_background_effect"]["mean"],
                gap["mean"],
                gap["ci95"][0],
                gap["ci95"][1],
                original["pairwise_superiority"]["mean"],
                gap["images"],
                gap["patients"],
            ]
        )
        for variant in ("erode1", "original", "dilate1", "dilate2"):
            item = spatial["combinations"][key]["variants"][variant]["multi_background_gap"]
            boundary_rows.append([COMBINATION_LABELS[key], variant, item["mean"], item["ci95"][0], item["ci95"][1], item["images"], item["patients"]])
        effects = donor["combinations"][key]["donor_effects"]
        diag = donor["combinations"][key]["embedding_diagnostics"]
        donor_rows.append(
            [
                COMBINATION_LABELS[key],
                effects["lesion_effect"]["mean"],
                effects["background_effect"]["mean"],
                effects["median_paired_gap"]["mean"],
                effects["median_paired_gap"]["ci95"][0],
                effects["median_paired_gap"]["ci95"][1],
                effects["pairwise_superiority"]["mean"],
                diag["mean_relative_norm_change"]["mean"],
                diag["donor_relative_norm_change"]["mean"],
                diag["mean_cosine_distance"]["mean"],
                diag["donor_cosine_distance"]["mean"],
            ]
        )
    write_csv(
        TABLE_OUTPUT / "table2_primary_effects.csv",
        ["model_cohort", "mean_lesion_effect", "mean_within_case_median_background_effect", "mean_lesion_background_effect_difference", "ci95_low", "ci95_high", "mean_pairwise_proportion_lesion_gt_background_ties_half", "images", "patients"],
        primary_rows,
    )
    write_csv(
        TABLE_OUTPUT / "table3_boundary_sensitivity.csv",
        ["model_cohort", "mask_variant", "mean_lesion_background_effect_difference", "ci95_low", "ci95_high", "images", "patients"],
        boundary_rows,
    )
    write_csv(
        TABLE_OUTPUT / "table4_donor_diagnostic.csv",
        ["model_cohort", "mean_within_case_median_lesion_effect", "mean_within_case_median_background_effect", "mean_within_case_median_paired_effect_difference", "ci95_low", "ci95_high", "mean_pairwise_proportion_lesion_gt_background_ties_half", "mean_replacement_relative_norm_change", "background_token_replacement_relative_norm_change", "mean_replacement_cosine_distance", "background_token_replacement_cosine_distance"],
        donor_rows,
    )
    write_csv(
        TABLE_OUTPUT / "table5_reliability_boundary.csv",
        ["metric", "estimate", "ci95_low", "ci95_high"],
        [
            [
                "correctness_auroc",
                reliability["correctness_auroc"]["cross_model_evidence"],
                reliability["bootstrap"]["estimates"]["evidence_correctness_auroc"]["ci95"][0],
                reliability["bootstrap"]["estimates"]["evidence_correctness_auroc"]["ci95"][1],
            ],
            [
                "effect_rank_balanced_accuracy_change_at_80pct_requested_coverage",
                reliability["observed_differences"]["evidence_balanced_accuracy_change"],
                reliability["bootstrap"]["estimates"]["evidence_balanced_accuracy_change"]["ci95"][0],
                reliability["bootstrap"]["estimates"]["evidence_balanced_accuracy_change"]["ci95"][1],
            ],
            [
                "effect_plus_confidence_minus_confidence_balanced_accuracy_at_80pct_requested_coverage",
                reliability["observed_differences"]["combined_minus_confidence_balanced_accuracy"],
                reliability["bootstrap"]["estimates"]["combined_minus_confidence_balanced_accuracy"]["ci95"][0],
                reliability["bootstrap"]["estimates"]["combined_minus_confidence_balanced_accuracy"]["ci95"][1],
            ],
        ],
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate BUS-TokenAudit manuscript figures and frozen tables.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_style()
    spatial = load_json(ROOT / "outputs" / "token_spatial_controls_v4" / "results.json")
    donor = load_json(ROOT / "outputs" / "token_distribution_diagnostic" / "results.json")
    reliability = load_json(ROOT / "outputs" / "token_reliability_gate" / "results.json")

    figure_graphical_abstract(args.output_dir)
    figure_study_design(args.output_dir)
    figure_primary_effects(args.output_dir, spatial, donor)
    figure_spatial_and_boundary(args.output_dir, spatial)
    figure_distribution_diagnostic(args.output_dir, donor)
    figure_reliability_boundary(args.output_dir, reliability)
    write_tables(spatial, donor, reliability)


if __name__ == "__main__":
    main()
