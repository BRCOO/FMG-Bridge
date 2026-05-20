from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "paper" / "ieee_conference_template" / "figures"


COLORS = {
    "bg": "#ffffff",
    "ink": "#111827",
    "muted": "#6b7280",
    "line": "#cbd5e1",
    "blue": "#2563eb",
    "green": "#059669",
    "purple": "#7c3aed",
    "orange": "#ea580c",
    "red": "#dc2626",
    "blue_fill": "#eff6ff",
    "green_fill": "#ecfdf5",
    "purple_fill": "#f5f3ff",
    "orange_fill": "#fff7ed",
    "gray_fill": "#f8fafc",
}


def add_box(ax, x, y, w, h, title, subtitle, fill, edge):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.010,rounding_size=0.012",
        linewidth=1.15,
        edgecolor=edge,
        facecolor=fill,
    )
    ax.add_patch(patch)
    ax.text(
        x + w / 2,
        y + h * 0.64,
        title,
        ha="center",
        va="center",
        fontsize=8.0,
        fontweight="semibold",
        color=COLORS["ink"],
    )
    if subtitle:
        ax.text(
            x + w / 2,
            y + h * 0.34,
            subtitle,
            ha="center",
            va="center",
            fontsize=6.2,
            color=COLORS["muted"],
        )
    return patch


def add_lane(ax, y, label):
    ax.text(
        0.035,
        y,
        label,
        ha="left",
        va="center",
        fontsize=7.4,
        fontweight="semibold",
        color=COLORS["muted"],
    )
    ax.plot([0.03, 0.97], [y - 0.035, y - 0.035], color="#e5e7eb", lw=0.8)


def arrow(ax, start, end, color=None, dashed=False, rad=0.0):
    patch = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>",
        mutation_scale=10,
        linewidth=1.15,
        linestyle="--" if dashed else "-",
        color=color or COLORS["blue"],
        connectionstyle=f"arc3,rad={rad}",
    )
    ax.add_patch(patch)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10.8, 4.3), dpi=220)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor(COLORS["bg"])
    ax.set_facecolor(COLORS["bg"])

    ax.text(
        0.5,
        0.95,
        "Fixed-Contract Temporal Program Discovery Engine",
        ha="center",
        va="center",
        fontsize=13.2,
        fontweight="semibold",
        color=COLORS["ink"],
    )

    add_lane(ax, 0.86, "sources and indexes")
    add_box(ax, 0.06, 0.75, 0.13, 0.08, "MIMIC-IV", "source schema", COLORS["blue_fill"], "#bfdbfe")
    add_box(ax, 0.21, 0.75, 0.13, 0.08, "eICU", "external schema", COLORS["blue_fill"], "#bfdbfe")
    add_box(ax, 0.36, 0.75, 0.13, 0.08, "HiRID-ext", "schema loss", COLORS["blue_fill"], "#bfdbfe")
    add_box(ax, 0.56, 0.75, 0.13, 0.08, "Event Store", "sparse events", COLORS["green_fill"], "#a7f3d0")
    add_box(ax, 0.71, 0.75, 0.13, 0.08, "Anchor Index", "windows + controls", COLORS["green_fill"], "#a7f3d0")
    add_box(ax, 0.86, 0.75, 0.10, 0.08, "Schema Map", "core + drops", COLORS["green_fill"], "#a7f3d0")

    add_lane(ax, 0.64, "contract control")
    add_box(ax, 0.08, 0.53, 0.18, 0.08, "Contract Manager", "split, seeds, budgets", COLORS["purple_fill"], "#ddd6fe")
    add_box(ax, 0.31, 0.53, 0.18, 0.08, "Transfer Protocol", "projection, no repair", COLORS["purple_fill"], "#ddd6fe")
    add_box(ax, 0.54, 0.53, 0.18, 0.08, "Stress Probes", "fixed audit matrix", COLORS["purple_fill"], "#ddd6fe")
    add_box(ax, 0.77, 0.53, 0.18, 0.08, "Artifact Manifest", "traces + outputs", COLORS["purple_fill"], "#ddd6fe")

    add_lane(ax, 0.42, "candidate discovery")
    miners = [
        ("PrefixSpan", 0.08),
        ("RuleGrowth", 0.25),
        ("Shapelet", 0.42),
        ("Matrix Profile", 0.59),
        ("FMG Generator", 0.76),
    ]
    for name, x in miners:
        add_box(ax, x, 0.31, 0.15, 0.08, name, "miner API", COLORS["orange_fill"], "#fed7aa")

    add_lane(ax, 0.20, "contracted compilation and audits")
    add_box(ax, 0.08, 0.09, 0.16, 0.08, "Program Registry", "identity + survival", COLORS["gray_fill"], COLORS["line"])
    add_box(ax, 0.30, 0.09, 0.16, 0.08, "Diversified Selection", "top-K + hard caps", COLORS["gray_fill"], COLORS["line"])
    add_box(ax, 0.52, 0.09, 0.16, 0.08, "Frozen Bridge", "firing matrix", COLORS["gray_fill"], COLORS["line"])
    add_box(ax, 0.74, 0.09, 0.16, 0.08, "Audit Runner", "transfer + stress", COLORS["gray_fill"], COLORS["line"])

    arrow(ax, (0.49, 0.79), (0.56, 0.79), COLORS["green"])
    arrow(ax, (0.69, 0.79), (0.71, 0.79), COLORS["green"])
    arrow(ax, (0.84, 0.79), (0.86, 0.79), COLORS["green"])
    arrow(ax, (0.63, 0.75), (0.63, 0.39), COLORS["green"], dashed=True)
    arrow(ax, (0.17, 0.53), (0.17, 0.39), COLORS["purple"], dashed=True)
    arrow(ax, (0.40, 0.53), (0.40, 0.39), COLORS["purple"], dashed=True)
    arrow(ax, (0.63, 0.53), (0.63, 0.39), COLORS["purple"], dashed=True)
    arrow(ax, (0.86, 0.53), (0.86, 0.17), COLORS["purple"], dashed=True)

    for _, x in miners:
        arrow(ax, (x + 0.075, 0.31), (0.16, 0.17), COLORS["blue"], rad=-0.05)
    arrow(ax, (0.24, 0.13), (0.30, 0.13), COLORS["blue"])
    arrow(ax, (0.46, 0.13), (0.52, 0.13), COLORS["blue"])
    arrow(ax, (0.68, 0.13), (0.74, 0.13), COLORS["blue"])
    arrow(ax, (0.90, 0.13), (0.96, 0.13), COLORS["red"])
    ax.text(0.965, 0.13, "metrics + manifests", ha="left", va="center", fontsize=6.4, color=COLORS["muted"])

    legend_y = 0.025
    legend = [
        (COLORS["green"], "event/index data"),
        (COLORS["purple"], "fixed contract control"),
        (COLORS["blue"], "candidate/program data"),
        (COLORS["red"], "audit output"),
    ]
    x = 0.20
    for color, label in legend:
        ax.plot([x, x + 0.035], [legend_y, legend_y], color=color, lw=1.5)
        ax.text(x + 0.045, legend_y, label, fontsize=6.5, va="center", color=COLORS["muted"])
        x += 0.19

    for ext in ("pdf", "png", "svg"):
        fig.savefig(OUT_DIR / f"contract_execution_engine.{ext}", bbox_inches="tight", facecolor=COLORS["bg"])
    plt.close(fig)


if __name__ == "__main__":
    main()
