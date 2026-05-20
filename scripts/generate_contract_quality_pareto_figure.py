import json
from pathlib import Path

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "paper" / "ieee_conference_template" / "figures"
SUMMARY_PATH = ROOT / "artifacts" / "results" / "mimic_iv" / "contract_quality_complete_v1" / "contract_quality_summary.json"


def save(fig, name):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png", "svg"):
        fig.savefig(OUT_DIR / f"{name}.{ext}", bbox_inches="tight", facecolor="white", dpi=240)


def main():
    payload = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    rows = [
        {
            "method": row["method"],
            "red": float(row["red_at_10"]),
            "auprc": float(row["bridge_auprc"]),
            "coverage": int(row["coverage_at_10"]),
            "schema": float(row["schema_survival_at_10"]),
            "pass": row["transfer_pass"],
        }
        for row in payload["rows"]
    ]
    colors = ["#0f766e" if r["pass"] == "2/2" else "#b91c1c" for r in rows]
    sizes = [50 + 11 * r["coverage"] for r in rows]

    fig, ax = plt.subplots(figsize=(6.7, 3.85), dpi=240)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.grid(True, color="#e5e7eb", linewidth=0.8)

    ax.axvspan(0.36, 0.55, color="#ecfdf5", alpha=0.85, zorder=0)
    ax.text(0.372, 0.842, "lower redundancy", fontsize=6.7, color="#64748b", ha="left", va="bottom")
    ax.axhline(0.792, color="#111827", linestyle=(0, (5, 4)), linewidth=1.0)
    ax.text(0.372, 0.798, "GBDT-Stats reference", fontsize=6.8, ha="left", va="bottom", color="#111827")

    label_offsets = {
        "FMG-Bridge": (0.012, 0.030, "left"),
        "PrefixSpan": (-0.010, -0.030, "right"),
        "RuleGrowth": (0.012, 0.010, "left"),
        "Matrix Profile": (0.012, -0.018, "left"),
        "Shapelet": (0.012, 0.010, "left"),
    }
    for row, color, size in zip(rows, colors, sizes):
        marker = "*" if row["method"] == "FMG-Bridge" else "o"
        ax.scatter(row["red"], row["auprc"], s=size, marker=marker, color=color, alpha=0.92, edgecolor="white", linewidth=0.9, zorder=3)
        dx, dy, ha = label_offsets.get(row["method"], (0.012, 0.010, "left"))
        ax.text(
            row["red"] + dx,
            row["auprc"] + dy,
            f"{row['method']} ({row['coverage']})",
            fontsize=7.2,
            ha=ha,
            va="center",
            color="#111827",
            zorder=4,
        )

    ax.set_xlim(-0.04, 0.86)
    ax.set_ylim(0.49, 0.86)
    ax.set_xlabel("Top-10 redundancy penalty (lower is better)", fontsize=8.0)
    ax.set_ylabel("Frozen-bridge AUPRC", fontsize=8.0)
    ax.tick_params(labelsize=7.0)

    legend_handles = [
        plt.Line2D([], [], marker="o", linestyle="", color="#0f766e", markersize=5.5, label="2/2 transfer pass"),
        plt.Line2D([], [], marker="o", linestyle="", color="#b91c1c", markersize=5.5, label="failed transfer gate"),
        plt.Line2D([], [], marker="*", linestyle="", color="#0f766e", markersize=7.0, label="FMG-Bridge"),
    ]
    ax.legend(handles=legend_handles, loc="lower center", bbox_to_anchor=(0.50, -0.32), ncol=3, fontsize=6.6, frameon=False)

    fig.text(
        0.505,
        0.975,
        "Contract-quality frontier: x=redundancy, y=bridge utility, bubble size=program coverage, color=external transfer gate.",
        ha="center",
        va="top",
        fontsize=7.4,
        color="#334155",
    )
    fig.subplots_adjust(top=0.90, bottom=0.24, left=0.10, right=0.98)
    save(fig, "contract_quality_pareto")
    save(fig, "intro_final_ch1_forest")
    plt.close(fig)


if __name__ == "__main__":
    main()
