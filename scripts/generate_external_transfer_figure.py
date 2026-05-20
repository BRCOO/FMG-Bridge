from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
EVIDENCE_PATH = ROOT / "artifacts" / "results" / "mimic_iv" / "icde_baseline_evidence.json"
OUT_DIR = ROOT / "paper" / "ieee_conference_template" / "figures"
SOURCE_DIR = OUT_DIR / "source_data"

MM = 1 / 25.4

COLORS = {
    "bg": "#FFFFFF",
    "text": "#000000",
    "muted": "#2B2B2B",
    "grid": "#DCEBE7",
    "internal": "#000000",
    "eicu": "#0F766E",
    "hirid": "#355C9A",
    "shift_pos": "#355C9A",
    "shift_neg": "#B65C62",
    "zero": "#000000",
    "line": "#BFCFCC",
    "ref": "#B65C62",
    "axis": "#000000",
    "row": "#FAFCFB",
}


def set_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "svg.fonttype": "none",
            "font.size": 5.8,
            "axes.labelsize": 5.9,
            "axes.titlesize": 6.2,
            "legend.fontsize": 5.3,
            "axes.linewidth": 0.55,
            "lines.linewidth": 0.8,
            "lines.markersize": 2.8,
            "xtick.labelsize": 5.2,
            "ytick.labelsize": 5.4,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "xtick.major.size": 2.0,
            "ytick.major.size": 2.0,
            "xtick.major.width": 0.55,
            "ytick.major.width": 0.55,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": 600,
            "figure.dpi": 170,
        }
    )


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_source_data(rows: list[dict]) -> None:
    SOURCE_DIR.mkdir(parents=True, exist_ok=True)
    with (SOURCE_DIR / "external_transfer_figure.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "method_id",
                "method",
                "internal_auprc",
                "eicu_auprc",
                "hirid_auprc",
                "eicu_change_pp",
                "hirid_change_pp",
            ],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def extract_rows(evidence: dict) -> list[dict]:
    names = evidence["paper_display_names"]
    transfer = evidence["external_transfer"]
    internal = transfer["internal"]["per_model"]
    eicu = transfer["cohorts"]["external_eicu_v20_mid60"]["per_model"]
    hirid = transfer["cohorts"]["external_hircid_mid60"]["per_model"]

    rows = []
    order = sorted(internal.keys(), key=lambda key: internal[key]["internal_auprc"], reverse=True)
    short_labels = {
        "GBDT-Stats": "GBDT-Stats",
        "LR-Stats": "LR-Stats",
        "GRU-D": "GRU-D",
        "mTAN": "mTAN",
        "AdaCare": "AdaCare",
        "RETAIN": "RETAIN",
        "STraTS-supervised variant": "STraTS-sup.",
    }

    for method_id in order:
        internal_auprc = float(internal[method_id]["internal_auprc"])
        eicu_auprc = float(eicu[method_id]["external_auprc"])
        hirid_auprc = float(hirid[method_id]["external_auprc"])
        method_name = names[method_id]
        rows.append(
            {
                "method_id": method_id,
                "method": short_labels.get(method_name, method_name),
                "internal_auprc": internal_auprc,
                "eicu_auprc": eicu_auprc,
                "hirid_auprc": hirid_auprc,
                "eicu_change_pp": (eicu_auprc - internal_auprc) * 100.0,
                "hirid_change_pp": (hirid_auprc - internal_auprc) * 100.0,
            }
        )
    return rows


def save_pub(fig: plt.Figure, stem: str, width_mm: float, height_mm: float) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.set_size_inches(width_mm * MM, height_mm * MM)
    for ext in ["svg", "pdf", "png", "tiff"]:
        kwargs = {"bbox_inches": "tight", "facecolor": COLORS["bg"]}
        if ext in {"png", "tiff"}:
            kwargs["dpi"] = 600
        fig.savefig(OUT_DIR / f"{stem}.{ext}", **kwargs)
    plt.close(fig)


def draw_figure(rows: list[dict]) -> None:
    rows = sorted(rows, key=lambda row: row["hirid_change_pp"], reverse=True)
    fig = plt.figure(facecolor=COLORS["bg"])

    ax = fig.add_axes([0.20, 0.19, 0.49, 0.68])
    ax_delta = fig.add_axes([0.755, 0.19, 0.19, 0.68], sharey=ax)

    ax.set_xlim(0.45, 0.97)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.invert_yaxis()

    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([row["method"] for row in rows], color=COLORS["text"])
    ax.set_xticks([0.5, 0.7, 0.9])
    ax.set_xticklabels(["0.5", "0.7", "0.9"], color=COLORS["text"])
    ax.set_xlabel("AUPRC", labelpad=2, color=COLORS["text"])

    for spine in ["top", "right", "left"]:
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color(COLORS["axis"])
    ax.spines["bottom"].set_linewidth(0.62)
    ax.tick_params(axis="y", length=0, pad=3, colors=COLORS["text"])
    ax.tick_params(axis="x", length=2.0, width=0.55, pad=2, colors=COLORS["text"])

    ax_delta.set_xlim(-10.5, 20.8)
    ax_delta.set_ylim(ax.get_ylim())
    ax_delta.set_xticks([-10, 0, 10, 20])
    ax_delta.set_xticklabels(["-10", "0", "+10", "+20"], color=COLORS["text"])
    ax_delta.set_xlabel("HiRID-ext shift (pp)", labelpad=2, color=COLORS["text"])
    ax_delta.tick_params(axis="x", length=2.0, width=0.55, pad=2, colors=COLORS["text"])
    ax_delta.tick_params(axis="y", labelleft=False, length=0)
    for spine in ["top", "right", "left"]:
        ax_delta.spines[spine].set_visible(False)
    ax_delta.spines["bottom"].set_color(COLORS["axis"])
    ax_delta.spines["bottom"].set_linewidth(0.62)
    ax_delta.axvline(0, color=COLORS["zero"], linewidth=0.72, zorder=1)
    for tick in [-10, 10, 20]:
        ax_delta.axvline(tick, color=COLORS["grid"], linewidth=0.50, alpha=0.58, zorder=0)

    for tick in [0.5, 0.7, 0.9]:
        ax.axvline(tick, color=COLORS["grid"], linewidth=0.55, alpha=0.58, zorder=0)

    for i, row in enumerate(rows):
        if i % 2 == 0:
            ax.axhspan(i - 0.32, i + 0.32, color=COLORS["row"], zorder=0)
            ax_delta.axhspan(i - 0.32, i + 0.32, color=COLORS["row"], zorder=0)

        xs = [row["internal_auprc"], row["eicu_auprc"], row["hirid_auprc"]]
        ax.plot([min(xs), max(xs)], [i, i], color=COLORS["line"], linewidth=0.72, zorder=1)
        ax.scatter(xs[0], i, s=17, facecolor="white", edgecolor=COLORS["internal"], linewidth=0.72, zorder=4)
        ax.scatter(xs[1], i, s=19, facecolor=COLORS["eicu"], edgecolor="white", linewidth=0.32, zorder=5)
        ax.scatter(xs[2], i, s=19, marker="s", facecolor=COLORS["hirid"], edgecolor="white", linewidth=0.32, zorder=5)

        shift = row["hirid_change_pp"]
        shift_color = COLORS["shift_pos"] if shift >= 0 else COLORS["shift_neg"]
        ax_delta.hlines(i, 0, shift, color=COLORS["line"], linewidth=0.86, zorder=2)
        ax_delta.scatter(
            shift,
            i,
            s=17,
            marker="o" if shift >= 0 else "s",
            facecolor=shift_color,
            edgecolor="white",
            linewidth=0.4,
            zorder=3,
        )
    fig.text(0.20, 0.922, "Cross-cohort AUPRC", ha="left", va="center", fontsize=5.9, color=COLORS["text"])
    fig.text(0.945, 0.922, "HiRID-ext shift", ha="right", va="center", fontsize=5.2, color=COLORS["muted"])
    fig.add_artist(plt.Line2D([0.20, 0.945], [0.890, 0.890], transform=fig.transFigure, color=COLORS["axis"], linewidth=0.62))

    save_pub(fig, "external_transfer_forest_nature", 89, 44)


def main() -> None:
    set_style()
    evidence = load_json(EVIDENCE_PATH)
    rows = extract_rows(evidence)
    write_source_data(rows)
    draw_figure(rows)


if __name__ == "__main__":
    main()
