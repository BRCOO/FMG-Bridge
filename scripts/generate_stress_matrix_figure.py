from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
EVIDENCE_PATH = ROOT / "artifacts" / "results" / "mimic_iv" / "icde_baseline_evidence.json"
OUT_DIR = ROOT / "paper" / "ieee_conference_template" / "figures"
SOURCE_DIR = OUT_DIR / "source_data"

MM = 1 / 25.4

PALETTE = {
    "bg": "#FFFFFF",
    "grid": "#E5E7EB",
    "text": "#000000",
    "muted": "#000000",
    "axis": "#000000",
    "teal": "#1F766E",
    "teal_light": "#E7F3F0",
    "warn": "#B65C62",
    "warn_light": "#F4E4E6",
    "gold": "#A47A3D",
    "gold_light": "#F8F3EB",
    "na": "#F7F8FA",
    "na_edge": "#C9D0D8",
}

MODEL_LABELS = {
    "gbdt_stats": "GBDT-Stats",
    "lr_stats": "LR-Stats",
    "strats_seq": "STraTS-sup.",
    "grud_lite": "GRU-D",
    "mtan_seq": "mTAN",
    "retain_seq": "RETAIN",
    "adacare_seq": "AdaCare",
}

SCENARIO_ORDER = [
    "label_shuffle_null",
    "temporal_compression",
    "baseline_locked",
    "significance_hardening",
    "sparse_exclusion",
    "escalation_window_change",
]

SCENARIO_LABELS = {
    "label_shuffle_null": "Label-shuffle null",
    "temporal_compression": "Temporal compression",
    "baseline_locked": "Locked reference",
    "significance_hardening": "Significance hardening",
    "sparse_exclusion": "Sparse exclusion",
    "escalation_window_change": "Escalation-only slice",
}

STATUS_COLORS = {
    "green": "#2AA198",
    "yellow": "#A47A3D",
    "red": "#B65C62",
}

COLUMN_SPECS = [
    ("baseline_locked", "Baseline", "neutral", 0.72),
    ("significance_hardening", "Hardening", "neutral", 0.72),
    ("sparse_exclusion", "Sparse", "neutral", 0.72),
    ("temporal_compression", "Compression", "window shift", 0.92),
    ("escalation_window_change", "Escalation", "window shift", 0.92),
    ("label_shuffle_null", "Shuffle", "null probe", 0.92),
]


def set_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "svg.fonttype": "none",
            "font.size": 6.4,
            "axes.labelsize": 6.6,
            "axes.titlesize": 6.8,
            "xtick.labelsize": 5.9,
            "ytick.labelsize": 6.1,
            "axes.linewidth": 0.62,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "xtick.major.size": 2.0,
            "ytick.major.size": 2.0,
            "xtick.major.width": 0.62,
            "ytick.major.width": 0.62,
            "savefig.dpi": 600,
            "figure.dpi": 170,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_source_data(records: list[dict]) -> None:
    SOURCE_DIR.mkdir(parents=True, exist_ok=True)
    with (SOURCE_DIR / "stress_matrix_figure.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["scenario", "status", "model_id", "model", "delta_auprc", "n_episodes"],
        )
        writer.writeheader()
        for row in records:
            writer.writerow(row)


def extract_matrix(evidence: dict) -> tuple[np.ndarray, np.ndarray, list[str], list[str], list[str], list[dict]]:
    stress_rows = {row["scenario"]: row for row in evidence["stress_matrix"]["rows"]}
    baseline = stress_rows["baseline_locked"]["per_model"]
    model_order = sorted(
        baseline.keys(),
        key=lambda key: baseline[key]["reference_auprc"],
        reverse=True,
    )

    values = np.full((len(model_order), len(SCENARIO_ORDER)), np.nan, dtype=float)
    mask = np.zeros_like(values, dtype=bool)
    statuses: list[str] = []
    source_rows: list[dict] = []

    for j, scenario in enumerate(SCENARIO_ORDER):
        srow = stress_rows[scenario]
        statuses.append(srow["status"])
        for i, model_id in enumerate(model_order):
            payload = srow["per_model"][model_id]
            delta = payload["auprc_delta"]
            if delta is None:
                mask[i, j] = True
            else:
                values[i, j] = float(delta)
            source_rows.append(
                {
                    "scenario": scenario,
                    "status": srow["status"],
                    "model_id": model_id,
                    "model": MODEL_LABELS[model_id],
                    "delta_auprc": "" if delta is None else f"{float(delta):.6f}",
                    "n_episodes": int(payload["n_episodes"]),
                }
            )

    row_labels = [MODEL_LABELS[mid] for mid in model_order]
    col_labels = [SCENARIO_LABELS[s] for s in SCENARIO_ORDER]
    return values, mask, row_labels, col_labels, statuses, source_rows


def _ridge_density(samples: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Small deterministic KDE for compact stress-distribution ridges."""
    if samples.size == 0:
        return np.zeros_like(grid)
    if np.allclose(samples, samples[0]):
        width = 0.018
        density = np.exp(-0.5 * ((grid - samples[0]) / width) ** 2)
    else:
        spread = float(np.std(samples))
        width = max(0.018, 1.06 * spread * (samples.size ** -0.2))
        density = np.exp(-0.5 * ((grid[:, None] - samples[None, :]) / width) ** 2).sum(axis=1)
    return density / max(float(np.max(density)), 1e-12)


def save_pub(fig: plt.Figure, stem: str, width_mm: float, height_mm: float) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.set_size_inches(width_mm * MM, height_mm * MM)
    for ext in ["svg", "pdf", "png", "tiff"]:
        kwargs = {"bbox_inches": "tight", "facecolor": PALETTE["bg"]}
        if ext in {"png", "tiff"}:
            kwargs["dpi"] = 600
        fig.savefig(OUT_DIR / f"{stem}.{ext}", **kwargs)
    plt.close(fig)


def draw_figure(values: np.ndarray, mask: np.ndarray, row_labels: list[str], col_labels: list[str], statuses: list[str]) -> None:
    fig, ax = plt.subplots(facecolor=PALETTE["bg"])
    fig.subplots_adjust(left=0.31, right=0.905, top=0.875, bottom=0.22)
    ax.set_facecolor(PALETTE["bg"])

    x_min, x_max = -0.43, 0.34
    grid = np.linspace(x_min, x_max, 480)
    y_positions = np.arange(len(col_labels))
    ridge_height = 0.24

    for idx, (label, status) in enumerate(zip(col_labels, statuses)):
        y = y_positions[idx]
        scenario_values = values[:, idx]
        finite = scenario_values[np.isfinite(scenario_values)]

        if idx % 2 == 0:
            ax.axhspan(y - 0.36, y + 0.36, color="#FBFCFC", zorder=0)

        if finite.size == 0:
            ax.text(
                0.018,
                y,
                "single-class; AUPRC undefined",
                ha="left",
                va="center",
                fontsize=5.6,
                color=PALETTE["gold"],
            )
            ax.plot([0.0, 0.0], [y - 0.18, y + 0.18], color=PALETTE["gold"], linewidth=0.8, zorder=3)
            continue

        density = _ridge_density(finite, grid)
        amp = ridge_height * density
        mean = float(np.mean(finite))
        low = float(np.min(finite))
        high = float(np.max(finite))

        if high <= 0:
            fill, edge, point = PALETTE["warn_light"], PALETTE["warn"], PALETTE["warn"]
            marker = "s"
        elif low >= 0 and high > 0:
            fill, edge, point = PALETTE["teal_light"], PALETTE["teal"], PALETTE["teal"]
            marker = "o"
        else:
            fill, edge, point = PALETTE["gold_light"], PALETTE["gold"], PALETTE["gold"]
            marker = "D"

        ax.fill_between(grid, y - amp, y + amp, color=fill, linewidth=0, alpha=0.78, zorder=2)
        ax.plot(grid, y + amp, color=edge, linewidth=0.48, alpha=0.82, zorder=3)
        ax.plot(grid, y - amp, color=edge, linewidth=0.48, alpha=0.82, zorder=3)
        ax.plot([low, high], [y, y], color=edge, linewidth=1.20, solid_capstyle="round", zorder=4)
        ax.scatter(finite, np.full_like(finite, y), s=5.8, color=edge, alpha=0.34, linewidths=0, zorder=5)
        ax.scatter(
            [mean],
            [y],
            s=18,
            marker=marker,
            facecolors=point,
            edgecolors=PALETTE["bg"],
            linewidths=0.55,
            zorder=6,
        )
        ax.text(
            x_max + 0.018,
            y,
            f"{mean:+.3f}",
            ha="left",
            va="center",
            fontsize=5.8,
            color=point,
        )

    ax.axvline(0.0, color=PALETTE["axis"], linewidth=0.76, zorder=1)
    ax.grid(axis="x", color=PALETTE["grid"], linewidth=0.42, alpha=0.58)
    ax.set_axisbelow(True)
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(len(col_labels) - 0.55, -0.55)
    ax.set_yticks(y_positions)
    ax.set_yticklabels(col_labels)
    ax.set_xticks([-0.4, -0.2, 0.0, 0.2])
    ax.tick_params(axis="y", length=0, colors=PALETTE["text"])
    ax.tick_params(axis="x", colors=PALETTE["text"], length=2.2, width=0.62)
    ax.set_xlabel(r"$\Delta$AUPRC relative to locked reference", labelpad=2.0, color=PALETTE["text"])

    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color(PALETTE["axis"])
    ax.spines["bottom"].set_linewidth(0.60)

    ax.text(
        x_min,
        -0.82,
        "Stress distribution",
        ha="left",
        va="bottom",
        fontsize=6.1,
        color=PALETTE["text"],
    )
    ax.text(
        x_max + 0.018,
        -0.82,
        "mean",
        ha="left",
        va="bottom",
        fontsize=5.6,
        color=PALETTE["text"],
    )

    save_pub(fig, "stress_matrix_heatmap_nature", 89, 44)


def main() -> None:
    set_style()
    evidence = load_json(EVIDENCE_PATH)
    values, mask, row_labels, col_labels, statuses, source_rows = extract_matrix(evidence)
    write_source_data(source_rows)
    draw_figure(values, mask, row_labels, col_labels, statuses)


if __name__ == "__main__":
    main()
