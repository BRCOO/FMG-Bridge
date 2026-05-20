from __future__ import annotations

import csv
import json
from pathlib import Path as FilePath

import matplotlib as mpl
import matplotlib.pyplot as plt


ROOT = FilePath(__file__).resolve().parents[1]
EVIDENCE_PATH = ROOT / "artifacts" / "results" / "mimic_iv" / "icde_baseline_evidence.json"
OUT_DIR = ROOT / "paper" / "ieee_conference_template" / "figures"
SOURCE_DIR = OUT_DIR / "source_data"

MM = 1 / 25.4

COLORS = {
    "bg": "#FFFFFF",
    "text": "#000000",
    "muted": "#202020",
    "soft": "#666666",
    "axis": "#000000",
    "grid": "#E2E7E5",
    "runtime": "#0F766E",
    "runtime_light": "#DCEFEB",
    "memory": "#4C648C",
    "memory_light": "#E4E9F2",
    "accent": "#9E4F56",
}

SHORT_LABELS = {
    "gbdt_stats": "GBDT-Stats",
    "lr_stats": "LR-Stats",
    "strats_seq": "STraTS-sup.",
    "adacare_seq": "AdaCare",
    "grud_lite": "GRU-D",
    "retain_seq": "RETAIN",
    "mtan_seq": "mTAN",
}


def set_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "svg.fonttype": "none",
            "font.size": 5.6,
            "axes.labelsize": 5.7,
            "axes.titlesize": 6.0,
            "xtick.labelsize": 5.0,
            "ytick.labelsize": 5.2,
            "axes.linewidth": 0.55,
            "savefig.dpi": 600,
            "figure.dpi": 170,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def load_json(path: FilePath) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_source_data(rows: list[dict], summary: dict) -> None:
    SOURCE_DIR.mkdir(parents=True, exist_ok=True)
    with (SOURCE_DIR / "efficiency_figure.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "method_id",
                "method",
                "runtime_seconds",
                "peak_memory_mb",
                "total_fit_time_s",
                "n_episodes",
                "scaling_n50_time_s",
                "scaling_n100_time_s",
                "short_window_time_s",
                "short_window_runtime_ratio",
                "short_window_mean_auprc",
            ],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    **row,
                    "total_fit_time_s": summary["total_fit_time_s"],
                    "n_episodes": summary["n_episodes"],
                    "scaling_n50_time_s": summary["scaling_n50_time_s"],
                    "scaling_n100_time_s": summary["scaling_n100_time_s"],
                    "short_window_time_s": summary["short_window_time_s"],
                    "short_window_runtime_ratio": summary["short_window_runtime_ratio"],
                    "short_window_mean_auprc": summary["short_window_mean_auprc"],
                }
            )


def extract_rows(evidence: dict) -> tuple[list[dict], dict]:
    eff = evidence["efficiency"]
    per_model = eff["per_baseline"]
    order = sorted(per_model.keys(), key=lambda key: per_model[key]["runtime_seconds"], reverse=True)
    rows = []
    for method_id in order:
        payload = per_model[method_id]
        rows.append(
            {
                "method_id": method_id,
                "method": SHORT_LABELS[method_id],
                "runtime_seconds": float(payload["runtime_seconds"]),
                "peak_memory_mb": float(payload["peak_memory_mb"]),
            }
        )

    n50 = float(eff["scaling"]["N=50"]["total_fit_time_s"])
    n100 = float(eff["scaling"]["N=100"]["total_fit_time_s"])
    short = float(eff["window_sensitivity"]["short"]["fit_time_s"])
    summary = {
        "total_fit_time_s": float(eff["total_fit_time_s"]),
        "n_episodes": int(eff["n_episodes"]),
        "scaling_n50_time_s": n50,
        "scaling_n100_time_s": n100,
        "short_window_time_s": short,
        "short_window_runtime_ratio": short / n100,
        "short_window_mean_auprc": float(eff["window_sensitivity"]["short"]["mean_auprc"]),
    }
    return rows, summary


def save_pub(fig: plt.Figure, stem: str, width_mm: float, height_mm: float) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.set_size_inches(width_mm * MM, height_mm * MM)
    for ext in ["svg", "pdf", "png", "tiff"]:
        kwargs = {"bbox_inches": "tight", "facecolor": COLORS["bg"]}
        if ext in {"png", "tiff"}:
            kwargs["dpi"] = 600
        fig.savefig(OUT_DIR / f"{stem}.{ext}", **kwargs)
    plt.close(fig)


def draw_figure(rows: list[dict], summary: dict) -> None:
    ordered = sorted(rows, key=lambda row: row["runtime_seconds"], reverse=True)
    labels = [row["method"] for row in ordered]
    runtime = [row["runtime_seconds"] for row in ordered]
    memory = [row["peak_memory_mb"] for row in ordered]
    y = list(range(len(ordered)))

    fig = plt.figure(facecolor=COLORS["bg"])
    ax_rt = fig.add_axes([0.22, 0.24, 0.34, 0.58])
    ax_mem = fig.add_axes([0.64, 0.24, 0.28, 0.58], sharey=ax_rt)

    for ax in (ax_rt, ax_mem):
        ax.set_facecolor(COLORS["bg"])
        ax.set_ylim(len(ordered) - 0.5, -0.5)
        ax.grid(axis="x", color=COLORS["grid"], linewidth=0.50, alpha=0.58, zorder=0)
        ax.tick_params(axis="both", colors=COLORS["text"], length=2.0, width=0.55, pad=2)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_color(COLORS["axis"])
        ax.spines["bottom"].set_linewidth(0.55)
        for yi in y:
            if yi % 2 == 0:
                ax.axhspan(yi - 0.32, yi + 0.32, color="#FBFCFC", zorder=0)

    ax_rt.set_yticks(y)
    ax_rt.set_yticklabels(labels, color=COLORS["text"])
    ax_rt.tick_params(axis="y", length=0, pad=3)
    ax_mem.tick_params(axis="y", labelleft=False, length=0)

    ax_rt.set_xlim(0.0, 0.50)
    ax_rt.set_xticks([0.0, 0.25, 0.50])
    ax_rt.set_xticklabels(["0", "0.25", "0.50"])
    ax_rt.set_xlabel("Fit time (s)", labelpad=2)
    ax_rt.axvline(0.50, color=COLORS["accent"], linewidth=0.62, linestyle=(0, (2, 2)), zorder=1)

    ax_mem.set_xlim(0.60, 1.22)
    ax_mem.set_xticks([0.60, 0.90, 1.20])
    ax_mem.set_xticklabels(["0.6", "0.9", "1.2"])
    ax_mem.set_xlabel("Peak memory (MB)", labelpad=2)
    ax_mem.axvline(1.20, color=COLORS["accent"], linewidth=0.62, linestyle=(0, (2, 2)), zorder=1)

    for yi, rt, mem in zip(y, runtime, memory):
        ax_rt.hlines(yi, 0.0, rt, color=COLORS["runtime_light"], linewidth=1.30, zorder=2)
        ax_rt.scatter(rt, yi, s=17, facecolor=COLORS["runtime"], edgecolor="white", linewidth=0.35, zorder=3)
        ax_mem.hlines(yi, 0.60, mem, color=COLORS["memory_light"], linewidth=1.25, zorder=2)
        ax_mem.scatter(mem, yi, s=17, facecolor="white", edgecolor=COLORS["memory"], linewidth=0.85, zorder=3)

    fig.text(0.22, 0.89, "Protocol cost", ha="left", va="center", fontsize=5.9, color=COLORS["text"])
    fig.text(
        0.92,
        0.89,
        f"{summary['total_fit_time_s']:.3f}s total; "
        f"{summary['scaling_n100_time_s'] / summary['scaling_n50_time_s']:.2f}x scaling; "
        f"{summary['short_window_runtime_ratio']:.2f}x window",
        ha="right",
        va="center",
        fontsize=5.0,
        color=COLORS["soft"],
    )
    fig.add_artist(plt.Line2D([0.22, 0.92], [0.865, 0.865], transform=fig.transFigure, color=COLORS["axis"], linewidth=0.55))
    save_pub(fig, "efficiency_editorial_nature", 89, 37)


def main() -> None:
    set_style()
    evidence = load_json(EVIDENCE_PATH)
    rows, summary = extract_rows(evidence)
    write_source_data(rows, summary)
    draw_figure(rows, summary)


if __name__ == "__main__":
    main()
