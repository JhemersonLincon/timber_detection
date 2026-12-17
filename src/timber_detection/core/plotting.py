from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes


def plot_histogram(
    ax: Axes,
    data: np.ndarray,
    title: str,
    xlabel: str,
    ylabel: str,
) -> None:
    bins = min(30, max(10, int(np.sqrt(len(data)))))
    ax.hist(data, bins=bins, color="#4C78A8", edgecolor="white", alpha=0.85)

    mean_val = float(np.mean(data))
    q1, median_val, q3 = (float(v) for v in np.percentile(data, [25, 50, 75]))

    ax.axvline(mean_val, color="#D62728", linestyle="-", linewidth=2.0, label=f"Média: {mean_val:.1f}")
    ax.axvline(median_val, color="#1F77B4", linestyle="--", linewidth=1.8, label=f"Mediana (Q2): {median_val:.1f}")
    ax.axvline(q1, color="#FF7F0E", linestyle=":", linewidth=1.6, label=f"Q1 (25%): {q1:.1f}")
    ax.axvline(q3, color="#2CA02C", linestyle=":", linewidth=1.6, label=f"Q3 (75%): {q3:.1f}")

    ax.set_title(title, fontsize=11, pad=8)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=True, fontsize=8.5)


def save_distribution_plot(
    output_path: str | Path,
    mean_diameters: list[float],
    all_diameters: list[np.ndarray],
    *,
    unit_label: str = "Imagem",
    unit_label_plural: str = "imagens",
) -> Path | None:
    if not mean_diameters or not all_diameters:
        return None

    plot_path = Path(output_path)
    mean_arr = np.asarray(mean_diameters, dtype=np.float64)
    all_arr = np.concatenate(all_diameters)

    fig_global, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=130)

    plot_histogram(
        ax=axes[0],
        data=mean_arr,
        title=f"Distribuição do Diâmetro Médio por {unit_label} (n={len(mean_arr)} {unit_label_plural})",
        xlabel=f"Diâmetro médio das toras por {unit_label.lower()} (px)",
        ylabel=f"Nº de {unit_label_plural}",
    )
    plot_histogram(
        ax=axes[1],
        data=all_arr,
        title=f"Distribuição Geral das Toras Detectadas (n={len(all_arr)} toras)",
        xlabel="Diâmetro da tora (px)",
        ylabel="Nº de toras",
    )

    fig_global.tight_layout()
    fig_global.savefig(plot_path)
    plt.close(fig_global)
    return plot_path
