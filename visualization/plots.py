import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import json
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np


def save_loss_curve(history: dict, save_path: str, model_type: str):
    train_loss = history.get("train_loss", [])
    val_loss = history.get("val_loss", [])

    if not train_loss:
        raise ValueError("Train loss kosong, Tidak bisa membuat kurva loss")

    trained_epochs = len(train_loss)
    epoch_axis = list(range(1, trained_epochs + 1))

    marker_size = max(1.5, 5.0 - trained_epochs * 0.008)

    fig, ax = plt.subplots(figsize=(12, 6))

    ax.plot(
        epoch_axis, train_loss,
        color="#1565C0", linewidth=1.5,
        marker="o", markersize=marker_size, markerfacecolor="#1565C0",
        label="Train Loss",
        zorder=3,
    )

    if val_loss:
        ax.plot(
            epoch_axis, val_loss,
            color="#E53935", linewidth=1.5,
            marker="o", markersize=marker_size, markerfacecolor="#E53935",
            label="Validation Loss",
            zorder=3,
        )

    if val_loss:
        best_epoch = val_loss.index(min(val_loss)) + 1
        best_val   = min(val_loss)
        ax.scatter(
            [best_epoch], [best_val],
            color="#FFB300", s=60, zorder=5,
            label=f"Best Val Loss (epoch {best_epoch}: {best_val:.6f})",
        )
    else:
        best_epoch = train_loss.index(min(train_loss)) + 1
        best_val   = min(train_loss)
        ax.scatter(
            [best_epoch], [best_val],
            color="#FFB300", s=60, zorder=5,
            label=f"Best Train Loss (epoch {best_epoch}: {best_val:.6f})",
        )

    ax.axvline(
        x=trained_epochs, color="gray", linestyle=":", linewidth=1.2,
        label=f"Early stop (epoch {trained_epochs})",
    )

    ax.set_title(
        f"Training vs Validation Loss — {model_type.upper()} ({trained_epochs} epoch)",
        fontsize=14, fontweight="bold",
    )
    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel("MSE Loss", fontsize=12)
    ax.set_xlim(1, trained_epochs)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()

    print(f"Loss curve disimpan ke: {save_path} (epoch aktual: {trained_epochs})")

def save_prediction_scatter(y_actual, y_predicted, save_path: str, model_type: str, label: str):
    """Plot scatter prediksi vs aktual dengan zona toleransi dan statistik."""
    actual_vals = list(y_actual)
    pred_vals   = list(y_predicted)

    mean_actual = sum(actual_vals) / len(actual_vals)
    ss_tot = sum((a - mean_actual) ** 2 for a in actual_vals)
    ss_res = sum((a - p) ** 2 for a, p in zip(actual_vals, pred_vals))
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0

    within_20pct = sum(
        1 for a, p in zip(actual_vals, pred_vals)
        if a != 0 and abs(p - a) / abs(a) <= 0.20
    )
    pct_within = within_20pct / len(actual_vals) * 100

    all_vals = actual_vals + pred_vals
    min_val  = min(all_vals)
    max_val  = max(all_vals)
    margin   = (max_val - min_val) * 0.05
    lo = min_val - margin
    hi = max_val + margin

    fig, ax = plt.subplots(figsize=(9, 8))

    ref = [lo, hi]
    ax.fill_between(
        ref,
        [v * 0.80 for v in ref],
        [v * 1.20 for v in ref],
        alpha=0.12,
        color="#2196F3",
        label="Toleransi ±20%",
    )

    colors = [
        "#4CAF50" if abs(a) > 0 and abs(p - a) / abs(a) <= 0.20 else "#F44336"
        for a, p in zip(actual_vals, pred_vals)
    ]
    ax.scatter(actual_vals, pred_vals, c=colors, alpha=0.75, s=35, zorder=3)

    ax.plot([lo, hi], [lo, hi], "k--", linewidth=1.5, label="Ideal (y = x)", zorder=4)

    ax.scatter([], [], c="#4CAF50", s=35, label=f"Dalam toleransi ({within_20pct}/{len(actual_vals)} titik)")
    ax.scatter([], [], c="#F44336", s=35, label="Di luar toleransi")

    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel(f"Aktual ({label})", fontsize=12)
    ax.set_ylabel(f"Prediksi ({label})", fontsize=12)
    ax.set_title(f"Prediksi vs Aktual — {model_type.upper()}", fontsize=14, fontweight="bold")
    ax.legend(fontsize=9, loc="upper left")
    ax.grid(True, alpha=0.3)

    stats_text = f"R² = {r2:.4f}\nDalam ±20%: {pct_within:.1f}%"
    ax.text(
        0.98, 0.05, stats_text,
        transform=ax.transAxes,
        fontsize=10,
        verticalalignment="bottom",
        horizontalalignment="right",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="white", alpha=0.8, edgecolor="gray"),
    )

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Scatter plot disimpan ke: {save_path}")

def plot_error_distribution(
    y_true: list[float],
    y_pred: list[float],
    mae_value: float,
    save_path: str | None = None,
    show: bool = True,
) -> None:
    """
    Membuat visualisasi distribusi error prediksi Neural Network.
    """
    import numpy as np
    import matplotlib.pyplot as plt

    y_t = np.array(y_true)
    y_p = np.array(y_pred)
    errors = y_p - y_t

    n = len(errors)
    if n == 0:
        return

    errors_scaled = errors
    mae_scaled = mae_value

    mean_e = np.mean(errors_scaled)
    median_e = np.median(errors_scaled)
    std_e = np.std(errors_scaled)
    min_e = np.min(errors_scaled)
    max_e = np.max(errors_scaled)
    range_e = max_e - min_e

    fig, ax1 = plt.subplots(figsize=(12, 6))

    ax1.hist(errors_scaled, bins=30, color='skyblue', edgecolor='black', alpha=0.7)

    ticks = np.linspace(min_e, max_e, 10)
    ax1.set_xticks(ticks)
    ax1.set_xticklabels([f"{v:+.1f}" for v in ticks])

    ax1.set_xlabel("Error (hari) [Prediksi - Aktual]", fontsize=12)
    ax1.set_ylabel("Frekuensi", fontsize=12)
    ax1.set_title("Distribusi Error Prediksi", fontsize=14, fontweight='bold')

    ax1.axvspan(-mae_scaled, mae_scaled, color='lightgreen', alpha=0.3, label='±MAE zone')

    offset = max(range_e * 0.005, 1e-5)
    mean_offset = 0.0
    median_offset = 0.0

    if abs(mean_e - 0.0) <= offset * 2:
        mean_offset = offset

    if abs(median_e - 0.0) <= offset * 2 or abs(median_e - mean_e) <= offset * 2:
        median_offset = -offset

    ax1.axvline(0, color='black', linestyle='-', linewidth=2, label='Zero Error')
    ax1.axvline(mean_e + mean_offset, color='orange', linestyle='--', linewidth=2, label='Mean')
    ax1.axvline(median_e + median_offset, color='yellow', linestyle=':', linewidth=2, label='Median')

    ax1.legend(loc='upper left', fontsize=10)

    stats_text = (
        f"n = {n} data\n"
        f"Mean = {mean_e:+.1f} hari\n"
        f"Median = {median_e:+.1f} hari\n"
        f"Std Dev = {std_e:.1f} hari\n"
        f"Range: [{min_e:+.1f}, {max_e:+.1f}] hari"
    )
    props = dict(boxstyle='round,pad=0.5', facecolor='white', alpha=0.8, edgecolor='gray')
    ax1.text(0.95, 0.95, stats_text, transform=ax1.transAxes, fontsize=10,
             verticalalignment='top', horizontalalignment='right', bbox=props)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"Error distribution disimpan ke: {save_path}")

    if show:
        plt.show()
    else:
        plt.close(fig)


def save_feature_importance_bar(
    importance: list[dict],
    save_path: str,
    model_type: str,
    top_n: int = 10,
):
    """Plot top-N feature importance sebagai horizontal bar chart."""
    top = importance[:top_n]
    features = [item["feature"] for item in top][::-1]
    values = [item["relative_importance_pct"] for item in top][::-1]

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(features, values, color="#4C72B0", alpha=0.85)

    for bar, value in zip(bars, values):
        ax.text(
            bar.get_width(),
            bar.get_y() + bar.get_height() / 2,
            f" {value:.2f}%",
            va="center",
            fontsize=9,
        )

    ax.set_xlabel("Relative Importance (%)", fontsize=12)
    ax.set_ylabel("Fitur", fontsize=12)
    ax.set_title(
        f"Top {top_n} Feature Importance — {model_type.upper()}",
        fontsize=14,
        fontweight="bold",
    )
    ax.grid(True, axis="x", alpha=0.3)
    ax.margins(x=0.15)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Feature importance chart disimpan ke: {save_path}")


def save_fold_metrics_boxplot(
    cv_folds: dict | list,
    save_path: str,
    model_type: str = "",
    metric: str = "precision",
    metric_label: str = "Precision Macro (%)",
    title: str | None = None,
    xlabel: str = "Experimental Scenario",
    scale: float = 1.0,          # mis. 100 jika nilai metrik masih 0-1 dan ingin tampil dalam %
    figsize: tuple = (12, 6),
    box_color: str = "#2F5F8F",
    median_color: str = "#E8672A",
    point_color: str = "#5B7DB1",
    jitter: float = 0.04,
    seed: int = 42,
    legend_loc: str = "lower right",
    dpi: int = 150,
):
    """
    Boxplot sebaran nilai metrik per fold untuk beberapa skenario eksperimen.

    cv_folds dapat berupa:
      - dict  : {"A-E-I": [fold_dict atau angka, ...], "A-E-J": [...], ...}
      - list  : list fold_dict / angka untuk satu skenario (ditampilkan sebagai satu kotak,
                label sumbu-x diambil dari model_type)

    Setiap fold_dict diambil nilainya lewat fold[metric].
    """
    rng = np.random.default_rng(seed)

    # --- Normalisasi input menjadi {nama_skenario: array nilai} ---
    if isinstance(cv_folds, list):
        cv_folds = {(model_type.upper() or "Model"): cv_folds}

    data = {}
    for name, folds in cv_folds.items():
        vals = [f[metric] if isinstance(f, dict) else f for f in folds]
        vals = np.array(vals, dtype=float) * scale
        vals = vals[np.isfinite(vals)]
        if len(vals) > 0:
            data[name] = vals

    if not data:
        print("Tidak ada data valid untuk digambar.")
        return

    names = list(data.keys())
    values = [data[n] for n in names]
    positions = np.arange(1, len(names) + 1)

    fig, ax = plt.subplots(figsize=figsize)

    bp = ax.boxplot(
        values,
        positions=positions,
        widths=0.5,
        patch_artist=True,
        showfliers=False,
        boxprops=dict(facecolor="white", edgecolor=box_color, linewidth=1.3),
        whiskerprops=dict(color=box_color, linewidth=1.3),
        capprops=dict(color=box_color, linewidth=1.3),
        medianprops=dict(color=median_color, linewidth=2),
    )

    # Titik nilai tiap fold (dengan jitter horizontal kecil)
    for pos, vals in zip(positions, values):
        x = pos + rng.uniform(-jitter, jitter, size=len(vals))
        ax.scatter(x, vals, color=point_color, s=28, alpha=0.9,
                   edgecolor="none", zorder=3)

    # Styling sumbu
    ax.set_xticks(positions)
    ax.set_xticklabels(names, fontsize=9)
    ax.set_xlabel(xlabel, fontsize=11, fontweight="bold")
    ax.set_ylabel(metric_label, fontsize=11, fontweight="bold")
    ax.set_title(
        title or f"{metric_label.split('(')[0].strip()} Distribution of Each Experimental Scenario",
        fontsize=13, fontweight="bold", pad=14,
    )
    ax.grid(True, axis="y", alpha=0.25, linestyle="-")
    ax.set_axisbelow(True)

    # Legenda
    handles = [
        Patch(facecolor="white", edgecolor=box_color, label="IQR (Box)"),
        Line2D([0], [0], color=median_color, lw=2, label="Median"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=point_color,
               markersize=7, label="Fold Value"),
    ]
    ax.legend(handles=handles, loc=legend_loc, fontsize=8, frameon=True) # type: ignore

    fig.tight_layout()
    fig.savefig(save_path, dpi=dpi)
    plt.close(fig)
    print(f"Boxplot metrik per fold disimpan ke: {save_path}")


def save_fold_metrics_barchart(
    cv_folds: list,
    save_path: str,
    model_type: str = "",
    metric: str = "mae",
    metric_label: str = "MAE (hari)",
    title: str | None = None,
    figsize: tuple = (10, 6),
    dpi: int = 150,
):
    """
    Bar chart nilai metrik per fold dengan garis rata-rata.
    
    Args:
        cv_folds: List of fold dicts dengan field metric
        save_path: Path output PNG
        model_type: Label model (mis. "900 VA - S1")
        metric: Key metrik di fold dict
        metric_label: Label sumbu Y
        title: Judul grafik
    """
    fold_numbers = [f["fold"] for f in cv_folds]
    values = [f[metric] for f in cv_folds]
    
    mean_val = np.mean(values)
    std_val = np.std(values, ddof=1) if len(values) > 1 else 0
    
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
    
    fig, ax = plt.subplots(figsize=figsize)
    
    bars = ax.bar(
        fold_numbers, 
        values, 
        color=[colors[i % len(colors)] for i in range(len(values))],
        alpha=0.8,
        edgecolor='black',
        linewidth=1.2,
    )
    
    # Annotate nilai di atas bar
    for bar, val in zip(bars, values):
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2., 
            height,
            f'{val:.4f}',
            ha='center', 
            va='bottom',
            fontsize=9,
            fontweight='bold',
        )
    
    ax.set_xlabel('Fold', fontsize=12, fontweight='bold')
    ax.set_ylabel(metric_label, fontsize=12, fontweight='bold')
    ax.set_title(
        title or f"{metric_label} per Fold — {model_type}",
        fontsize=14,
        fontweight='bold',
    )
    ax.set_xticks(fold_numbers)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=dpi)
    plt.close()
    print(f"Bar chart metrik per fold disimpan ke: {save_path}")


def save_metrics_json(metrics: dict, save_path: str):
    """Simpan metrik evaluasi ke JSON."""
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4, ensure_ascii=False)
    print(f"Metrics JSON disimpan ke: {save_path}")
