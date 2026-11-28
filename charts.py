"""Модуль візуалізації продуктових метрик, декомпозиції аномалій та сегмента Power Users.

Оформлення виконано в єдиній темно-зеленій акцентній палітрі (#226E3C) та
кораловому кольорі спаду (#C84B31) у стилі дашборда з лабораторної роботи №3.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

GREEN_MAIN = "#226E3C"
GREEN_DARK = "#164A28"
GREEN_LIGHT = "#A7D7B8"
CORAL_DROP = "#C84B31"
SLATE_NEUTRAL = "#5C6B73"
SLATE_LIGHT = "#E6ECEF"
BG_WHITE = "#FFFFFF"


def _apply_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.edgecolor": "#CBD5E1",
        "axes.facecolor": BG_WHITE,
        "figure.facecolor": BG_WHITE,
        "grid.color": "#E2E8F0",
        "grid.linestyle": "--",
        "grid.alpha": 0.65,
    })


def plot_eda_distributions(payments: pd.DataFrame, profile: dict[str, Any], out_path: str | Path) -> Path:
    """Будує двопанельний графік розподілу чеків (дискретні тарифи vs поріг IQR) та типів функцій."""
    _apply_style()
    dist = profile["distributions"]["amount_usd"]
    fence = dist["upper_fence"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.2), gridspec_kw={"width_ratios": [1.35, 1.0]})

    bins = np.linspace(4.8, 20.4, 34)
    ax1.hist(payments["amount_usd"], bins=bins, color=GREEN_MAIN, edgecolor="white", alpha=0.9)
    ax1.axvline(fence, color=CORAL_DROP, linestyle="--", linewidth=1.8, label=f"Поріг 1.5×IQR = {fence:.2f} USD")
    ax1.annotate(
        "Базовий тариф ~5.99$\n(67.1% усіх транзакцій)",
        xy=(6.05, 7500),
        xytext=(7.8, 6900),
        arrowprops={"arrowstyle": "->", "color": GREEN_DARK, "lw": 1.2},
        fontsize=9,
        fontweight="bold",
        color=GREEN_DARK,
    )
    ax1.annotate(
        "Преміум-тариф ~19.99$\n(позначений IQR: 22.6% рядків)",
        xy=(19.8, 1250),
        xytext=(12.2, 3400),
        arrowprops={"arrowstyle": "->", "color": CORAL_DROP, "lw": 1.2},
        fontsize=9,
        fontweight="bold",
        color=CORAL_DROP,
    )
    ax1.set_title("Розподіл сум платежів та межа правила 1.5×IQR")
    ax1.set_xlabel("Сума транзакції (amount_usd), USD")
    ax1.set_ylabel("Кількість платежів")
    ax1.grid(axis="y")
    ax1.legend(loc="upper right", frameon=True, facecolor="white")
    ax1.spines[["top", "right"]].set_visible(False)

    feat_grp = (
        payments.groupby("feature_type_id")
        .agg(tx_count=("amount_usd", "count"), mean_usd=("amount_usd", "mean"), rev_usd=("amount_usd", "sum"))
        .reset_index()
    )
    labels = [f"Функція #{int(r.feature_type_id)}" for _, r in feat_grp.iterrows()]
    shares = feat_grp["rev_usd"] / feat_grp["rev_usd"].sum() * 100.0
    bars = ax2.bar(labels, feat_grp["rev_usd"], color=[GREEN_MAIN, SLATE_NEUTRAL], width=0.52)
    for bar, (_, row), sh in zip(bars, feat_grp.iterrows(), shares):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1400,
            f"{row['rev_usd']:,.0f} USD ({sh:.1f}%)\nсер. чек {row['mean_usd']:.2f}$ | n={int(row['tx_count']):,}",
            ha="center",
            va="bottom",
            fontsize=8.8,
        )
    ax2.set_ylim(0, feat_grp["rev_usd"].max() * 1.24)
    ax2.set_title("Виручка та середній чек за типами функцій")
    ax2.set_ylabel("Сумарна виручка (увесь набір), USD")
    ax2.grid(axis="y")
    ax2.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=180)
    plt.close(fig)
    return target


def plot_daily_revenue_windows(
    payments: pd.DataFrame,
    base_period: tuple[str, str],
    target_period: tuple[str, str],
    out_path: str | Path,
) -> Path:
    """Будує щоденну динаміку виручки за 05.04–10.05 із виділенням порівнюваних Пн–Пт інтервалів."""
    _apply_style()
    w = payments[(payments["pay_dt"] >= "2024-04-05") & (payments["pay_dt"] < "2024-05-11")].copy()
    daily = (
        w.assign(day=w["pay_dt"].dt.floor("D"))
        .groupby("day", as_index=False)["amount_cents"]
        .sum()
    )
    daily["rev_usd"] = daily["amount_cents"] / 100.0
    daily["ma7"] = daily["rev_usd"].rolling(7, min_periods=3).mean()

    fig, ax = plt.subplots(figsize=(11.5, 4.0))
    ax.axvspan(
        pd.Timestamp(base_period[0]),
        pd.Timestamp(base_period[1]) + pd.Timedelta(hours=12),
        color=GREEN_LIGHT,
        alpha=0.35,
        label=f"База Пн–Пт ({base_period[0]}..{base_period[1]}): 19 425.64$",
    )
    ax.axvspan(
        pd.Timestamp(target_period[0]),
        pd.Timestamp(target_period[1]) + pd.Timedelta(hours=12),
        color="#FADBD8",
        alpha=0.50,
        label=f"Цільовий Пн–Пт ({target_period[0]}..{target_period[1]}): 17 991.01$ (-7.39%)",
    )
    ax.plot(daily["day"], daily["rev_usd"], marker="o", markersize=4.5, linewidth=2.0, color=GREEN_MAIN, label="Денна виручка, USD")
    ax.plot(daily["day"], daily["ma7"], linestyle="--", linewidth=1.6, color=SLATE_NEUTRAL, label="Ковзне середнє (7 діб)")

    import matplotlib.dates as mdates

    peak_row = daily.loc[daily["rev_usd"].idxmax()]
    ax.set_ylim(250, 5450)
    ax.annotate(
        f"Пік: {peak_row['day'].strftime('%d.%m')} ({peak_row['rev_usd']:,.0f}$)",
        xy=(peak_row["day"], peak_row["rev_usd"]),
        xytext=(peak_row["day"] - pd.Timedelta(days=6), 4950),
        arrowprops={"arrowstyle": "->", "color": GREEN_DARK, "lw": 1.3},
        fontsize=9.2,
        fontweight="bold",
        color=GREEN_DARK,
    )

    ax.xaxis.set_major_locator(mdates.DayLocator(interval=4))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m"))
    ax.set_title("Щоденна виручка продукту (05.04–10.05.2024) та вікна декомпозиції спаду", pad=10)
    ax.set_xlabel("Дата у 2024 році (неповну добу 11.05 виключено з базового порівняння)")
    ax.set_ylabel("Виручка за добу, USD")
    ax.grid(True)
    ax.legend(loc="upper left", fontsize=8.8, frameon=True, facecolor="white")
    ax.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=180)
    plt.close(fig)
    return target


def plot_anomaly_four_slices(shift: dict[str, Any], out_path: str | Path) -> Path:
    """Будує 4-панельну діаграму внесків сегментів у зміну виручки (-1 434.63 USD)."""
    _apply_style()
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 7.0))

    configs = [
        (axes[0, 0], "app", "A. Внесок платформ (app)", 4, False),
        (axes[0, 1], "payer_type", "B. Первинні vs повторні покупки", 2, False),
        (axes[1, 0], "feature_type_id", "C. Внесок платних функцій", 2, False),
        (axes[1, 1], "country_code", "D. Топ-6 країн за абсолютною зміною", 6, True),
    ]

    friendly_payer = {
        "first_payment": "Перша покупка",
        "repeat_payment": "Повторна покупка",
    }
    short_country = {
        "United Kingdom of Great Britain and Northern Ireland": "United Kingdom",
        "United States of America": "United States",
        "Dominican Republic": "Dominican Rep.",
    }

    for ax, dim, title, top_n, show_country in configs:
        sub = shift["slices"][dim].head(top_n).iloc[::-1].copy()
        if show_country and "country_name" in sub.columns:
            y_labels = [
                f"{r['segment']} ({short_country.get(str(r['country_name']), str(r['country_name']))})"
                for _, r in sub.iterrows()
            ]
        elif dim == "payer_type":
            y_labels = [friendly_payer.get(str(x), str(x)) for x in sub["segment"]]
        elif dim == "feature_type_id":
            y_labels = [f"Функція #{x}" for x in sub["segment"]]
        else:
            y_labels = sub["segment"].astype(str).tolist()

        vals = sub["delta"].to_numpy(dtype=float)
        colors = [CORAL_DROP if v < 0 else GREEN_MAIN for v in vals]
        bars = ax.barh(y_labels, vals, color=colors, height=0.56)
        ax.axvline(0, color="#334155", linewidth=1.0)
        span = max(abs(vals.min()), abs(vals.max()), 1.0)
        left_pad = vals.min() - span * 0.44 if vals.min() < 0 else -span * 0.12
        right_pad = vals.max() + span * 0.44 if vals.max() > 0 else span * 0.18
        ax.set_xlim(left_pad, right_pad)

        for bar, val in zip(bars, vals):
            offset = -span * 0.03 if val < 0 else span * 0.03
            align = "right" if val < 0 else "left"
            ax.text(
                val + offset,
                bar.get_y() + bar.get_height() / 2,
                f"{val:+.2f}$",
                va="center",
                ha=align,
                fontsize=8.8,
                fontweight="bold",
                color="#1E293B",
            )
        ax.set_title(title, fontsize=11.0)
        ax.set_xlabel("Абсолютна зміна виручки (delta), USD")
        ax.grid(axis="x")
        ax.spines[["top", "right"]].set_visible(False)

    fig.suptitle(
        "Декомпозиція зміни виручки (-1 434.63 USD / -7.39%) за чотирма перетинними розрізами",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=180)
    plt.close(fig)
    return target


def plot_power_users_and_channels(power_stats: dict[str, Any], out_path: str | Path) -> Path:
    """Візуалізує концентрацію доходу в Power Users та монетизаційну ефективність платформ."""
    _apply_style()
    tiers = power_stats["tiers_table"]
    channels = power_stats["channel_table"]
    channels = channels[channels["paying_users"] > 0].copy()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.3))

    tier_names = ["1 покупка\n(разові)", "2 покупки\n(повторні)", "3+ покупок\n(Power Payers)"]
    x = np.arange(len(tiers))
    width = 0.36
    b1 = ax1.bar(x - width / 2, tiers["payers_share_pct"], width, label="Частка платників, %", color=SLATE_NEUTRAL)
    b2 = ax1.bar(x + width / 2, tiers["revenue_share_pct"], width, label="Частка виручки, %", color=GREEN_MAIN)

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.1, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.6)

    ax1.set_xticks(x)
    ax1.set_xticklabels(tier_names)
    ax1.set_ylim(0, 76)
    ax1.set_ylabel("Частка у вибірці 05.04–10.05, %")
    ax1.set_title("Концентрація виручки у повторних та Power Users")
    ax1.legend(loc="upper right", frameon=True, facecolor="white")
    ax1.grid(axis="y")
    ax1.spines[["top", "right"]].set_visible(False)

    y_pos = np.arange(len(channels))
    bars_ch = ax2.barh(
        channels["app"][::-1],
        channels["arppu_usd"][::-1],
        color=[SLATE_NEUTRAL, SLATE_NEUTRAL, SLATE_NEUTRAL, GREEN_MAIN][-len(channels):],
        height=0.55,
    )
    for bar, (_, row) in zip(bars_ch, channels[::-1].iterrows()):
        ax2.text(
            bar.get_width() + 0.35,
            bar.get_y() + bar.get_height() / 2,
            f"{row['arppu_usd']:.2f}$ ARPPU | C1={row['payer_share_of_reg_pct']:.2f}%",
            va="center",
            fontsize=8.7,
        )
    ax2.set_xlim(0, channels["arppu_usd"].max() * 1.48)
    ax2.set_xlabel("Дохід на одного платника (ARPPU), USD")
    ax2.set_title("Ефективність монетизації за платформами")
    ax2.grid(axis="x")
    ax2.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=180)
    plt.close(fig)
    return target


def plot_architecture_diagram(out_path: str | Path) -> Path:
    """Генерує схему двоконтурної архітектури аналітичного AI-асистента."""
    _apply_style()
    fig, ax = plt.subplots(figsize=(11.5, 4.1))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 42)
    ax.axis("off")

    def _box(x: float, y: float, w: float, h: float, title: str, sub: str, edge: str, fill: str) -> None:
        rect = patches.FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.6,rounding_size=1.4",
            linewidth=1.6,
            edgecolor=edge,
            facecolor=fill,
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h * 0.65, title, ha="center", va="center", fontsize=9.5, fontweight="bold", color="#0F172A")
        ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center", fontsize=8.0, color="#334155")

    def _arrow(x1: float, y1: float, x2: float, y2: float) -> None:
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops={"arrowstyle": "-|>", "lw": 1.6, "color": GREEN_DARK})

    ax.text(50, 39.5, "Двоконтурна архітектура AI-асистента з програмним захистом від галюцинацій", ha="center", fontsize=11.5, fontweight="bold", color=GREEN_DARK)

    # Контур 1: Аналітичні функції
    _box(2, 23, 16, 11, "1. CSV Дані ЛР №3", "registrations (202k)\npayments (11.3k), NA=Namibia", SLATE_NEUTRAL, SLATE_LIGHT)
    _arrow(18.8, 28.5, 22.2, 28.5)
    _box(22.5, 23, 18, 11, "2. Ядро Pandas", "Точні центи, когорти,\nреєстр фактів M01..Mxx", GREEN_MAIN, "#ECFDF5")
    _arrow(41.3, 28.5, 44.7, 28.5)
    _box(45, 23, 18, 11, "3. Ollama LLM API", "Gemma 3 4B | temp=0.1\nJSON Schema (без user_id)", GREEN_MAIN, "#ECFDF5")
    _arrow(63.8, 28.5, 67.2, 28.5)
    _box(67.5, 23, 16, 11, "4. Guardrail Python", "Перевірка чисел і Mxx\n+1 авто-виправлення", CORAL_DROP, "#FEF2F2")
    _arrow(84.3, 28.5, 87.2, 28.5)
    _box(87.5, 23, 10.5, 11, "5. Аудит", "Критична оцінка\nаналітика", SLATE_NEUTRAL, SLATE_LIGHT)

    # Контур 2: Natural Language to SQL
    _box(2, 5, 22, 11, "Запит природною мовою", "«Покажи топ-8 країн\nза виручкою та чеком»", SLATE_NEUTRAL, SLATE_LIGHT)
    _arrow(24.8, 10.5, 29.2, 10.5)
    _box(29.5, 5, 21, 11, "NL-to-SQL Генератор", "Gemma 3 4B -> JSON\n{sql_query, explanation}", GREEN_MAIN, "#ECFDF5")
    _arrow(51.3, 10.5, 55.7, 10.5)
    _box(56, 5, 21, 11, "SQL Безпека & SQLite", "Блок DDL/DML + ';' +\nPRAGMA query_only=ON", CORAL_DROP, "#FEF2F2")
    _arrow(77.8, 10.5, 81.7, 10.5)
    _box(82, 5, 16, 11, "Видимий SQL + DF", "Прозорий код запиту\nта таблиця результату", GREEN_MAIN, "#ECFDF5")

    fig.tight_layout()
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=180)
    plt.close(fig)
    return target


def generate_all_charts(data_dir: str | Path, out_dir: str | Path) -> list[Path]:
    from metrics_engine import (
        analyze_power_users_and_channels,
        build_eda_profile,
        decompose_metric_shift,
        load_product_dataset,
        read_table_csv,
    )

    out = Path(out_dir)
    ds = load_product_dataset(data_dir)
    raw_pay = read_table_csv(Path(data_dir) / "payments.csv")
    eda_prof = build_eda_profile(raw_pay)
    shift = decompose_metric_shift(ds.payments, ("2024-04-29", "2024-05-03"), ("2024-05-06", "2024-05-10"))
    p_stats = analyze_power_users_and_channels(ds.payments, ds.users)

    return [
        plot_architecture_diagram(out / "architecture_pipeline.png"),
        plot_eda_distributions(ds.payments, eda_prof, out / "eda_tariff_distribution.png"),
        plot_daily_revenue_windows(ds.payments, ("2024-04-29", "2024-05-03"), ("2024-05-06", "2024-05-10"), out / "daily_revenue_and_periods.png"),
        plot_anomaly_four_slices(shift, out / "anomaly_4way_decomposition.png"),
        plot_power_users_and_channels(p_stats, out / "power_users_pareto.png"),
    ]


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    saved = generate_all_charts(root / "data", root / "results")
    for p in saved:
        print("Збережено графік:", p)
