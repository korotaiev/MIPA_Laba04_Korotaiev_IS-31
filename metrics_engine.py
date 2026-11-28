"""Детерміноване обчислювальне ядро аналітичного асистента.

Усі числові агрегати, перевірки якості даних, когортні розрізи, сегментація
Power Users та виконання перевірених SELECT-запитів виконуються виключно
засобами Python (Pandas / NumPy / SQLite) без участі мовної моделі.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json
import math
import re
import sqlite3
from typing import Any

import numpy as np
import pandas as pd


FORBIDDEN_SQL_PATTERN = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|TRUNCATE|ATTACH|DETACH|PRAGMA|VACUUM|REINDEX)\b",
    flags=re.IGNORECASE,
)


@dataclass
class ProductDataset:
    users: pd.DataFrame
    payments: pd.DataFrame
    countries: pd.DataFrame
    rejected_payments: pd.DataFrame
    audit: dict[str, Any]


def read_table_csv(path: str | Path) -> pd.DataFrame:
    """Читає CSV зі збереженням коду 'NA' (Намібія) як валідного рядка, а не NaN."""
    return pd.read_csv(path, keep_default_na=False, na_values=[""], low_memory=False)


def _ensure_columns(df: pd.DataFrame, required: list[str], table_label: str) -> None:
    missing = sorted(set(required) - set(df.columns))
    if missing:
        raise ValueError(f"У таблиці '{table_label}' відсутні обов'язкові поля: {missing}")
    if df.empty:
        raise ValueError(f"Таблиця '{table_label}' порожня.")


def load_product_dataset(data_dir: str | Path) -> ProductDataset:
    """Завантажує, валідує та збагачує таблиці продуктової аналітики з ЛР №3."""
    folder = Path(data_dir)
    users_raw = read_table_csv(folder / "registrations.csv")
    payments_raw = read_table_csv(folder / "payments.csv")
    countries_raw = read_table_csv(folder / "country_info_dict.csv")

    _ensure_columns(users_raw, ["user_id", "reg_dt", "app", "country_code"], "registrations")
    _ensure_columns(payments_raw, ["user_id", "pay_dt", "amount_usd", "feature_type_id"], "payments")
    _ensure_columns(countries_raw, ["country_code", "country_name"], "country_info_dict")

    users = users_raw.copy()
    if users["user_id"].isna().any() or users["user_id"].duplicated().any():
        raise ValueError("Поле user_id у таблиці registrations має містити унікальні непорожні ключі.")

    countries = countries_raw.copy()
    if countries["country_code"].dropna().duplicated().any():
        raise ValueError("Довідник country_info_dict містить дублікати country_code.")

    users["reg_dt"] = pd.to_datetime(users["reg_dt"], errors="coerce")
    if users["reg_dt"].isna().any():
        raise ValueError("Виявлено некоректні значення reg_dt у таблиці registrations.")
    users["app"] = users["app"].fillna("unknown").astype(str)
    users["country_code"] = users["country_code"].fillna("Unknown").astype(str)
    if "age" in users.columns:
        users["age"] = pd.to_numeric(users["age"], errors="coerce")

    country_lookup = (
        countries.dropna(subset=["country_code"])
        .set_index("country_code")["country_name"]
    )
    users["country_name"] = users["country_code"].map(country_lookup).fillna("Unknown")

    raw_tx_count = len(payments_raw)
    tx = payments_raw.copy()
    tx["pay_dt"] = pd.to_datetime(tx["pay_dt"], errors="coerce")
    tx["amount_usd"] = pd.to_numeric(tx["amount_usd"], errors="coerce")

    reject_reason = pd.Series("", index=tx.index, dtype="string")
    checks = [
        ("bad_timestamp", tx["pay_dt"].isna()),
        ("non_numeric_or_inf_amount", tx["amount_usd"].isna() | ~np.isfinite(tx["amount_usd"])),
        ("non_positive_amount", tx["amount_usd"].le(0)),
        ("orphan_user_id", ~tx["user_id"].isin(users["user_id"])),
    ]
    for reason_code, mask in checks:
        reject_reason.loc[reject_reason.eq("") & mask] = reason_code

    rejected = tx.loc[reject_reason.ne("")].copy()
    rejected["reject_reason"] = reject_reason.loc[reject_reason.ne("")]
    tx = tx.loc[reject_reason.eq("")].copy()
    if tx.empty:
        raise ValueError("Після очищення не залишилося жодного валідного платежу.")

    # Повні збіги рядків фіксуємо без видалення: у схемі немає унікального transaction_id
    exact_duplicates = int(tx.duplicated().sum())

    scaled_cents = (tx["amount_usd"] * 100).round()
    if not np.allclose(tx["amount_usd"] * 100, scaled_cents, atol=1e-6, rtol=0):
        raise ValueError("Знайдено суми платежів із точністю понад два десяткові знаки (центи).")
    tx["amount_cents"] = scaled_cents.astype("int64")
    cents_before_join = int(tx["amount_cents"].sum())

    tx = tx.merge(
        users[["user_id", "reg_dt", "app", "country_code", "country_name"]],
        on="user_id",
        how="left",
        validate="many_to_one",
    )
    if int(tx["amount_cents"].sum()) != cents_before_join:
        raise AssertionError("Контрольна сума центів змінилася після many_to_one join.")

    # Ознаки повторності покупки та віку акаунта на момент оплати
    tx = tx.sort_values(["pay_dt", "user_id"], kind="mergesort").reset_index(drop=True)
    tx["user_tx_seq"] = tx.groupby("user_id").cumcount() + 1
    tx["payer_type"] = np.where(tx["user_tx_seq"] == 1, "first_payment", "repeat_payment")
    tx["days_since_reg"] = (tx["pay_dt"] - tx["reg_dt"]).dt.total_seconds() / 86400.0
    tx["cohort_tenure"] = np.where(tx["days_since_reg"] <= 7.0, "new_reg_le7d", "existing_gt7d")

    namibia_users = int((users["country_code"] == "NA").sum())
    namibia_tx = int((tx["country_code"] == "NA").sum())

    audit = {
        "users_total": int(len(users)),
        "countries_dict_rows": int(len(countries)),
        "raw_payments": int(raw_tx_count),
        "valid_payments": int(len(tx)),
        "rejected_payments": int(len(rejected)),
        "exact_duplicate_rows": exact_duplicates,
        "pay_before_reg_rows": int((tx["pay_dt"] < tx["reg_dt"]).sum()),
        "missing_age_in_users": int(users["age"].isna().sum()) if "age" in users.columns else 0,
        "namibia_na_users": namibia_users,
        "namibia_na_payments": namibia_tx,
        "min_pay_dt": str(tx["pay_dt"].min()),
        "max_pay_dt": str(tx["pay_dt"].max()),
    }
    return ProductDataset(
        users=users,
        payments=tx,
        countries=countries,
        rejected_payments=rejected,
        audit=audit,
    )


def build_eda_profile(
    df: pd.DataFrame,
    exclude_numeric_ids: tuple[str, ...] = ("user_id", "feature_type_id"),
) -> dict[str, Any]:
    """Формує структурований статистичний профіль таблиці для автоматичного EDA."""
    if df.empty:
        raise ValueError("Таблиця порожня — неможливо побудувати EDA-профіль.")
    if not df.columns.is_unique:
        raise ValueError("Колонки DataFrame повинні мати унікальні імена.")

    n_rows = int(len(df))
    col_summaries: list[dict[str, Any]] = []
    distributions: dict[str, Any] = {}

    for col in df.columns:
        series = df[col]
        missing_cnt = int(series.isna().sum())
        col_summaries.append({
            "column": str(col),
            "dtype": str(series.dtype),
            "missing": missing_cnt,
            "missing_pct": round(missing_cnt / n_rows * 100, 4),
            "unique": int(series.nunique(dropna=True)),
        })
        if col in exclude_numeric_ids:
            if series.nunique(dropna=True) <= 20:
                vc = series.value_counts(dropna=False).head(10)
                distributions[str(col)] = {
                    "kind": "discrete_code",
                    "top_values": [
                        {"value": str(k), "count": int(v), "share_pct": round(int(v) / n_rows * 100, 2)}
                        for k, v in vc.items()
                    ],
                }
            continue

        if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
            non_null = series.dropna()
            finite_mask = np.isfinite(non_null)
            finite_vals = non_null[finite_mask]
            nonfinite_cnt = int(len(non_null) - len(finite_vals))
            if len(finite_vals) == 0:
                distributions[str(col)] = {
                    "kind": "numeric",
                    "finite_count": 0,
                    "nonfinite": nonfinite_cnt,
                }
            else:
                q1, median, q3 = [float(x) for x in finite_vals.quantile([0.25, 0.50, 0.75])]
                iqr = q3 - q1
                lower_fence = q1 - 1.5 * iqr
                upper_fence = q3 + 1.5 * iqr
                iqr_outliers = int(((finite_vals < lower_fence) | (finite_vals > upper_fence)).sum())
                top_modes = finite_vals.value_counts().head(5)
                hist_counts, hist_edges = np.histogram(finite_vals, bins=12)
                distributions[str(col)] = {
                    "kind": "numeric",
                    "finite_count": int(len(finite_vals)),
                    "nonfinite": nonfinite_cnt,
                    "min": round(float(finite_vals.min()), 4),
                    "q1": round(q1, 4),
                    "median": round(median, 4),
                    "mean": round(float(finite_vals.mean()), 4),
                    "std": round(float(finite_vals.std(ddof=0)), 4),
                    "q3": round(q3, 4),
                    "max": round(float(finite_vals.max()), 4),
                    "iqr": round(iqr, 4),
                    "upper_fence": round(upper_fence, 4),
                    "iqr_outliers": iqr_outliers,
                    "iqr_outlier_pct": round(iqr_outliers / n_rows * 100, 2),
                    "top_modes": [
                        {"value": round(float(k), 4), "count": int(v), "share_pct": round(int(v) / n_rows * 100, 2)}
                        for k, v in top_modes.items()
                    ],
                    "histogram": {
                        "counts": [int(x) for x in hist_counts.tolist()],
                        "edges": [round(float(x), 4) for x in hist_edges.tolist()],
                    },
                }
        elif pd.api.types.is_datetime64_any_dtype(series):
            distributions[str(col)] = {
                "kind": "datetime",
                "min": str(series.min()),
                "max": str(series.max()),
            }
        else:
            nunique = int(series.nunique(dropna=True))
            if nunique <= 500:
                vc = series.value_counts(dropna=False).head(10)
                distributions[str(col)] = {
                    "kind": "categorical",
                    "top_values": [
                        {"value": str(k), "count": int(v), "share_pct": round(int(v) / n_rows * 100, 2)}
                        for k, v in vc.items()
                    ],
                }

    return {
        "rows": n_rows,
        "column_count": int(len(df.columns)),
        "exact_duplicates": int(df.duplicated().sum()),
        "columns": col_summaries,
        "distributions": distributions,
    }


def slice_by_dates(
    df: pd.DataFrame,
    start: str,
    end: str,
    dt_col: str = "pay_dt",
    check_bounds: bool = True,
) -> tuple[pd.DataFrame, pd.Timestamp, pd.Timestamp]:
    """Повертає зріз за включним діапазоном календарних дат [start, end]."""
    ts_start = pd.Timestamp(start)
    ts_end = pd.Timestamp(end)
    if ts_start.tzinfo is not None or ts_end.tzinfo is not None:
        raise ValueError("Дати повинні передаватися без часового поясу (tz-naive).")
    if ts_start != ts_start.normalize() or ts_end != ts_end.normalize() or ts_start > ts_end:
        raise ValueError("Некоректний діапазон дат: потрібні цілі календарні доби, start <= end.")
    if check_bounds and not df.empty:
        min_day = df[dt_col].min().normalize()
        max_day = df[dt_col].max().normalize()
        if ts_start < min_day or ts_end > max_day:
            raise ValueError(
                f"Запитаний діапазон [{ts_start.date()}..{ts_end.date()}] виходить за межі даних [{min_day.date()}..{max_day.date()}]."
            )
    mask = df[dt_col].ge(ts_start) & df[dt_col].lt(ts_end + pd.Timedelta(days=1))
    return df.loc[mask].copy(), ts_start, ts_end


def compute_window_kpis(
    payments: pd.DataFrame,
    users: pd.DataFrame | None = None,
    start: str = "2024-04-05",
    end: str = "2024-05-10",
) -> dict[str, Any]:
    """Обчислює базові продуктові KPI монетизації та залучення за обране вікно."""
    sub, a, b = slice_by_dates(payments, start, end, dt_col="pay_dt")
    total_cents = int(sub["amount_cents"].sum())
    tx_count = int(len(sub))
    payers = int(sub["user_id"].nunique())
    revenue = total_cents / 100.0

    repeat_tx = int((sub["payer_type"] == "repeat_payment").sum()) if "payer_type" in sub.columns else 0
    repeat_rev_cents = (
        int(sub.loc[sub["payer_type"] == "repeat_payment", "amount_cents"].sum())
        if "payer_type" in sub.columns
        else 0
    )

    result: dict[str, Any] = {
        "start": str(a.date()),
        "end": str(b.date()),
        "days": int((b - a).days + 1),
        "revenue_usd": round(revenue, 2),
        "tx_count": tx_count,
        "paying_users": payers,
        "avg_check_usd": round(revenue / tx_count, 2) if tx_count else None,
        "arppu_usd": round(revenue / payers, 2) if payers else None,
        "tx_per_payer": round(tx_count / payers, 2) if payers else None,
        "repeat_tx_share_pct": round(repeat_tx / tx_count * 100, 2) if tx_count else None,
        "repeat_revenue_share_pct": round(repeat_rev_cents / total_cents * 100, 2) if total_cents else None,
    }
    if users is not None:
        new_u, _, _ = slice_by_dates(users, start, end, dt_col="reg_dt", check_bounds=False)
        result["new_registrations"] = int(len(new_u))
    return result


def decompose_metric_shift(
    payments: pd.DataFrame,
    base_period: tuple[str, str] = ("2024-04-29", "2024-05-03"),
    target_period: tuple[str, str] = ("2024-05-06", "2024-05-10"),
    metric: str = "revenue_usd",
) -> dict[str, Any]:
    """Декомпозує зміну метрики між двома рівними неперетинними періодами у 4 розрізах."""
    if metric not in ("revenue_usd", "tx_count"):
        raise ValueError("Для адитивної декомпозиції підтримуються метрики 'revenue_usd' та 'tx_count'.")

    df_base, b_start, b_end = slice_by_dates(payments, base_period[0], base_period[1], dt_col="pay_dt")
    df_curr, c_start, c_end = slice_by_dates(payments, target_period[0], target_period[1], dt_col="pay_dt")

    if (b_end - b_start).days != (c_end - c_start).days:
        raise ValueError("Базовий і цільовий періоди повинні мати однакову кількість календарних днів.")
    if not (b_end < c_start):
        raise ValueError("Цільовий період має починатися строго після завершення базового (без перетину).")

    divisor = 100.0 if metric == "revenue_usd" else 1.0

    def _agg_total(frame: pd.DataFrame) -> int:
        return int(frame["amount_cents"].sum()) if metric == "revenue_usd" else int(len(frame))

    def _agg_by(frame: pd.DataFrame, dim: str) -> pd.Series:
        grp = frame.groupby(dim, dropna=False)
        return grp["amount_cents"].sum() if metric == "revenue_usd" else grp.size()

    raw_base = _agg_total(df_base)
    raw_curr = _agg_total(df_curr)
    raw_delta = raw_curr - raw_base

    dimensions = [c for c in ["app", "country_code", "feature_type_id", "payer_type"] if c in payments.columns]
    country_names = {}
    if "country_code" in payments.columns and "country_name" in payments.columns:
        country_names = (
            payments[["country_code", "country_name"]]
            .drop_duplicates("country_code")
            .set_index("country_code")["country_name"]
            .to_dict()
        )

    slices: dict[str, pd.DataFrame] = {}
    for dim in dimensions:
        tbl = (
            pd.concat([_agg_by(df_base, dim).rename("base"), _agg_by(df_curr, dim).rename("target")], axis=1)
            .fillna(0)
            .astype("int64")
        )
        tbl["delta"] = tbl["target"] - tbl["base"]
        if int(tbl["delta"].sum()) != raw_delta:
            raise AssertionError(f"Сума внесків розрізу {dim} не збігається із загальною дельтою.")
        tbl["rel_change_pct"] = np.where(tbl["base"] > 0, tbl["delta"] / tbl["base"] * 100.0, np.nan)
        tbl["share_of_shift_pct"] = tbl["delta"] / raw_delta * 100.0 if raw_delta != 0 else np.nan
        for col in ("base", "target", "delta"):
            tbl[col] = tbl[col] / divisor
        tbl.index = tbl.index.map(str)
        tbl = tbl.loc[tbl["delta"].abs().sort_values(ascending=False).index].reset_index()
        tbl = tbl.rename(columns={dim: "segment"})
        if dim == "country_code" and country_names:
            tbl.insert(1, "country_name", tbl["segment"].map(country_names).fillna("Unknown"))
        slices[dim] = tbl

    return {
        "metric": metric,
        "base_period": [str(b_start.date()), str(b_end.date())],
        "target_period": [str(c_start.date()), str(c_end.date())],
        "days": int((b_end - b_start).days + 1),
        "aligned_weekdays": bool(b_start.weekday() == c_start.weekday()),
        "base_value": round(raw_base / divisor, 2),
        "target_value": round(raw_curr / divisor, 2),
        "delta": round(raw_delta / divisor, 2),
        "pct_change": round(raw_delta / raw_base * 100.0, 2) if raw_base != 0 else None,
        "base_kpis": compute_window_kpis(payments, start=base_period[0], end=base_period[1]),
        "target_kpis": compute_window_kpis(payments, start=target_period[0], end=target_period[1]),
        "slices": slices,
    }


def analyze_power_users_and_channels(
    payments: pd.DataFrame,
    users: pd.DataFrame,
    start: str = "2024-04-05",
    end: str = "2024-05-10",
) -> dict[str, Any]:
    """Аналізує сегмент Power Users (повторні й високодохідні платники) та ефективність платформ."""
    sub_pay, _, _ = slice_by_dates(payments, start, end, dt_col="pay_dt")
    total_cents = int(sub_pay["amount_cents"].sum())
    total_rev = total_cents / 100.0

    user_ltv = (
        sub_pay.groupby("user_id", as_index=False)
        .agg(
            tx_count=("amount_cents", "count"),
            cents=("amount_cents", "sum"),
            app=("app", "first"),
            country_code=("country_code", "first"),
        )
    )
    user_ltv["ltv_usd"] = user_ltv["cents"] / 100.0
    n_payers = len(user_ltv)

    def _tier_Bucket(n: int) -> str:
        if n == 1:
            return "1_one_time"
        if n == 2:
            return "2_repeat_two"
        return "3plus_power_payers"

    user_ltv["tier"] = user_ltv["tx_count"].map(_tier_Bucket)
    tiers_df = (
        user_ltv.groupby("tier", as_index=False)
        .agg(
            payers=("user_id", "count"),
            tx_count=("tx_count", "sum"),
            revenue_cents=("cents", "sum"),
            avg_ltv_usd=("ltv_usd", "mean"),
        )
        .sort_values("tier")
        .reset_index(drop=True)
    )
    tiers_df["payers_share_pct"] = (tiers_df["payers"] / n_payers * 100.0).round(2)
    tiers_df["revenue_usd"] = (tiers_df["revenue_cents"] / 100.0).round(2)
    tiers_df["revenue_share_pct"] = (tiers_df["revenue_cents"] / total_cents * 100.0).round(2)
    tiers_df["avg_ltv_usd"] = tiers_df["avg_ltv_usd"].round(2)
    tiers_df = tiers_df.drop(columns=["revenue_cents"])

    p90_threshold = float(user_ltv["ltv_usd"].quantile(0.90))
    whales = user_ltv[user_ltv["ltv_usd"] >= p90_threshold]
    repeat_payers = user_ltv[user_ltv["tx_count"] >= 2]
    power_3plus = user_ltv[user_ltv["tx_count"] >= 3]

    # Розріз каналів/платформ: усі зареєстровані vs платники у вікні 05.04-10.05
    reg_by_app = users.groupby("app")["user_id"].count().rename("registered_users")
    pay_by_app = (
        sub_pay.groupby("app")
        .agg(
            paying_users=("user_id", "nunique"),
            tx_count=("amount_cents", "count"),
            revenue_cents=("amount_cents", "sum"),
        )
    )
    ch = pd.concat([reg_by_app, pay_by_app], axis=1).fillna(0)
    ch["registered_users"] = ch["registered_users"].astype("int64")
    ch["paying_users"] = ch["paying_users"].astype("int64")
    ch["tx_count"] = ch["tx_count"].astype("int64")
    ch["revenue_usd"] = (ch["revenue_cents"] / 100.0).round(2)
    ch["payer_share_of_reg_pct"] = np.where(
        ch["registered_users"] > 0, (ch["paying_users"] / ch["registered_users"] * 100.0).round(2), 0.0
    )
    ch["arppu_usd"] = np.where(
        ch["paying_users"] > 0, (ch["revenue_usd"] / ch["paying_users"]).round(2), 0.0
    )
    ch["revenue_share_pct"] = (ch["revenue_cents"] / total_cents * 100.0).round(2)
    ch = ch.drop(columns=["revenue_cents"]).sort_values("revenue_usd", ascending=False).reset_index()

    return {
        "window": [start, end],
        "total_payers": int(n_payers),
        "total_revenue_usd": round(total_rev, 2),
        "repeat_payers_2plus": int(len(repeat_payers)),
        "repeat_payers_share_pct": round(len(repeat_payers) / n_payers * 100.0, 2),
        "repeat_payers_revenue_usd": round(int(repeat_payers["cents"].sum()) / 100.0, 2),
        "repeat_payers_rev_share_pct": round(int(repeat_payers["cents"].sum()) / total_cents * 100.0, 2),
        "power_payers_3plus": int(len(power_3plus)),
        "power_payers_share_pct": round(len(power_3plus) / n_payers * 100.0, 2),
        "power_payers_revenue_usd": round(int(power_3plus["cents"].sum()) / 100.0, 2),
        "power_payers_rev_share_pct": round(int(power_3plus["cents"].sum()) / total_cents * 100.0, 2),
        "p90_ltv_threshold_usd": round(p90_threshold, 2),
        "top10pct_users": int(len(whales)),
        "top10pct_revenue_usd": round(int(whales["cents"].sum()) / 100.0, 2),
        "top10pct_rev_share_pct": round(int(whales["cents"].sum()) / total_cents * 100.0, 2),
        "tiers_table": tiers_df,
        "channel_table": ch,
    }


def validate_readonly_sql(sql_query: str) -> str:
    """Перевіряє, що згенерований SQL є безпечним одиничним SELECT / WITH запитом."""
    if not isinstance(sql_query, str) or not sql_query.strip():
        raise ValueError("Порожній SQL-запит.")
    cleaned = sql_query.strip()
    # Дозволяємо лише одну крапку з комою в самому кінці
    if cleaned.endswith(";"):
        cleaned = cleaned[:-1].strip()
    if ";" in cleaned:
        raise ValueError("Заборонено багатокомандні SQL-вирази (знак ';' усередині запиту).")
    if "--" in cleaned or "/*" in cleaned:
        raise ValueError("SQL-коментарі заборонені з міркувань безпеки.")
    if FORBIDDEN_SQL_PATTERN.search(cleaned):
        raise ValueError("Виявлено заборонений оператор модифікації даних у SQL-запиті.")
    if not re.match(r"^(SELECT|WITH)\b", cleaned, flags=re.IGNORECASE):
        raise ValueError("Дозволені виключно запити читання, що починаються з SELECT або WITH.")
    return cleaned


def execute_readonly_sql(
    dataset: ProductDataset,
    sql_query: str,
    max_rows: int = 25,
) -> pd.DataFrame:
    """Виконує перевірений SELECT-запит у ізольованій in-memory SQLite базі даних."""
    safe_sql = validate_readonly_sql(sql_query)
    conn = sqlite3.connect(":memory:")
    try:
        pay_export = dataset.payments[
            [
                "user_id",
                "pay_dt",
                "amount_usd",
                "feature_type_id",
                "app",
                "country_code",
                "country_name",
                "payer_type",
                "cohort_tenure",
            ]
        ].copy()
        pay_export["pay_dt"] = pay_export["pay_dt"].dt.strftime("%Y-%m-%d %H:%M:%S")
        pay_export["pay_date"] = dataset.payments["pay_dt"].dt.strftime("%Y-%m-%d")

        reg_export = dataset.users[
            ["user_id", "reg_dt", "gender", "age", "app", "country_code", "country_name"]
        ].copy()
        reg_export["reg_dt"] = reg_export["reg_dt"].dt.strftime("%Y-%m-%d %H:%M:%S")
        reg_export["reg_date"] = dataset.users["reg_dt"].dt.strftime("%Y-%m-%d")

        pay_export.to_sql("payments", conn, index=False, if_exists="replace")
        reg_export.to_sql("registrations", conn, index=False, if_exists="replace")
        dataset.countries.to_sql("countries", conn, index=False, if_exists="replace")

        conn.execute("PRAGMA query_only = ON;")
        result_df = pd.read_sql_query(safe_sql, conn)
        return result_df.head(max_rows)
    finally:
        conn.close()


class FactRegistry:
    """Реєстр верифікованих числових і категорійних фактів із ключами M01, M02..."""

    def __init__(self) -> None:
        self.records: dict[str, dict[str, Any]] = {}

    def register(self, description: str, value: Any, unit: str = "") -> str:
        if isinstance(value, (np.integer, np.floating)):
            value = value.item()
        if isinstance(value, float):
            value = round(value, 2) if math.isfinite(value) else None
        code = f"M{len(self.records) + 1:02d}"
        self.records[code] = {
            "label": description,
            "value": value,
            "unit": unit,
        }
        return code


def _trend_tag(delta: float) -> str:
    if delta < 0:
        return "спадання"
    if delta > 0:
        return "зростання"
    return "без змін"


def build_eda_facts(profile: dict[str, Any], table_name: str = "payments") -> dict[str, dict[str, Any]]:
    reg = FactRegistry()
    reg.register(f"Таблиця {table_name}: кількість записів", profile["rows"], "рядків")
    reg.register(f"Таблиця {table_name}: повні дублікати рядків (без transaction_id)", profile["exact_duplicates"], "рядків")
    for c in profile["columns"]:
        reg.register(f"Поле {c['column']}: пропущені значення", c["missing"], "рядків")
        reg.register(f"Поле {c['column']}: кількість унікальних значень", c["unique"], "значень")
    for col_name, dist in profile["distributions"].items():
        if dist.get("kind") == "numeric" and dist.get("finite_count", 0) > 0:
            reg.register(f"{col_name}: мінімум", dist["min"], "USD" if "usd" in col_name else "")
            reg.register(f"{col_name}: медіана", dist["median"], "USD" if "usd" in col_name else "")
            reg.register(f"{col_name}: середнє значення", dist["mean"], "USD" if "usd" in col_name else "")
            reg.register(f"{col_name}: третій квартиль Q3", dist["q3"], "USD" if "usd" in col_name else "")
            reg.register(f"{col_name}: максимум", dist["max"], "USD" if "usd" in col_name else "")
            reg.register(f"{col_name}: верхня межа правила 1.5*IQR", dist["upper_fence"], "USD" if "usd" in col_name else "")
            reg.register(f"{col_name}: кількість IQR-кандидатів", dist["iqr_outliers"], "рядків")
            reg.register(f"{col_name}: частка IQR-кандидатів від таблиці", dist["iqr_outlier_pct"], "%")
            if dist.get("top_modes"):
                top1 = dist["top_modes"][0]
                reg.register(f"{col_name}: базовий масовий тариф (мода №1)", top1["value"], "USD" if "usd" in col_name else "")
                reg.register(f"{col_name}: частка базового тарифу у вибірці", top1["share_pct"], "%")
            if len(dist.get("top_modes", [])) > 1:
                top2 = dist["top_modes"][1]
                reg.register(f"{col_name}: преміальний тариф (мода №2)", top2["value"], "USD" if "usd" in col_name else "")
                reg.register(f"{col_name}: частка преміального тарифу у вибірці", top2["share_pct"], "%")
    return reg.records


def build_anomaly_facts(shift: dict[str, Any]) -> dict[str, dict[str, Any]]:
    reg = FactRegistry()
    m = shift["metric"]
    unit = "USD" if m == "revenue_usd" else "платежів"
    reg.register(
        "Порівнювані п'ятиденні інтервали (Пн-Пт)",
        f"база {shift['base_period'][0]}..{shift['base_period'][1]} vs цільовий {shift['target_period'][0]}..{shift['target_period'][1]}",
    )
    reg.register(f"Загальне значення {m} у базовому періоді", shift["base_value"], unit)
    reg.register(f"Загальне значення {m} у цільовому періоді", shift["target_value"], unit)
    reg.register(f"Абсолютна зміна {m} ({_trend_tag(shift['delta'])})", shift["delta"], unit)
    reg.register(f"Відносна зміна {m} ({_trend_tag(shift['delta'])})", shift["pct_change"], "%")

    bk, tk = shift["base_kpis"], shift["target_kpis"]
    reg.register("Кількість платежів: база", bk["tx_count"], "платежів")
    reg.register("Кількість платежів: цільовий період", tk["tx_count"], "платежів")
    reg.register("Унікальні платники (paying_users): база", bk["paying_users"], "платників")
    reg.register("Унікальні платники (paying_users): цільовий період", tk["paying_users"], "платників")
    reg.register("Середній чек (avg_check_usd): база", bk["avg_check_usd"], "USD")
    reg.register("Середній чек (avg_check_usd): цільовий період", tk["avg_check_usd"], "USD")

    for dim in ("app", "payer_type", "feature_type_id", "country_code"):
        if dim not in shift["slices"]:
            continue
        limit = 5 if dim == "country_code" else 4
        for row in shift["slices"][dim].head(limit).to_dict("records"):
            seg_label = (
                f"{dim}={row['segment']} ({row['country_name']})"
                if "country_name" in row
                else f"{dim}={row['segment']}"
            )
            tag = _trend_tag(row["delta"])
            reg.register(f"{seg_label}: базовий період", round(float(row["base"]), 2), unit)
            reg.register(f"{seg_label}: цільовий період", round(float(row["target"]), 2), unit)
            reg.register(f"{seg_label}: зміна delta ({tag})", round(float(row["delta"]), 2), unit)
    return reg.records


def build_hypothesis_and_summary_facts(
    window_kpis: dict[str, Any],
    shift: dict[str, Any],
    power_stats: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    """Об'єднує факти зміни періодів із показниками Power Users та ефективності платформ."""
    reg = FactRegistry()
    for item in build_anomaly_facts(shift).values():
        reg.register(item["label"], item["value"], item["unit"])

    reg.register("Базове вікно моніторингу 05.04-10.05: сумарна виручка", window_kpis["revenue_usd"], "USD")
    reg.register("Базове вікно 05.04-10.05: унікальні платники", window_kpis["paying_users"], "платників")
    reg.register("Повторні платники (2+ покупок): частка серед платників", power_stats["repeat_payers_share_pct"], "%")
    reg.register("Повторні платники (2+ покупок): частка у загальній виручці", power_stats["repeat_payers_rev_share_pct"], "%")
    reg.register("Сегмент Power Payers (3+ покупок): кількість користувачів", power_stats["power_payers_3plus"], "платників")
    reg.register("Сегмент Power Payers (3+ покупок): частка у виручці", power_stats["power_payers_rev_share_pct"], "%")
    reg.register("Топ-10% платників за LTV (поріг P90): частка у виручці", power_stats["top10pct_rev_share_pct"], "%")

    for row in power_stats["channel_table"].head(4).to_dict("records"):
        reg.register(
            f"Канал app={row['app']}: частка платників від зареєстрованих",
            row["payer_share_of_reg_pct"],
            "%",
        )
        reg.register(
            f"Канал app={row['app']}: дохід на платника ARPPU",
            row["arppu_usd"],
            "USD",
        )
    return reg.records


def build_summary_facts(
    window_kpis: dict[str, Any],
    shift: dict[str, Any],
    power_stats: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    """Формує компактний набір ключових бізнес-метрик для Executive Summary (PM / CEO)."""
    reg = FactRegistry()
    reg.register(
        "Порівнювані робочі тижні (Пн-Пт)",
        f"база {shift['base_period'][0]}..{shift['base_period'][1]} vs цільовий {shift['target_period'][0]}..{shift['target_period'][1]}",
    )
    reg.register("Виручка у базовому п'ятиденному періоді", shift["base_value"], "USD")
    reg.register("Виручка у цільовому п'ятиденному періоді", shift["target_value"], "USD")
    reg.register("Абсолютна зміна виручки (спадання)", shift["delta"], "USD")
    reg.register("Відносна зміна виручки (спадання)", shift["pct_change"], "%")
    reg.register("Унікальні платники (paying_users): базовий період", shift["base_kpis"]["paying_users"], "платників")
    reg.register("Унікальні платники (paying_users): цільовий період", shift["target_kpis"]["paying_users"], "платників")
    reg.register("Середній чек: базовий період", shift["base_kpis"]["avg_check_usd"], "USD")
    reg.register("Середній чек: цільовий період", shift["target_kpis"]["avg_check_usd"], "USD")

    app_map = shift["slices"]["app"].set_index("segment").to_dict("index")
    reg.register("Платформа mobile: зміна виручки (спадання)", round(float(app_map["mobile"]["delta"]), 2), "USD")
    reg.register("Платформа desktop: зміна виручки (спадання)", round(float(app_map["desktop"]["delta"]), 2), "USD")

    pt_map = shift["slices"]["payer_type"].set_index("segment").to_dict("index")
    reg.register("Первинні покупки (first_payment): зміна виручки (спадання)", round(float(pt_map["first_payment"]["delta"]), 2), "USD")
    reg.register("Повторні покупки (repeat_payment): зміна виручки (спадання)", round(float(pt_map["repeat_payment"]["delta"]), 2), "USD")

    cc_map = shift["slices"]["country_code"].set_index("segment").to_dict("index")
    reg.register("Південна Африка (ZA): зміна виручки (спадання)", round(float(cc_map["ZA"]["delta"]), 2), "USD")
    reg.register("Іспанія (ES): зміна виручки (спадання)", round(float(cc_map["ES"]["delta"]), 2), "USD")
    reg.register("Україна (UA): зміна виручки (зростання)", round(float(cc_map["UA"]["delta"]), 2), "USD")
    reg.register("США (US): зміна виручки (зростання)", round(float(cc_map["US"]["delta"]), 2), "USD")

    reg.register("Вікно 05.04-10.05: загальна виручка продукту", window_kpis["revenue_usd"], "USD")
    reg.register("Повторні платники (2+ покупок): частка серед платників", power_stats["repeat_payers_share_pct"], "%")
    reg.register("Повторні платники (2+ покупок): частка у загальній виручці", power_stats["repeat_payers_rev_share_pct"], "%")
    reg.register("Power Payers (3+ покупок): частка серед платників", power_stats["power_payers_share_pct"], "%")
    reg.register("Power Payers (3+ покупок): частка у загальній виручці", power_stats["power_payers_rev_share_pct"], "%")
    reg.register("Топ-10% платників за LTV: частка у загальній виручці", power_stats["top10pct_rev_share_pct"], "%")
    return reg.records


def write_json_utf8(data: Any, path: str | Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
