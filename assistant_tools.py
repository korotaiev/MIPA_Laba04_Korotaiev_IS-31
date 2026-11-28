"""Високорівневий інтерфейс 5 функцій аналітичного AI-асистента."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from ai_client import OllamaProvider, SavedLogClient
from metrics_engine import (
    ProductDataset,
    analyze_power_users_and_channels,
    build_anomaly_facts,
    build_eda_facts,
    build_eda_profile,
    build_hypothesis_and_summary_facts,
    build_summary_facts,
    compute_window_kpis,
    decompose_metric_shift,
    read_table_csv,
)

LLMBackend = OllamaProvider | SavedLogClient | None


def _dispatch_llm(
    client: LLMBackend,
    task_name: str,
    facts: dict[str, dict[str, Any]],
    expected_count: int,
) -> dict[str, Any]:
    if client is None:
        return {
            "status": "compute_only",
            "task": task_name,
            "facts": facts,
            "findings": [],
            "audit_note": "Режим compute_only: обчислено детерміновані метрики Pandas без звернення до LLM.",
        }
    return client.run_structured_task(task_name, facts, expected_count=expected_count)


def auto_eda(
    csv_or_df: str | Path | pd.DataFrame,
    client: LLMBackend = None,
    table_name: str = "payments",
    exclude_numeric_ids: tuple[str, ...] = ("user_id", "feature_type_id"),
) -> dict[str, Any]:
    """Функція 1: Автоматичний EDA (профіль колонок, пропусків, мод, IQR та AI-інтерпретація)."""
    df = read_table_csv(csv_or_df) if isinstance(csv_or_df, (str, Path)) else csv_or_df
    profile = build_eda_profile(df, exclude_numeric_ids=exclude_numeric_ids)
    facts = build_eda_facts(profile, table_name=table_name)
    return {
        "profile": profile,
        "ai_report": _dispatch_llm(client, "eda", facts, expected_count=3),
    }


def explain_metric_drop(
    payments: pd.DataFrame,
    base_period: tuple[str, str] = ("2024-04-29", "2024-05-03"),
    target_period: tuple[str, str] = ("2024-05-06", "2024-05-10"),
    metric: str = "revenue_usd",
    client: LLMBackend = None,
) -> dict[str, Any]:
    """Функція 2: Пояснення аномалій/просідання метрики у 4 перетинних розрізах."""
    shift = decompose_metric_shift(payments, base_period=base_period, target_period=target_period, metric=metric)
    facts = build_anomaly_facts(shift)
    return {
        "shift": shift,
        "ai_report": _dispatch_llm(client, "anomaly", facts, expected_count=4),
    }


def suggest_hypotheses(
    payments: pd.DataFrame,
    users: pd.DataFrame,
    shift: dict[str, Any] | None = None,
    power_stats: dict[str, Any] | None = None,
    client: LLMBackend = None,
) -> dict[str, Any]:
    """Функція 3: Генерація 6 перевірюваних продуктових гіпотез, підкріплених цифрами з датасету."""
    window_kpis = compute_window_kpis(payments, users=users, start="2024-04-05", end="2024-05-10")
    shift_data = shift or decompose_metric_shift(payments)
    p_stats = power_stats or analyze_power_users_and_channels(payments, users)
    facts = build_hypothesis_and_summary_facts(window_kpis, shift_data, p_stats)
    return _dispatch_llm(client, "hypotheses", facts, expected_count=6)


def nl_to_sql_query(
    question: str,
    dataset: ProductDataset,
    client: LLMBackend = None,
    max_rows: int = 15,
) -> dict[str, Any]:
    """Функція 4: Natural Language to SQL (генерація видимого SELECT-коду, безпечне виконання у SQLite)."""
    if client is None:
        return {
            "status": "compute_only",
            "question": question,
            "sql_query": None,
            "explanation": "Для перекладу природної мови у SQL передайте клієнт OllamaProvider або SavedLogClient.",
            "caveat": "",
            "dataframe": pd.DataFrame(),
        }
    return client.run_nl2sql(question=question, dataset=dataset, max_rows=max_rows)


def executive_summary(
    payments: pd.DataFrame,
    users: pd.DataFrame,
    shift: dict[str, Any] | None = None,
    power_stats: dict[str, Any] | None = None,
    client: LLMBackend = None,
) -> dict[str, Any]:
    """Функція 5: Генерація стислого Executive Summary для стейкхолдерів (PM / CEO)."""
    window_kpis = compute_window_kpis(payments, users=users, start="2024-04-05", end="2024-05-10")
    shift_data = shift or decompose_metric_shift(payments)
    p_stats = power_stats or analyze_power_users_and_channels(payments, users)
    facts = build_summary_facts(window_kpis, shift_data, p_stats)
    return {
        "window_kpis": window_kpis,
        "power_stats": p_stats,
        "ai_report": _dispatch_llm(client, "summary", facts, expected_count=4),
    }


def render_ai_report(report: dict[str, Any]) -> str:
    """Форматує структурований JSON-висновок разом із точними значеннями цитованих фактів."""
    if report.get("status") == "compute_only":
        return report["audit_note"]

    header = f"Модель: {report['model']} | Статус: {report['status']} | Спроб: {report.get('attempts_used', 1)}"
    blocks = [header, "=" * len(header)]
    facts = report["facts"]
    for idx, item in enumerate(report["findings"], start=1):
        blocks.append(f"\n[{idx}] {item['headline']}")
        blocks.append(f"  • Факт: {item['fact_summary']}")
        blocks.append(f"  • Інсайт / гіпотеза: {item['hypothesis_or_insight']}")
        blocks.append(f"  • Дія для перевірки: {item['next_action']}")
        blocks.append("  • Підтверджені метрики Pandas:")
        for code in item["metric_refs"]:
            meta = facts[code]
            val = meta["value"]
            val_txt = f"{val:,.2f}" if isinstance(val, float) else str(val)
            unit_txt = f" {meta['unit']}".rstrip()
            blocks.append(f"      - [{code}] {meta['label']}: {val_txt}{unit_txt}")
    blocks.append(f"\nПримітка контролю: {report['audit_note']}")
    return "\n".join(blocks)


def render_nl2sql_report(res: dict[str, Any]) -> str:
    """Форматує результат функції Natural Language to SQL із видимим SQL-кодом і таблицею."""
    if res.get("status") == "compute_only":
        return res["explanation"]
    lines = [
        f"Запитання: {res['question']}",
        f"Модель: {res['model']} | Статус: {res['status']}",
        "\nЗгенерований та перевірений SQL-запит:",
        "-" * 42,
        res["sql_query"],
        "-" * 42,
        f"Пояснення логіки: {res['explanation']}",
        f"Застереження: {res['caveat']}",
        "\nРезультат виконання на реальних даних:",
        res["dataframe"].to_string(index=False),
    ]
    return "\n".join(lines)
