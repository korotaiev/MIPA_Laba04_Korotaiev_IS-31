"""Консольний інтерфейс (CLI) аналітичного асистента для відтворення всіх 5 функцій."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ai_client import OllamaProvider, SavedLogClient
from assistant_tools import (
    auto_eda,
    executive_summary,
    explain_metric_drop,
    nl_to_sql_query,
    render_ai_report,
    render_nl2sql_report,
    suggest_hypotheses,
)
from metrics_engine import (
    analyze_power_users_and_channels,
    compute_window_kpis,
    decompose_metric_shift,
    load_product_dataset,
    write_json_utf8,
)

PROJECT_DIR = Path(__file__).resolve().parent
BASE_PERIOD = ("2024-04-29", "2024-05-03")
TARGET_PERIOD = ("2024-05-06", "2024-05-10")
DEFAULT_NL_QUESTIONS = [
    "Покажи топ-8 країн за загальною виручкою у період з 2024-04-05 по 2024-05-10 із кількістю унікальних платників та середнім чеком.",
    "Порівняй платформи за кількістю платежів, унікальними платниками, загальною виручкою та середнім чеком у період з 2024-04-05 по 2024-05-10.",
]


def execute_pipeline(
    mode: str = "saved",
    model: str = "gemma3:4b",
    only_task: str | None = None,
    custom_question: str | None = None,
) -> dict:
    results_dir = PROJECT_DIR / "results"
    results_dir.mkdir(exist_ok=True)
    (results_dir / "llm_runs").mkdir(exist_ok=True)

    dataset = load_product_dataset(PROJECT_DIR / "data")
    dataset.rejected_payments.to_csv(results_dir / "rejected_payments.csv", index=False)
    write_json_utf8(dataset.audit, results_dir / "quality_audit.json")

    window_kpis = compute_window_kpis(dataset.payments, users=dataset.users, start="2024-04-05", end="2024-05-10")
    shift = decompose_metric_shift(dataset.payments, base_period=BASE_PERIOD, target_period=TARGET_PERIOD)
    power_stats = analyze_power_users_and_channels(dataset.payments, dataset.users)

    write_json_utf8(window_kpis, results_dir / "window_kpis.json")
    write_json_utf8(
        {k: v for k, v in shift.items() if k != "slices"},
        results_dir / "period_shift.json",
    )
    for dim_name, tbl in shift["slices"].items():
        tbl.to_csv(results_dir / f"shift_by_{dim_name}.csv", index=False)
    power_stats["tiers_table"].to_csv(results_dir / "power_users_tiers.csv", index=False)
    power_stats["channel_table"].to_csv(results_dir / "channel_performance.csv", index=False)

    print(
        f"Завантажено: користувачів={len(dataset.users):,} | платежів={len(dataset.payments):,} | режим={mode}",
        flush=True,
    )
    print(json.dumps(window_kpis, ensure_ascii=False, indent=2), flush=True)

    if mode == "live":
        client = OllamaProvider(model=model, log_dir=results_dir / "llm_runs")
    elif mode == "saved":
        client = SavedLogClient(model=model, log_dir=results_dir / "llm_runs")
    else:
        client = None

    if custom_question:
        sql_res = nl_to_sql_query(custom_question, dataset, client=client)
        print("\n" + render_nl2sql_report(sql_res), flush=True)
        return {"nl2sql": sql_res}

    outputs: dict = {}
    tasks = [
        ("eda", lambda: auto_eda(PROJECT_DIR / "data" / "payments.csv", client=client)["ai_report"]),
        ("anomaly", lambda: explain_metric_drop(dataset.payments, BASE_PERIOD, TARGET_PERIOD, client=client)["ai_report"]),
        ("hypotheses", lambda: suggest_hypotheses(dataset.payments, dataset.users, shift=shift, power_stats=power_stats, client=client)),
        ("summary", lambda: executive_summary(dataset.payments, dataset.users, shift=shift, power_stats=power_stats, client=client)["ai_report"]),
    ]

    errors: list[dict] = []
    for name, fn in tasks:
        if only_task and only_task != name:
            continue
        print(f"\n>>> Виконання [{name}] ({mode})...", flush=True)
        try:
            rep = fn()
            outputs[name] = rep
            write_json_utf8(rep, results_dir / f"{name}_{mode}.json")
            (results_dir / f"{name}_{mode}.txt").write_text(render_ai_report(rep), encoding="utf-8")
            print(render_ai_report(rep), flush=True)
        except Exception as err:
            errors.append({"task": name, "error": str(err)})
            print(f"ПОМИЛКА [{name}]: {err}", flush=True)

    if (only_task is None or only_task == "nl2sql") and mode in ("live", "saved"):
        nl_records = []
        for idx, q in enumerate(DEFAULT_NL_QUESTIONS, start=1):
            print(f"\n>>> Виконання [nl2sql #{idx}] ({mode})...", flush=True)
            try:
                sql_out = nl_to_sql_query(q, dataset, client=client)
                formatted_sql = render_nl2sql_report(sql_out)
                print(formatted_sql, flush=True)
                serializable = {k: v for k, v in sql_out.items() if k != "dataframe"}
                serializable["rows"] = sql_out["dataframe"].to_dict("records")
                nl_records.append(serializable)
                (results_dir / f"nl2sql_{idx}_{mode}.txt").write_text(formatted_sql, encoding="utf-8")
            except Exception as err:
                errors.append({"task": f"nl2sql_{idx}", "error": str(err)})
                print(f"ПОМИЛКА [nl2sql #{idx}]: {err}", flush=True)
        outputs["nl2sql"] = nl_records
        write_json_utf8(nl_records, results_dir / f"nl2sql_{mode}.json")

    write_json_utf8(
        {"mode": mode, "model": model if mode != "compute" else None, "completed": list(outputs.keys()), "errors": errors},
        results_dir / "pipeline_status.json",
    )
    if errors:
        raise RuntimeError(f"Виявлено помилки під час запуску: {errors}")
    return outputs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AI-асистент продуктового аналітика (ЛР №4)")
    parser.add_argument("--mode", choices=["saved", "live", "compute"], default="saved")
    parser.add_argument("--model", default="gemma3:4b")
    parser.add_argument("--only", choices=["eda", "anomaly", "hypotheses", "summary", "nl2sql"])
    parser.add_argument("--ask", help="Запитання природною мовою для функції NL-to-SQL")
    cli_args = parser.parse_args()
    execute_pipeline(mode=cli_args.mode, model=cli_args.model, only_task=cli_args.only, custom_question=cli_args.ask)
