"""Модульні тести аналітичного ядра, валідатора числових галюцинацій та read-only SQL."""
from __future__ import annotations

import copy
import csv
from decimal import Decimal
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from ai_client import (
    AssistantLLMError,
    OllamaProvider,
    SavedLogClient,
    validate_findings_payload,
)
from assistant_tools import auto_eda, nl_to_sql_query
from metrics_engine import (
    ProductDataset,
    analyze_power_users_and_channels,
    build_eda_profile,
    compute_window_kpis,
    decompose_metric_shift,
    execute_readonly_sql,
    load_product_dataset,
    read_table_csv,
    validate_readonly_sql,
)


class MetricsCoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self.payments = pd.DataFrame({
            "user_id": [10, 20, 30, 10, 40],
            "pay_dt": pd.to_datetime([
                "2024-04-01 10:00:00",
                "2024-04-02 12:00:00",
                "2024-04-03 15:00:00",
                "2024-04-08 09:00:00",
                "2024-04-10 18:00:00",
            ]),
            "amount_usd": [10.0, 20.0, 30.0, 5.0, 15.0],
            "amount_cents": [1000, 2000, 3000, 500, 1500],
            "app": ["mobile", "mobile", "desktop", "mobile", "ios"],
            "country_code": ["UA", "DE", "UA", "UA", "NA"],
            "country_name": ["Ukraine", "Germany", "Ukraine", "Ukraine", "Namibia"],
            "feature_type_id": [1, 1, 2, 1, 2],
            "payer_type": ["first_payment", "first_payment", "first_payment", "repeat_payment", "first_payment"],
            "cohort_tenure": ["new_reg_le7d", "new_reg_le7d", "existing_gt7d", "existing_gt7d", "new_reg_le7d"],
        })
        self.users = pd.DataFrame({
            "user_id": [10, 20, 30, 40, 50],
            "reg_dt": pd.to_datetime(["2024-03-30", "2024-04-01", "2024-03-01", "2024-04-09", "2024-04-05"]),
            "gender": ["m", "f", "m", "m", "f"],
            "age": [25.0, 31.0, np.nan, 42.0, 29.0],
            "app": ["mobile", "mobile", "desktop", "ios", "android"],
            "country_code": ["UA", "DE", "UA", "NA", "PL"],
            "country_name": ["Ukraine", "Germany", "Ukraine", "Namibia", "Poland"],
        })

    def test_empty_dataframe_raises(self) -> None:
        with self.assertRaises(ValueError):
            build_eda_profile(pd.DataFrame())

    def test_all_null_numeric_column(self) -> None:
        prof = build_eda_profile(pd.DataFrame({"val": [np.nan, np.nan]}))
        self.assertEqual(prof["columns"][0]["missing"], 2)
        self.assertEqual(prof["distributions"]["val"]["finite_count"], 0)

    def test_nonfinite_infinity_counted(self) -> None:
        prof = build_eda_profile(pd.DataFrame({"val": [5.99, 19.99, float("inf"), float("-inf")]}))
        self.assertEqual(prof["distributions"]["val"]["nonfinite"], 2)
        self.assertEqual(prof["distributions"]["val"]["finite_count"], 2)

    def test_namibia_na_code_not_lost(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            csv_file = Path(tmp) / "countries.csv"
            csv_file.write_text("country_code,age\nNA,\nUA,21\n", encoding="utf-8")
            df = read_table_csv(csv_file)
            self.assertEqual(df.loc[0, "country_code"], "NA")
            self.assertTrue(pd.isna(df.loc[0, "age"]))

    def test_shift_reconciles_all_four_slices_including_new_and_lost(self) -> None:
        shift = decompose_metric_shift(
            self.payments,
            base_period=("2024-04-01", "2024-04-03"),
            target_period=("2024-04-08", "2024-04-10"),
        )
        self.assertEqual(shift["delta"], -40.0)
        for dim_name, slice_df in shift["slices"].items():
            with self.subTest(dim=dim_name):
                self.assertAlmostEqual(float(slice_df["delta"].sum()), -40.0, places=5)
        by_app = shift["slices"]["app"].set_index("segment")
        self.assertEqual(by_app.loc["ios", "delta"], 15.0)
        self.assertEqual(by_app.loc["desktop", "delta"], -30.0)

    def test_zero_baseline_and_zero_delta_edge_cases(self) -> None:
        df_zero = self.payments.copy()
        df_zero.loc[df_zero["pay_dt"] < "2024-04-08", "amount_cents"] = 0
        res_zero = decompose_metric_shift(df_zero, ("2024-04-01", "2024-04-03"), ("2024-04-08", "2024-04-10"))
        self.assertIsNone(res_zero["pct_change"])

        df_flat = self.payments.copy()
        df_flat.loc[df_flat["pay_dt"] == "2024-04-08 09:00:00", "amount_cents"] = 4500
        res_flat = decompose_metric_shift(df_flat, ("2024-04-01", "2024-04-03"), ("2024-04-08", "2024-04-10"))
        self.assertEqual(res_flat["delta"], 0.0)
        self.assertTrue(res_flat["slices"]["app"]["share_of_shift_pct"].isna().all())

    def test_tx_count_decomposition(self) -> None:
        res = decompose_metric_shift(
            self.payments,
            ("2024-04-01", "2024-04-03"),
            ("2024-04-08", "2024-04-10"),
            metric="tx_count",
        )
        self.assertEqual(res["delta"], -1.0)

    def test_invalid_period_pairs_rejected(self) -> None:
        invalid_pairs = [
            (("2024-04-01", "2024-04-02"), ("2024-04-08", "2024-04-10")),  # різна тривалість
            (("2024-04-01", "2024-04-08"), ("2024-04-08", "2024-04-15")),  # перетин на межі
            (("2024-03-01", "2024-03-03"), ("2024-04-08", "2024-04-10")),  # поза межами дат
        ]
        for b, t in invalid_pairs:
            with self.subTest(base=b, target=t), self.assertRaises(ValueError):
                decompose_metric_shift(self.payments, b, t)

    def test_unsupported_metric_rejected(self) -> None:
        with self.assertRaises(ValueError):
            decompose_metric_shift(self.payments, metric="arpu")

    def test_power_users_and_channels(self) -> None:
        stats = analyze_power_users_and_channels(self.payments, self.users, start="2024-04-01", end="2024-04-10")
        self.assertEqual(stats["total_payers"], 4)
        self.assertEqual(stats["repeat_payers_2plus"], 1)
        self.assertAlmostEqual(stats["total_revenue_usd"], 80.0)

    def test_compute_only_mode_marks_no_llm(self) -> None:
        out = auto_eda(pd.DataFrame({"amount_usd": [5.99, 5.99, 19.99]}), client=None)
        self.assertEqual(out["ai_report"]["status"], "compute_only")
        self.assertEqual(out["ai_report"]["findings"], [])


class GuardrailAndSQLTests(unittest.TestCase):
    def setUp(self) -> None:
        self.facts = {
            "M01": {"label": "Абсолютна зміна revenue_usd (спадання)", "value": -1434.63, "unit": "USD"},
            "M02": {"label": "Відносна зміна revenue_usd (спадання)", "value": -7.39, "unit": "%"},
            "M03": {"label": "feature_type_id=1: зміна delta (спадання)", "value": -1133.36, "unit": "USD"},
        }
        self.sample_item = {
            "headline": "Зниження сумарної виручки",
            "fact_summary": "Сумарна виручка зменшилася на -7.39%.",
            "hypothesis_or_insight": "Імовірно, скоротилася кількість первинних покупок.",
            "next_action": "Перевірити конверсію нових реєстрацій у перший платіж.",
            "metric_refs": ["M01", "M02"],
        }

    def test_valid_payload_passes(self) -> None:
        payload = {"findings": [self.sample_item]}
        self.assertEqual(validate_findings_payload(payload, self.facts, 1), payload)

    def test_hallucinated_number_rejected(self) -> None:
        bad = copy.deepcopy(self.sample_item)
        bad["fact_summary"] = "Виручка впала на 2500 USD."
        with self.assertRaises(ValueError):
            validate_findings_payload({"findings": [bad]}, self.facts, 1)

    def test_unknown_metric_ref_rejected(self) -> None:
        bad = copy.deepcopy(self.sample_item)
        bad["metric_refs"] = ["M99"]
        with self.assertRaises(ValueError):
            validate_findings_payload({"findings": [bad]}, self.facts, 1)

    def test_inline_fact_code_in_text_rejected(self) -> None:
        bad = copy.deepcopy(self.sample_item)
        bad["fact_summary"] = "Згідно з M01 виручка зменшилася."
        with self.assertRaises(ValueError):
            validate_findings_payload({"findings": [bad]}, self.facts, 1)

    def test_feature_type_category_id_allowed_only_when_cited(self) -> None:
        ok = copy.deepcopy(self.sample_item)
        ok["metric_refs"] = ["M03"]
        ok["fact_summary"] = "Виручка функції типу 1 помітно скоротилася."
        validate_findings_payload({"findings": [ok]}, self.facts, 1)

        wrong_cat = copy.deepcopy(ok)
        wrong_cat["fact_summary"] = "Виручка функції типу 2 скоротилася."
        with self.assertRaises(ValueError):
            validate_findings_payload({"findings": [wrong_cat]}, self.facts, 1)

    def test_hallucinated_date_rejected(self) -> None:
        bad = copy.deepcopy(self.sample_item)
        bad["fact_summary"] = "Після 2029-12-31 виручка змінилася."
        with self.assertRaises(ValueError):
            validate_findings_payload({"findings": [bad]}, self.facts, 1)

    def test_duplicate_headlines_rejected(self) -> None:
        a = copy.deepcopy(self.sample_item)
        b = copy.deepcopy(self.sample_item)
        with self.assertRaises(ValueError):
            validate_findings_payload({"findings": [a, b]}, self.facts, 2)

    def test_auto_repair_retry_succeeds_and_logs_both_attempts(self) -> None:
        valid_three = []
        for idx, title in enumerate(["Пункт А", "Пункт Б", "Пункт В"], start=1):
            it = copy.deepcopy(self.sample_item)
            it["headline"] = title
            it["fact_summary"] = "Виручка знизилася."
            valid_three.append(it)

        mock_replies = iter([
            json.dumps({"findings": [self.sample_item]}, ensure_ascii=False),  # помилка: 1 замість 3
            json.dumps({"findings": valid_three}, ensure_ascii=False),
        ])
        with tempfile.TemporaryDirectory() as tmp:
            provider = OllamaProvider(log_dir=tmp)
            provider._post_chat = lambda p: {"done": True, "done_reason": "stop", "message": {"content": next(mock_replies)}}
            out = provider.run_structured_task("eda", self.facts, expected_count=3)
            self.assertEqual(out["status"], "live_validated")
            self.assertEqual(out["attempts_used"], 2)
            saved_log = json.loads(Path(out["log_file"]).read_text(encoding="utf-8"))
            self.assertEqual(len(saved_log["attempts"]), 2)
            self.assertIn("validation_error", saved_log["attempts"][0])

    def test_two_failed_attempts_raise_llm_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            provider = OllamaProvider(log_dir=tmp)
            provider._post_chat = lambda p: {"done": True, "done_reason": "stop", "message": {"content": "{}"}}
            with self.assertRaises(AssistantLLMError):
                provider.run_structured_task("eda", self.facts, expected_count=3)

    def test_saved_log_client_rejects_missing_hash(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(AssistantLLMError):
                SavedLogClient(log_dir=tmp).run_structured_task("eda", self.facts)

    def test_sql_guardrail_blocks_mutations_and_executes_select(self) -> None:
        for unsafe in [
            "DROP TABLE payments",
            "DELETE FROM payments WHERE amount_usd < 10",
            "SELECT * FROM payments; DROP TABLE registrations",
            "PRAGMA table_info(payments)",
            "SELECT * FROM payments -- коментар",
        ]:
            with self.subTest(sql=unsafe), self.assertRaises(ValueError):
                validate_readonly_sql(unsafe)

        ds = ProductDataset(
            users=pd.DataFrame({
                "user_id": [1, 2],
                "reg_dt": pd.to_datetime(["2024-04-05", "2024-04-06"]),
                "gender": ["m", "f"],
                "age": [22.0, 30.0],
                "app": ["mobile", "ios"],
                "country_code": ["UA", "US"],
                "country_name": ["Ukraine", "United States"],
            }),
            payments=pd.DataFrame({
                "user_id": [1, 1, 2],
                "pay_dt": pd.to_datetime(["2024-04-06 10:00:00", "2024-04-07 11:00:00", "2024-04-08 12:00:00"]),
                "amount_usd": [5.99, 19.99, 5.99],
                "amount_cents": [599, 1999, 599],
                "feature_type_id": [1, 2, 1],
                "app": ["mobile", "mobile", "ios"],
                "country_code": ["UA", "UA", "US"],
                "country_name": ["Ukraine", "Ukraine", "United States"],
                "payer_type": ["first_payment", "repeat_payment", "first_payment"],
                "cohort_tenure": ["new_reg_le7d", "new_reg_le7d", "new_reg_le7d"],
            }),
            countries=pd.DataFrame({"country_code": ["UA", "US"], "country_name": ["Ukraine", "United States"]}),
            rejected_payments=pd.DataFrame(),
            audit={},
        )
        df_res = execute_readonly_sql(
            ds,
            "SELECT country_code, COUNT(DISTINCT user_id) AS payers, ROUND(SUM(amount_usd), 2) AS rev FROM payments GROUP BY country_code ORDER BY rev DESC;",
        )
        self.assertEqual(list(df_res["country_code"]), ["UA", "US"])
        self.assertEqual(list(df_res["rev"]), [25.98, 5.99])

    def test_nl2sql_compute_only_returns_empty_frame(self) -> None:
        dummy_ds = ProductDataset(pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), {})
        out = nl_to_sql_query("Топ країн", dummy_ds, client=None)
        self.assertEqual(out["status"], "compute_only")


class RealLab3DatasetVerification(unittest.TestCase):
    def test_real_csv_decimal_reconciliation(self) -> None:
        root = Path(__file__).resolve().parents[1]
        ds = load_product_dataset(root / "data")
        kpis = compute_window_kpis(ds.payments, users=ds.users, start="2024-04-05", end="2024-05-10")
        self.assertEqual(len(ds.users), 202382)
        self.assertEqual(len(ds.payments), 11330)
        self.assertEqual(kpis["tx_count"], 11159)
        self.assertEqual(kpis["paying_users"], 7664)
        self.assertEqual(kpis["revenue_usd"], 92240.40)

        # Незалежне підсумовування сирого CSV через точну десяткову арифметику Decimal
        dec_sum = Decimal("0.00")
        with (root / "data" / "payments.csv").open(encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                if "2024-04-05" <= row["pay_dt"][:10] <= "2024-05-10":
                    dec_sum += Decimal(row["amount_usd"])
        self.assertEqual(dec_sum, Decimal("92240.40"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
