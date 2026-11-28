"""Клієнт локального LLM API (Ollama), JSON-схеми, програмна валідація чисел і SQL-запитів."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
import hashlib
import json
import math
import os
import re
import sqlite3
import time

from metrics_engine import (
    ProductDataset,
    execute_readonly_sql,
    validate_readonly_sql,
    write_json_utf8,
)
from prompt_library import (
    ANALYST_SYSTEM_PROMPT,
    NL2SQL_SYSTEM_PROMPT,
    REPAIR_INSTRUCTION,
    TASK_INSTRUCTIONS,
)


class AssistantLLMError(RuntimeError):
    """Помилка зв'язку з мовною моделлю або дворазове непроходження програмної перевірки."""


def build_findings_schema(facts: dict[str, dict[str, Any]], expected_count: int) -> dict[str, Any]:
    """Будує сувору JSON Schema для Ollama Structured Outputs."""
    text_prop = {"type": "string", "minLength": 3, "maxLength": 650}
    item_props = {
        "headline": {"type": "string", "minLength": 3, "maxLength": 220},
        "fact_summary": text_prop,
        "hypothesis_or_insight": text_prop,
        "next_action": text_prop,
        "metric_refs": {
            "type": "array",
            "minItems": 1,
            "maxItems": 6,
            "uniqueItems": True,
            "items": {"type": "string", "enum": list(facts.keys())},
        },
    }
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["findings"],
        "properties": {
            "findings": {
                "type": "array",
                "minItems": expected_count,
                "maxItems": expected_count,
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": list(item_props.keys()),
                    "properties": item_props,
                },
            }
        },
    }


NL2SQL_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["sql_query", "explanation", "caveat"],
    "properties": {
        "sql_query": {"type": "string", "minLength": 10, "maxLength": 1500},
        "explanation": {"type": "string", "minLength": 5, "maxLength": 700},
        "caveat": {"type": "string", "minLength": 5, "maxLength": 700},
    },
}


def _strip_verified_domain_tokens(text: str, cited_labels: list[str]) -> str:
    """Прибирає з тексту дозволені категорійні позначення, підтверджені мітками metric_refs."""
    cleaned = text
    joined_labels = " | ".join(cited_labels)

    # Статистичне правило 1.5*IQR не є грошовою сумою платежу
    if "IQR" in joined_labels.upper():
        cleaned = re.sub(r"\b1[.,]5\s*\*?\s*IQR\b", "IQR_RULE", cleaned, flags=re.IGNORECASE)

    # Ідентифікатори платних функцій feature_type_id=1 / 2 лише за наявності в cited_labels
    for ref_label in cited_labels:
        m_feat = re.search(r"feature_type_id=(\d+)", ref_label)
        if m_feat:
            fid = re.escape(m_feat.group(1))
            cleaned = re.sub(
                r"(?:feature_type_id|типу|тип|типом|функції|функціоналу)\s*[=:#№]?\s*" + fid + r"\b",
                "FEATURE_ID",
                cleaned,
                flags=re.IGNORECASE,
            )

    if "2+ покупок" in joined_labels:
        cleaned = re.sub(r"\b2\+\s*(?:покуп|платеж|транзакц|оплат)\w*", "TIER_2PLUS", cleaned, flags=re.IGNORECASE)
    if "3+ покупок" in joined_labels:
        cleaned = re.sub(r"\b3\+\s*(?:покуп|платеж|транзакц|оплат)\w*", "TIER_3PLUS", cleaned, flags=re.IGNORECASE)
    if "мода №1" in joined_labels:
        cleaned = re.sub(r"мода\s*№?\s*1\b", "MODE_ONE", cleaned, flags=re.IGNORECASE)
    if "мода №2" in joined_labels:
        cleaned = re.sub(r"мода\s*№?\s*2\b", "MODE_TWO", cleaned, flags=re.IGNORECASE)
    if "Топ-10%" in joined_labels:
        cleaned = re.sub(r"(?:Топ|топ)[-\s]?10\s*%", "TOP_DEC_TIER", cleaned)
    if "05.04-10.05" in joined_labels:
        cleaned = cleaned.replace("05.04-10.05", "BASE_WINDOW").replace("05.04–10.05", "BASE_WINDOW")

    return cleaned


def validate_findings_payload(
    payload: Any,
    facts: dict[str, dict[str, Any]],
    expected_count: int,
) -> dict[str, Any]:
    """Програмно перевіряє структуру JSON, посилання metric_refs та відсутність вигаданих чисел."""
    if not isinstance(payload, dict) or set(payload.keys()) != {"findings"}:
        raise ValueError("Корінь JSON має бути об'єктом виключно з ключем 'findings'.")
    findings = payload["findings"]
    if not isinstance(findings, list) or len(findings) != expected_count:
        raise ValueError(f"Очікується рівно {expected_count} елементів у масиві 'findings'.")

    seen_headlines: set[str] = set()
    required_fields = {"headline", "fact_summary", "hypothesis_or_insight", "next_action", "metric_refs"}
    text_fields = required_fields - {"metric_refs"}
    serialized_context = json.dumps(facts, ensure_ascii=False)

    for idx, entry in enumerate(findings, start=1):
        if not isinstance(entry, dict) or set(entry.keys()) != required_fields:
            raise ValueError(f"Пункт #{idx} містить некоректний набір полів.")
        for tf in text_fields:
            val = entry[tf]
            if not isinstance(val, str) or not (3 <= len(val.strip()) <= 650):
                raise ValueError(f"Поле '{tf}' у пункті #{idx} порожнє або перевищує ліміт довжини.")

        refs = entry["metric_refs"]
        if not isinstance(refs, list) or not (1 <= len(refs) <= 6):
            raise ValueError(f"Пункт #{idx} повинен містити від 1 до 6 кодів у 'metric_refs'.")
        if len(set(refs)) != len(refs):
            raise ValueError(f"У пункті #{idx} задубльовано коди 'metric_refs'.")
        for code in refs:
            if not isinstance(code, str) or code not in facts:
                raise ValueError(f"Пункт #{idx} посилається на неіснуючий код факту '{code}'.")

        allowed_nums: list[float] = []
        cited_labels: list[str] = []
        for code in refs:
            fact_obj = facts[code]
            cited_labels.append(str(fact_obj.get("label", "")))
            fval = fact_obj.get("value")
            if isinstance(fval, (int, float)) and not isinstance(fval, bool) and math.isfinite(fval):
                allowed_nums.extend([float(fval), round(float(fval), 2)])

        for tf in text_fields:
            probe = _strip_verified_domain_tokens(entry[tf], cited_labels)

            # Перевірка дат формату YYYY-MM-DD
            for dt_token in re.findall(r"\b\d{4}-\d{2}-\d{2}\b", probe):
                if dt_token not in serialized_context:
                    raise ValueError(f"Пункт #{idx} ({tf}) містить непідтверджену дату {dt_token}.")
                probe = probe.replace(dt_token, "DATE_OK")

            # Вилучаємо коди M01..M99 лише для того, щоб окремо відхилити пряме вставлення кодів або перевірити числа
            if re.search(r"\bM\d{2,3}\b", probe):
                raise ValueError(
                    f"Пункт #{idx} ({tf}) містить службовий код факту Mxx у тексті; залиш коди лише в metric_refs."
                )

            for num_str in re.findall(r"(?<![A-Za-zА-Яа-яІіЇїЄєҐґ0-9_])[-+]?\d+(?:[.,]\d+)?", probe):
                parsed = float(num_str.replace(",", "."))
                if not any(math.isclose(abs(parsed), abs(allowed), rel_tol=0.0, abs_tol=1e-4) for allowed in allowed_nums):
                    matching_codes = [
                        k for k, v in facts.items()
                        if isinstance(v.get("value"), (int, float))
                        and not isinstance(v.get("value"), bool)
                        and math.isfinite(v["value"])
                        and math.isclose(abs(parsed), abs(round(float(v["value"]), 2)), rel_tol=0.0, abs_tol=1e-4)
                    ]
                    allowed_exact = sorted({round(x, 2) for x in allowed_nums})
                    if matching_codes:
                        hint = (
                            f"Це число належить коду {matching_codes}, який ти забув додати до metric_refs {refs}. "
                            f"Додай {matching_codes[0]} у metric_refs цього пункту або прибери число '{num_str}' із тексту."
                        )
                    else:
                        hint = (
                            f"Точні числа твоїх поточних metric_refs {refs}: {allowed_exact}. "
                            f"Заміни '{num_str}' на точне значення без округлення до цілих або повністю прибери цифри з речення."
                        )
                    raise ValueError(
                        f"Число '{num_str}' у полі '{tf}' (пункт #{idx}) не підтверджене metric_refs {refs}. {hint}"
                    )

        norm_head = entry["headline"].strip().casefold()
        if norm_head in seen_headlines:
            raise ValueError(f"Задубльований заголовок пункту: '{entry['headline']}'.")
        seen_headlines.add(norm_head)

    return payload


def _facts_fingerprint(facts: dict[str, Any]) -> str:
    canonical = json.dumps(facts, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _question_fingerprint(question: str) -> str:
    norm = " ".join(question.strip().lower().split())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


class OllamaProvider:
    """HTTP-клієнт до локального сервера Ollama зі структурованим виводом і журналюванням спроб."""

    def __init__(
        self,
        model: str | None = None,
        base_url: str = "http://127.0.0.1:11434",
        timeout: int = 240,
        log_dir: str | Path = "results/llm_runs",
        temperature: float = 0.1,
    ) -> None:
        self.model = model or os.getenv("OLLAMA_MODEL", "gemma3:4b")
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.log_dir = Path(log_dir)
        self.temperature = temperature

    def _post_chat(self, payload: dict[str, Any]) -> dict[str, Any]:
        req = Request(
            url=f"{self.base_url}/api/chat",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urlopen(req, timeout=self.timeout) as resp:
                return json.load(resp)
        except HTTPError as err:
            body = err.read().decode("utf-8", errors="replace")[:450]
            raise AssistantLLMError(
                f"Помилка Ollama HTTP {err.code}: {body}. Перевірте наявність моделі командою `ollama list`."
            ) from err
        except (URLError, TimeoutError, OSError) as err:
            raise AssistantLLMError(
                "Локальний сервер Ollama недоступний за адресою "
                f"{self.base_url}. Запустіть Ollama (`ollama serve`) та переконайтеся, що модель завантажена."
            ) from err

    def run_structured_task(
        self,
        task_name: str,
        facts: dict[str, dict[str, Any]],
        expected_count: int | None = None,
    ) -> dict[str, Any]:
        if task_name not in TASK_INSTRUCTIONS or not facts:
            raise ValueError("Невідомий тип аналітичної задачі або порожній реєстр фактів.")
        count = expected_count or (6 if task_name == "hypotheses" else 3 if task_name == "eda" else 4)
        schema = build_findings_schema(facts, count)

        user_prompt = (
            f"{TASK_INSTRUCTIONS[task_name]}\n\n"
            f"METRICS_REGISTRY:\n{json.dumps(facts, ensure_ascii=False)}\n\n"
            f"Поверни JSON з ключем findings із рівно {count} елементів. "
            "Поля кожного елемента: headline, fact_summary, hypothesis_or_insight, next_action, metric_refs."
        )
        messages: list[dict[str, str]] = [
            {"role": "system", "content": ANALYST_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]
        options: dict[str, Any] = {
            "temperature": self.temperature,
            "seed": 42,
            "repeat_penalty": 1.12,
            "num_ctx": 12288,
            "num_predict": 4096,
        }
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "format": schema,
            "options": options,
            "keep_alive": "5m",
        }
        if self.model.startswith("qwen3"):
            payload["think"] = False

        attempts: list[dict[str, Any]] = []
        t0 = time.monotonic()
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        log_path = self.log_dir / f"{stamp}_{task_name}.json"
        log_entry: dict[str, Any] = {
            "task": task_name,
            "model": self.model,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "facts_sha256": _facts_fingerprint(facts),
            "expected_count": count,
            "system_prompt": ANALYST_SYSTEM_PROMPT,
            "user_prompt": user_prompt,
            "facts": facts,
            "attempts": attempts,
        }

        try:
            max_attempts = 3
            for attempt_idx in range(max_attempts):
                raw_resp = self._post_chat(payload)
                raw_text = raw_resp.get("message", {}).get("content", "")
                attempt_info: dict[str, Any] = {
                    "attempt": attempt_idx + 1,
                    "raw_content": raw_text,
                    "prompt_eval_count": raw_resp.get("prompt_eval_count"),
                    "eval_count": raw_resp.get("eval_count"),
                    "done_reason": raw_resp.get("done_reason"),
                }
                attempts.append(attempt_info)

                try:
                    if not raw_resp.get("done") or raw_resp.get("done_reason") == "length":
                        raise ValueError(
                            "Генерацію обірвано за лімітом довжини. Пиши стисліше: по 1 короткому реченню на кожне поле без цифр у тексті."
                        )
                    parsed_json = json.loads(raw_text)
                    validated = validate_findings_payload(parsed_json, facts, count)
                except (ValueError, TypeError) as val_err:
                    attempt_info["validation_error"] = str(val_err)
                    if attempt_idx == max_attempts - 1:
                        raise AssistantLLMError(
                            f"Відповідь LLM після {max_attempts} спроб не пройшла програмний контроль: {val_err}"
                        ) from val_err
                    messages.extend([
                        {"role": "assistant", "content": raw_text},
                        {"role": "user", "content": REPAIR_INSTRUCTION + str(val_err)},
                    ])
                    continue

                log_entry["status"] = "validated"
                log_entry["validated_response"] = validated
                return {
                    "status": "live_validated",
                    "model": self.model,
                    "task": task_name,
                    "facts": facts,
                    "findings": validated["findings"],
                    "attempts_used": attempt_idx + 1,
                    "log_file": str(log_path),
                    "audit_note": (
                        "Структуру JSON та числову відповідність реєстру Mxx перевірено програмно. "
                        "Причинно-наслідкову логіку обов'язково верифікує аналітик."
                    ),
                }
        except Exception as exc:
            log_entry["status"] = "failed"
            log_entry["error"] = str(exc)
            raise
        finally:
            log_entry["elapsed_sec"] = round(time.monotonic() - t0, 3)
            write_json_utf8(log_entry, log_path)

        raise AssistantLLMError("Неочікуване завершення циклу запитів до LLM.")

    def run_nl2sql(self, question: str, dataset: ProductDataset, max_rows: int = 15) -> dict[str, Any]:
        if not question or not question.strip():
            raise ValueError("Запитання природною мовою не може бути порожнім.")

        user_prompt = (
            f"Запитання аналітика: {question.strip()}\n"
            "Побудуй один безпечний SELECT-запит у діалекті SQLite та поверни JSON зі полями sql_query, explanation, caveat."
        )
        messages: list[dict[str, str]] = [
            {"role": "system", "content": NL2SQL_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "format": NL2SQL_RESPONSE_SCHEMA,
            "options": {"temperature": 0.0, "seed": 42, "num_ctx": 4096, "num_predict": 1200},
            "keep_alive": "5m",
        }
        if self.model.startswith("qwen3"):
            payload["think"] = False

        attempts: list[dict[str, Any]] = []
        t0 = time.monotonic()
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        log_path = self.log_dir / f"{stamp}_nl2sql.json"
        q_hash = _question_fingerprint(question)
        log_entry: dict[str, Any] = {
            "task": "nl2sql",
            "model": self.model,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "question": question.strip(),
            "question_sha256": q_hash,
            "system_prompt": NL2SQL_SYSTEM_PROMPT,
            "user_prompt": user_prompt,
            "attempts": attempts,
        }

        try:
            for attempt_idx in range(2):
                raw_resp = self._post_chat(payload)
                raw_text = raw_resp.get("message", {}).get("content", "")
                attempt_info: dict[str, Any] = {
                    "attempt": attempt_idx + 1,
                    "raw_content": raw_text,
                    "prompt_eval_count": raw_resp.get("prompt_eval_count"),
                    "eval_count": raw_resp.get("eval_count"),
                    "done_reason": raw_resp.get("done_reason"),
                }
                attempts.append(attempt_info)

                if not raw_resp.get("done") or raw_resp.get("done_reason") == "length":
                    raise AssistantLLMError("Генерацію SQL обірвано за лімітом токенів.")

                try:
                    parsed = json.loads(raw_text)
                    if not isinstance(parsed, dict) or set(parsed.keys()) != {"sql_query", "explanation", "caveat"}:
                        raise ValueError("JSON повинен містити рівно ключі sql_query, explanation, caveat.")
                    safe_sql = validate_readonly_sql(parsed["sql_query"])
                    df_res = execute_readonly_sql(dataset, safe_sql, max_rows=max_rows)
                    if len(df_res) <= 1 and re.search(r"\b(топ|порівняй|розріз|країн|платформ)\w*", question, flags=re.IGNORECASE):
                        raise ValueError(
                            "Запит повернув лише 1 рядок замість групованої таблиці. Додай коректний GROUP BY за виміром без зайвих підзапитів."
                        )
                except (ValueError, TypeError, sqlite3.Error, Exception) as sql_err:
                    if isinstance(sql_err, AssistantLLMError):
                        raise
                    attempt_info["validation_error"] = str(sql_err)
                    if attempt_idx == 1:
                        raise AssistantLLMError(
                            f"Не вдалося згенерувати коректний read-only SQL після 2 спроб: {sql_err}"
                        ) from sql_err
                    messages.extend([
                        {"role": "assistant", "content": raw_text},
                        {"role": "user", "content": REPAIR_INSTRUCTION + str(sql_err)},
                    ])
                    continue

                validated_sql_pack = {
                    "sql_query": safe_sql,
                    "explanation": parsed["explanation"].strip(),
                    "caveat": parsed["caveat"].strip(),
                }
                log_entry["status"] = "validated"
                log_entry["validated_response"] = validated_sql_pack
                log_entry["preview_rows"] = df_res.to_dict("records")
                return {
                    "status": "live_validated",
                    "model": self.model,
                    "question": question.strip(),
                    "sql_query": safe_sql,
                    "explanation": validated_sql_pack["explanation"],
                    "caveat": validated_sql_pack["caveat"],
                    "dataframe": df_res,
                    "attempts_used": attempt_idx + 1,
                    "log_file": str(log_path),
                }
        except Exception as exc:
            log_entry["status"] = "failed"
            log_entry["error"] = str(exc)
            raise
        finally:
            log_entry["elapsed_sec"] = round(time.monotonic() - t0, 3)
            write_json_utf8(log_entry, log_path)

        raise AssistantLLMError("Неочікуване завершення генерації SQL.")


class SavedLogClient:
    """Відтворює автентичні верифіковані запуски LLM за збігом моделі, промпту та SHA-256 фактів."""

    def __init__(self, model: str = "gemma3:4b", log_dir: str | Path = "results/llm_runs") -> None:
        self.model = model
        self.log_dir = Path(log_dir)

    def run_structured_task(
        self,
        task_name: str,
        facts: dict[str, dict[str, Any]],
        expected_count: int | None = None,
    ) -> dict[str, Any]:
        count = expected_count or (6 if task_name == "hypotheses" else 3 if task_name == "eda" else 4)
        f_hash = _facts_fingerprint(facts)
        for path in sorted(self.log_dir.glob(f"*_{task_name}.json"), reverse=True):
            rec = json.loads(path.read_text(encoding="utf-8"))
            if (
                rec.get("status") == "validated"
                and rec.get("model") == self.model
                and rec.get("facts_sha256") == f_hash
                and rec.get("system_prompt") == ANALYST_SYSTEM_PROMPT
            ):
                checked = validate_findings_payload(rec["validated_response"], facts, count)
                return {
                    "status": "saved_validated",
                    "model": self.model,
                    "task": task_name,
                    "facts": facts,
                    "findings": checked["findings"],
                    "attempts_used": len(rec.get("attempts", [])),
                    "log_file": str(path),
                    "original_utc": rec.get("created_utc"),
                    "elapsed_sec": rec.get("elapsed_sec"),
                    "audit_note": (
                        "Відтворено збережену справжню відповідь локальної моделі із перевіркою SHA-256 фактів і промпту."
                    ),
                }
        raise AssistantLLMError(
            f"У каталозі {self.log_dir} не знайдено підтвердженого журналу для задачі '{task_name}' "
            f"(модель {self.model}, SHA-256={f_hash[:12]}...). Запустіть режим MODE='live'."
        )

    def run_nl2sql(self, question: str, dataset: ProductDataset, max_rows: int = 15) -> dict[str, Any]:
        q_hash = _question_fingerprint(question)
        for path in sorted(self.log_dir.glob("*_nl2sql.json"), reverse=True):
            rec = json.loads(path.read_text(encoding="utf-8"))
            if (
                rec.get("status") == "validated"
                and rec.get("model") == self.model
                and rec.get("question_sha256") == q_hash
                and rec.get("system_prompt") == NL2SQL_SYSTEM_PROMPT
            ):
                pack = rec["validated_response"]
                safe_sql = validate_readonly_sql(pack["sql_query"])
                df_res = execute_readonly_sql(dataset, safe_sql, max_rows=max_rows)
                return {
                    "status": "saved_validated",
                    "model": self.model,
                    "question": question.strip(),
                    "sql_query": safe_sql,
                    "explanation": pack["explanation"],
                    "caveat": pack["caveat"],
                    "dataframe": df_res,
                    "attempts_used": len(rec.get("attempts", [])),
                    "log_file": str(path),
                    "original_utc": rec.get("created_utc"),
                    "elapsed_sec": rec.get("elapsed_sec"),
                }
        raise AssistantLLMError(
            f"Не знайдено збереженого NL-to-SQL запиту для питання '{question}' (модель {self.model}). "
            "Виконайте запуск із MODE='live'."
        )
