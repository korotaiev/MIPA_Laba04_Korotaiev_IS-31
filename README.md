# AI-асистент продуктового аналітика

**Лабораторна робота № 4** з дисципліни «Методи та інструменти продуктової аналітики»  
**Виконав:** Коротаєв Михайло Олександрович, група ІС-31

Інструмент автоматизує ключову рутину продуктового аналітика на реальних даних мобільного застосунку з ЛР № 3 (`202 382` реєстрації, `11 330` платежів, `253` країни). Усі числові метрики, когортні ознаки та сегментація *Power Users* обчислюються детерміновано в **Pandas** у цілих центах (`int64`), а локальна модель **Gemma 3 4B (`gemma3:4b`)** через **Ollama HTTP API** генерує структуровані пояснення (JSON Schema), продуктові гіпотези та прозорі read-only SQL-запити.

Ідентифікатори користувачів (`user_id`) не передаються до LLM. Кожна відповідь моделі проходить програмний контроль структури, посилань на реєстр фактів `M01..Mxx` та точності цифр із циклом автоматичного виправлення (`REPAIR_INSTRUCTION`), а повна історія ітерацій промптів задокументована у [`prompts.md`](prompts.md).

## Реалізовані функції (`assistant_tools.py`)

1. **`auto_eda(csv_or_df, client)`** — автоматичний профіль таблиці (типи, пропуски, дискретні тарифи `5.99$` / `19.99$`, статистичний поріг `1.5×IQR`) та AI-інтерпретація якості даних.
2. **`explain_metric_drop(payments, base_period, target_period, metric, client)`** — декомпозиція зміни виручки між вирівняними інтервалами Пн–Пт у 4 розрізах (`app`, `payer_type`, `feature_type_id`, `country_code`) з поясненням драйверів.
3. **`suggest_hypotheses(payments, users, shift, power_stats, client)`** — генерація 6 перевірюваних гіпотез на базі декомпозиції спаду, концентрації *Power Users* та каналів.
4. **`nl_to_sql_query(question, dataset, client)`** — переклад запитання українською мовою у видимий `SELECT`-запит SQLite із захистом `validate_readonly_sql` та `PRAGMA query_only = ON`.
5. **`executive_summary(payments, users, shift, power_stats, client)`** — стислий 4-блочний звіт для продакт-менеджера та CEO.

## Демонстрація на реальних даних

За вирівняні робочі п'ятиденки (`29.04–03.05` проти `06.05–10.05.2024`) виручка змінилася з **19 425,64** до **17 991,01 USD** (**−1 434,63 USD / −7,39%**). Основний внесок сформували платформа `mobile` (**−830,51 USD**) та первинні покупки `first_payment` (**−1 082,90 USD**, 75,48% спаду), тоді як Україна (**+487,45 USD**) і США (**+486,48 USD**) показали зростання.

![Декомпозиція зміни виручки у 4 розрізах](results/anomaly_4way_decomposition.png)

Приклад роботи функції **Natural Language to SQL**:

```python
res = nl_to_sql_query(
    "Покажи топ-8 країн за загальною виручкою у період з 2024-04-05 по 2024-05-10 із кількістю унікальних платників та середнім чеком.",
    dataset,
    client=SavedLogClient(model="gemma3:4b"),
)
```
Згенерований та перевірений SQL:
```sql
SELECT country_code, country_name, ROUND(SUM(amount_usd), 2) AS revenue_usd,
       COUNT(DISTINCT user_id) AS paying_users, ROUND(AVG(amount_usd), 2) AS avg_check_usd
FROM payments
WHERE pay_date BETWEEN '2024-04-05' AND '2024-05-10'
GROUP BY country_code, country_name
ORDER BY revenue_usd DESC LIMIT 8
```

Повні результати всіх 5 функцій разом із критичним розбором помилок LLM збережено у виконаному ноутбуці **`Лабораторна_4_Коротаєв_ІС-31.ipynb`**:

![Виконаний ноутбук у JupyterLab](results/jupyter_notebook_demo.png)

## Інструкція із запуску

```powershell
python -m pip install -r requirements.txt
python -m jupyterlab
```

Відкрийте `Лабораторна_4_Коротаєв_ІС-31.ipynb` та виконайте **Kernel → Restart Kernel and Run All Cells**.

| Режим (`MODE`) | Призначення |
|---|---|
| `"saved"` *(за замовчуванням)* | Перераховує метрики та SQL у Python і відтворює збережені справжні відповіді `gemma3:4b` із `results/llm_runs/` після перевірки `SHA-256`. Працює одразу після `git clone` без запуску LLM. |
| `"live"` | Виконує нові запити до локального сервера Ollama (`http://127.0.0.1:11434`). |
| `"compute"` | Тільки розрахунки Pandas без виклику мовної моделі. |

**Для нових live-запусків (API-ключ не потрібен):** встановіть [Ollama](https://ollama.com/download/windows), виконайте `ollama serve` та `ollama pull gemma3:4b`, після чого встановіть `MODE = "live"` або скористайтеся CLI:

```powershell
python run_demo.py --mode saved
python run_demo.py --mode live --model gemma3:4b
python run_demo.py --mode live --ask "Покажи топ-5 країн за середнім чеком"
python -m unittest discover -s tests -v
```

## Склад репозиторію та технології

- `metrics_engine.py`, `ai_client.py`, `prompt_library.py`, `assistant_tools.py`, `charts.py`, `run_demo.py` — модулі асистента та CLI.
- `Лабораторна_4_Коротаєв_ІС-31.ipynb` — виконаний ноутбук-демонстрація.
- `prompts.md` — повна документація промптів, JSON Schema та 4 ітерацій.
- `tests/test_toolkit.py` — 24 модульні тести `unittest`.
- `data/` — вихідні CSV з ЛР № 3 (`registrations.csv`, `payments.csv`, `country_info_dict.csv`).
- `results/` — графіки візуалізації, скріншоти та верифіковані журнали `llm_runs/`.

**Технології:** Python 3.12+/3.13, Pandas, NumPy, Matplotlib, SQLite3 (`stdlib`), `urllib.request` (`stdlib`), JupyterLab, `unittest`, Ollama (`gemma3:4b`).
