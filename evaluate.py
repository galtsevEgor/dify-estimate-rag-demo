"""Score ranked retrieval separately from saved, fully rendered Chatflow answers."""
import csv
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
NEGATIVES = [
    "Монтаж труб отопления", "Демонтаж старого ламината", "Стяжка толщиной 100 мм",
    "Малярные работы по потолку", "Штукатурка наружных стен фасада",
    "Установка деревянного плинтуса", "Прокладка кабеля в стене", "Укладка линолеума",
    "Найди EST-999", "Кровля из металлочерепицы",
]


def catalog():
    rows = {}
    for path in sorted((ROOT / "data").glob("*.csv")):
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                if row["code"] in rows:
                    raise ValueError("Duplicate reference code")
                rows[row["code"]] = dict(row, source=path.name)
    return rows


def extended_cases():
    cases = []
    with (ROOT / "queries.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            code = row.pop("code")
            cases.append((f"exact_code/{code}", f"Найди {code}", code))
            cases.extend((f"{group}/{code}", query, code) for group, query in row.items())
    cases.extend((f"negative/{i}", q, None) for i, q in enumerate(NEGATIVES, 1))
    if ({code for _, _, code in cases if code} != set(catalog())
            or len({q.strip().casefold() for _, q, _ in cases}) != len(cases)
            or len({case for case, _, _ in cases}) != len(cases)):
        raise ValueError("Check coverage and duplicate cases in queries.csv")
    return cases


def retrieval_metrics(results):
    ranks = [r["expected_rank"] for r in results if r["expected_code"]]
    negatives = [r for r in results if not r["expected_code"]]
    groups = {}
    for row in results:
        key = row["case"].split("/")[0]
        counts = groups.setdefault(key, {"passed": 0, "total": 0})
        counts["total"] += 1
        counts["passed"] += int(row["passed"])
    return {
        "hit_at_1": mean(rank == 1 for rank in ranks) if ranks else None,
        "hit_at_k": mean(rank is not None for rank in ranks) if ranks else None,
        "mrr_at_k": mean(1 / rank if rank else 0 for rank in ranks) if ranks else None,
        "negative_abstention": mean(not r["rankings"] for r in negatives) if negatives else None,
        "by_group": groups,
    }


def score_answers(records, expected_cases):
    by_case = {r["case"]: r for r in records}
    expected_ids = {case for case, _, _ in expected_cases}
    if len(by_case) != len(records) or set(by_case) != expected_ids:
        raise ValueError("Incomplete, duplicate or unknown cases")
    prices = catalog()
    errors = []
    for case, query, code in expected_cases:
        record = by_case[case]
        answer = "В сметах не найдено"
        provenance_ok = record["sources"] == []
        if code:
            row = prices[code]
            # sources lists retrieved candidates, while answer cites the selected row.
            provenance_ok = row["source"] in record["sources"]
            answer = (f"**{code}** · {row['description']}\n\n- Единица: {row['unit']}"
                      f"\n- Количество: {row['quantity']}\n- Цена за единицу: {row['unit_price']}"
                      f"\n- Источник: `{row['source']}`")
        if (record["query"] != query or record["status"] != "succeeded" or record.get("error")
                or record["answer"].strip() != answer or not provenance_ok):
            errors.append(case)
    return {"total": len(records), "passed": len(records) - len(errors), "failed": errors}


if __name__ == "__main__":
    from demo import CASES
    answers = json.loads((ROOT / "chatflow-results.json").read_text(encoding="utf-8"))
    summary = score_answers(answers, CASES)
    print(json.dumps(summary))
    raise SystemExit(int(bool(summary["failed"])))
