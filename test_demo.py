#!/usr/bin/env python3
"""Offline unit tests for dify-estimate-rag-demo."""

import argparse
import json
import re
import tempfile
import unittest
from pathlib import Path

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None

import demo

ROOT = Path(__file__).resolve().parent
RECORD_RE = re.compile(
    r"^code: EST-\d+ \| work: .+ \| unit: .+ \| qty: .+ \| price: .+ \| source: .+\.csv$"
)


class FakeClient:
    def __init__(self, handler):
        self.handler = handler
        self.calls = []

    def request(self, method, path, payload=None):
        self.calls.append((method, path, payload))
        return self.handler(method, path, payload)


def make_test_args(output_path=None, exact_fallback="none"):
    return argparse.Namespace(
        dataset_id="ds-test-1",
        threshold=demo.SEMANTIC_THRESHOLD,
        top_k=3,
        output=output_path,
        exact_method="full_text_search",
        exact_fallback=exact_fallback,
    )


class DemoUnitTests(unittest.TestCase):
    def test_extended_suite_and_retrieval_metrics(self):
        from evaluate import extended_cases, retrieval_metrics
        suite = extended_cases()
        self.assertEqual(len(suite), 50)
        self.assertEqual(sum(not code for _, _, code in suite), 10)
        self.assertEqual(sum(case.startswith("exact_code/") for case, _, _ in suite), 10)
        ranks = [1, 2, None, None]
        report = retrieval_metrics([
            dict(case=str(i), passed=i in [0, 3], expected_code="EST-101" if i < 3 else None,
                 expected_rank=rank, rankings=[] if not rank else [{}])
            for i, rank in enumerate(ranks)
        ])
        self.assertEqual(report["hit_at_1"], 1/3)
        self.assertEqual(report["hit_at_k"], 2/3)
        self.assertEqual(report["mrr_at_k"], 0.5)
        self.assertEqual(report["negative_abstention"], 1)

    def test_saved_answers_checked_against_csv_and_labels(self):
        from evaluate import score_answers
        records = json.loads((ROOT / "chatflow-results.json").read_text(encoding="utf-8"))
        self.assertEqual(score_answers(records, demo.CASES)["passed"], 5)
        with self.assertRaises(ValueError):
            score_answers(records[:-1], demo.CASES)
        records[0]["answer"] = records[0]["answer"].replace("185.50", "185.51")
        records[1]["sources"] = ["wrong.csv"]
        records[-1]["answer"] = "EST-201"
        self.assertEqual(score_answers(records, demo.CASES)["passed"], 2)

    def test_load_inputs_synthetic_csvs(self):
        documents = demo.load_inputs(ROOT / "data")
        self.assertEqual([doc["name"] for doc in documents], ["estimate_floors.csv", "estimate_walls.csv"])
        records = []
        for doc in documents:
            parts = doc["text"].split("\n\n")
            records.extend(parts)
            for line in parts:
                self.assertRegex(line, RECORD_RE)
                self.assertTrue(line.endswith(f"source: {doc['name']}"))
        self.assertEqual(len(records), 10)

    def test_load_inputs_validation_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad_headers_dir = Path(tmp) / "bad_headers"
            bad_headers_dir.mkdir()
            (bad_headers_dir / "bad.csv").write_text("id,name\n1,test\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                demo.load_inputs(bad_headers_dir)

            empty_field_dir = Path(tmp) / "empty_field"
            empty_field_dir.mkdir()
            (empty_field_dir / "empty.csv").write_text(
                "code,description,unit,quantity,unit_price\nEST-901,,m2,10,100\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                demo.load_inputs(empty_field_dir)

            dup_dir = Path(tmp) / "dup_codes"
            dup_dir.mkdir()
            csv_row = "code,description,unit,quantity,unit_price\nEST-901,Work A,m2,10,100\n"
            (dup_dir / "a.csv").write_text(csv_row, encoding="utf-8")
            (dup_dir / "b.csv").write_text(csv_row, encoding="utf-8")
            with self.assertRaises(ValueError):
                demo.load_inputs(dup_dir)

    def test_retrieval_models_and_check_status(self):
        model = demo.retrieval_model("semantic_search", 3, 0.60, True)
        self.assertEqual(model["search_method"], "semantic_search")
        self.assertEqual(model["top_k"], 3)
        self.assertTrue(model["score_threshold_enabled"])

        wf_model = demo.workflow_retrieval_model()
        self.assertEqual(wf_model["search_method"], "hybrid_search")
        self.assertEqual(wf_model["top_k"], 3)
        self.assertEqual(wf_model["score_threshold"], 0.45)
        self.assertEqual(wf_model["weights"]["vector_setting"]["vector_weight"], 0.85)
        self.assertEqual(wf_model["weights"]["keyword_setting"]["keyword_weight"], 0.15)

        demo.check_status([{"name": "ok.csv", "indexing_status": "completed"}])
        for bad_status in ("error", "paused", "stopped"):
            with self.assertRaises(RuntimeError):
                demo.check_status([{"name": "bad.csv", "indexing_status": bad_status, "error": "boom"}])

    def test_eval_runner_happy_path_and_output_file(self):
        by_query = {query: expected for _, query, expected in demo.CASES}

        def handler(_method, _path, payload):
            expected = by_query[payload["query"]]
            if expected is None:
                return {"records": []}
            return {
                "records": [
                    {
                        "score": 0.72,
                        "segment": {
                            "content": f"code: {expected} | work: Synthetic work | unit: m2 | qty: 10 | price: 100 | source: test.csv",
                            "document": {"name": "test.csv"},
                            "document_id": "doc-1",
                        },
                    }
                ]
            }

        with tempfile.TemporaryDirectory() as tmp:
            out_file = Path(tmp) / "report.json"
            code = demo.test(FakeClient(handler), make_test_args(output_path=out_file))
            self.assertEqual(code, 0)
            report = json.loads(out_file.read_text(encoding="utf-8"))
            self.assertEqual(report["passed"], 5)
            self.assertEqual(report["total"], 5)
            self.assertEqual(len(report["results"]), 5)

    def test_eval_runner_exact_fallback_and_negative_failure(self):
        def fallback_handler(_method, _path, payload):
            method = payload["retrieval_model"]["search_method"]
            if payload["query"] == "Найди EST-101" and method == "full_text_search":
                raise demo.ApiError(400, "full_text_search unsupported")
            expected = next(exp for _, q, exp in demo.CASES if q == payload["query"])
            if expected is None:
                return {"records": []}
            return {
                "records": [
                    {
                        "score": 0.81,
                        "segment": {
                            "content": f"code: {expected} | work: Work | unit: m2 | qty: 1 | price: 10 | source: s.csv",
                            "document": {"name": "s.csv"},
                            "document_id": "doc-1",
                        },
                    }
                ]
            }

        with tempfile.TemporaryDirectory() as tmp:
            out_file = Path(tmp) / "fallback.json"
            code = demo.test(
                FakeClient(fallback_handler),
                make_test_args(output_path=out_file, exact_fallback="semantic_search"),
            )
            self.assertEqual(code, 0)
            report = json.loads(out_file.read_text(encoding="utf-8"))
            exact_res = report["results"][0]
            self.assertEqual(exact_res["requested_method"], "full_text_search")
            self.assertEqual(exact_res["actual_method"], "semantic_search")
            self.assertIn("400", exact_res["fallback_reason"])

        def negative_hit_handler(_method, _path, payload):
            return {
                "records": [
                    {
                        "score": 0.65,
                        "segment": {
                            "content": "code: EST-101 | work: Wrong hit | unit: m2 | qty: 1 | price: 10 | source: s.csv",
                            "document": {"name": "s.csv"},
                            "document_id": "doc-1",
                        },
                    }
                ]
            }

        self.assertEqual(demo.test(FakeClient(negative_hit_handler), make_test_args()), 1)

    def test_committed_results_snapshots(self):
        retrieval = json.loads((ROOT / "retrieval-results.json").read_text(encoding="utf-8"))
        self.assertEqual(retrieval["passed"], 5)
        self.assertEqual(retrieval["total"], 5)
        self.assertTrue(all(item["passed"] for item in retrieval["results"]))

        chatflow = json.loads((ROOT / "chatflow-results.json").read_text(encoding="utf-8"))
        self.assertEqual(len(chatflow), 5)
        negative = next(item for item in chatflow if item["case"] == "negative")
        self.assertEqual(negative["answer"], "В сметах не найдено")

    @unittest.skipIf(yaml is None, "PyYAML is required to parse estimate-chatflow.yml")
    def test_chatflow_python_code_node(self):
        workflow_doc = yaml.safe_load((ROOT / "estimate-chatflow.yml").read_text(encoding="utf-8"))
        nodes = workflow_doc["workflow"]["graph"]["nodes"]
        self.assertEqual(len(nodes), 5)

        code_node = next(node for node in nodes if node["id"] == "4")
        self.assertEqual(code_node["data"]["type"], "code")
        self.assertEqual(code_node["data"]["code_language"], "python3")

        namespace = {}
        exec(code_node["data"]["code"], namespace)
        node_main = namespace["main"]

        sample_rows = [
            {
                "content": (
                    "code: EST-101 | work: Штукатурка внутренних кирпичных стен цементно-песчаным раствором слоем 20 мм"
                    " | unit: m2 | qty: 120.0 | price: 185.50 | source: estimate_walls.csv"
                )
            }
        ]
        matched = node_main(sample_rows, "Найди EST-101", "EST-101")
        self.assertEqual(
            matched["text"],
            "**EST-101** · Штукатурка внутренних кирпичных стен цементно-песчаным раствором слоем 20 мм\n\n"
            "- Единица: m2\n"
            "- Количество: 120.0\n"
            "- Цена за единицу: 185.50\n"
            "- Источник: `estimate_walls.csv`",
        )

        empty_res = node_main([], "Монтаж медных труб отопления диаметром 22 мм", "NONE")
        self.assertEqual(empty_res["text"], "В сметах не найдено")

        unmatched_res = node_main([{"content": "invalid payload"}], "Монтаж медных труб", "NONE")
        self.assertEqual(unmatched_res["text"], "В сметах не найдено")


if __name__ == "__main__":
    unittest.main()
