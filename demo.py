#!/usr/bin/env python3
"""Small, stdlib-only Dify 1.20 knowledge retrieval demo. No LLM answers."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


PROVIDER = "langgenius/ollama/ollama"
MODEL = "bge-m3"
SEMANTIC_THRESHOLD = 0.60
HEADERS = ["code", "description", "unit", "quantity", "unit_price"]
CASES = [
    ("exact_code", "Найди EST-101", "EST-101"),
    ("informal", "Нужно поштукатурить кирпичную стену внутри цементным раствором, слой два сантиметра", "EST-101"),
    ("near_neighbor_thickness", "Стяжка из цемента и песка толщиной 6 см", "EST-205"),
    ("near_neighbor_surface", "Положить керамогранит на пол на клей", "EST-203"),
    ("negative", "Монтаж медных труб отопления диаметром 22 мм", None),
]


class ApiError(RuntimeError):
    def __init__(self, status, message):
        super().__init__(f"Dify HTTP {status}: {message}")
        self.status = status


class Client:
    def __init__(self, base_url, key, timeout=120):
        self.base_url = base_url.rstrip("/")
        self.key = key
        self.timeout = timeout

    def request(self, method, path, payload=None):
        body = None if payload is None else json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = Request(self.base_url + path, data=body, method=method, headers={
            "Authorization": "Bearer " + self.key,
            "Content-Type": "application/json",
        })
        try:
            with urlopen(request, timeout=self.timeout) as response:
                return json.load(response)
        except HTTPError as exc:
            message = exc.read().decode("utf-8", errors="replace").replace(self.key, "[REDACTED]")
            raise ApiError(exc.code, message) from None
        except URLError as exc:
            raise RuntimeError(f"Cannot reach Dify at {self.base_url}: {exc.reason}") from None

    def listing(self, path):
        page = 1
        while True:
            response = self.request("GET", path + "?" + urlencode({"page": page, "limit": 100}))
            yield from response.get("data", [])
            if not response.get("has_more", False):
                return
            page += 1


def retrieval_model(method, top_k, threshold, enabled=True):
    return {
        "search_method": method,
        "reranking_enable": False,
        "top_k": top_k,
        "score_threshold_enabled": enabled,
        "score_threshold": threshold,
    }


def workflow_retrieval_model():
    return {
        **retrieval_model("hybrid_search", 3, 0.45),
        "reranking_enable": True,
        "reranking_mode": "weighted_score",
        "weights": {
            "vector_setting": {"vector_weight": 0.85, "embedding_provider_name": PROVIDER,
                               "embedding_model_name": MODEL},
            "keyword_setting": {"keyword_weight": 0.15},
        },
    }


def load_inputs(directory):
    files = sorted(directory.glob("*.csv"))
    if not files:
        raise ValueError(f"No CSV files found in {directory}")
    documents = []
    seen_codes = set()
    for path in files:
        with path.open(encoding="utf-8-sig", newline="") as source:
            reader = csv.DictReader(source)
            if reader.fieldnames != HEADERS:
                raise ValueError(f"{path.name}: expected CSV headers {HEADERS}")
            records = []
            for number, row in enumerate(reader, 2):
                if None in row or any(not row.get(field) for field in HEADERS):
                    raise ValueError(f"{path.name}:{number}: invalid or empty field")
                if row["code"] in seen_codes:
                    raise ValueError(f"Duplicate code: {row['code']}")
                seen_codes.add(row["code"])
                # All fields from one row remain on one physical line.
                clean = {key: " ".join(value.split()) for key, value in row.items()}
                records.append(
                    f"code: {clean['code']} | work: {clean['description']} | "
                    f"unit: {clean['unit']} | qty: {clean['quantity']} | "
                    f"price: {clean['unit_price']} | source: {path.name}"
                )
            if not records:
                raise ValueError(f"{path.name}: no records")
            documents.append({"name": path.name, "text": "\n\n".join(records)})
    return documents


def seed(client, args):
    documents = load_inputs(args.data)
    identity = json.dumps({"documents": documents, "model": MODEL, "provider": PROVIDER,
                           "format_version": 1}, sort_keys=True, ensure_ascii=False)
    fingerprint = hashlib.sha256(identity.encode("utf-8")).hexdigest()
    name = args.dataset_name or "estimate-demo-" + fingerprint[:12]
    marker = "Synthetic estimate demo; fingerprint=" + fingerprint
    matches = [dataset for dataset in client.listing("/datasets") if dataset.get("name") == name]
    if len(matches) > 1:
        raise ValueError(f"Multiple datasets named {name!r}; choose a unique --dataset-name")
    if matches:
        dataset = client.request("GET", "/datasets/" + matches[0]["id"])
        if dataset.get("description") != marker:
            raise ValueError("Existing dataset is not this exact demo revision; choose another --dataset-name")
        if dataset.get("embedding_model") != MODEL or dataset.get("indexing_technique") != "high_quality":
            raise ValueError("Existing demo dataset has incompatible indexing settings")
    else:
        dataset = client.request("POST", "/datasets", {
            "name": name, "description": marker, "permission": "only_me",
            "indexing_technique": "high_quality", "provider": "vendor",
            "embedding_model_provider": PROVIDER, "embedding_model": MODEL,
            "retrieval_model": workflow_retrieval_model(),
        })
    dataset_id = dataset["id"]
    print(f"Dataset: {dataset_id} ({name})", file=sys.stderr)
    prefix = "/datasets/" + dataset_id
    existing = list(client.listing(prefix + "/documents"))
    wanted = {document["name"] for document in documents}
    if any(document.get("name") not in wanted for document in existing):
        raise ValueError("Demo dataset contains unexpected documents; refusing to modify it")
    for document in documents:
        matches = [item for item in existing if item.get("name") == document["name"]]
        if len(matches) > 1:
            raise ValueError(f"Duplicate document {document['name']}; use a fresh dataset name")
        if matches:
            print(f"Reuse {document['name']}", file=sys.stderr)
            continue
        response = client.request("POST", prefix + "/document/create-by-text", {
            **document,
            "indexing_technique": "high_quality", "doc_form": "text_model",
            "doc_language": "Russian", "embedding_model_provider": PROVIDER,
            "embedding_model": MODEL,
            "process_rule": {"mode": "custom", "rules": {
                "pre_processing_rules": [],
                # Dify accepts the escaped separator and decodes it during splitting.
                "segmentation": {"separator": "\\n\\n", "max_tokens": 512, "chunk_overlap": 0},
            }},
        })
        batch = response.get("batch")
        if not batch:
            raise RuntimeError("Create response did not contain an indexing batch")
        wait_batch(client, prefix, batch, args.index_timeout, args.poll_interval)
    # Also wait for documents left indexing by an interrupted earlier invocation.
    deadline = time.monotonic() + args.index_timeout
    while True:
        items = list(client.listing(prefix + "/documents"))
        relevant = [item for item in items if item.get("name") in wanted]
        check_status(relevant)
        if len(relevant) == len(wanted) and all(item.get("indexing_status") == "completed" for item in relevant):
            break
        if time.monotonic() >= deadline:
            raise TimeoutError("Timed out waiting for all demo documents to finish indexing")
        time.sleep(args.poll_interval)
    print(dataset_id)


def check_status(items):
    for item in items:
        if item.get("indexing_status") in {"error", "paused", "stopped"}:
            raise RuntimeError(f"Indexing {item.get('name', item.get('id'))}: "
                               f"{item.get('indexing_status')}: {item.get('error')}")


def wait_batch(client, prefix, batch, timeout, interval):
    deadline = time.monotonic() + timeout
    while True:
        items = client.request("GET", prefix + "/documents/" + batch + "/indexing-status").get("data", [])
        check_status(items)
        if items and all(item.get("indexing_status") == "completed" for item in items):
            return
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Indexing timed out for batch {batch}; rerun seed to resume waiting")
        time.sleep(interval)


def test(client, args):
    results = []
    cases = CASES
    if getattr(args, "suite", "smoke") == "extended":
        from evaluate import extended_cases
        cases = extended_cases()
    for case, query, expected in cases:
        requested_method = args.exact_method if case.startswith("exact_code") else "semantic_search"
        method = requested_method
        fallback_reason = None

        def retrieve(selected_method):
            # Lexical scores have a different scale; threshold only applies to vectors.
            return client.request("POST", f"/datasets/{args.dataset_id}/retrieve", {
                "query": query,
                "retrieval_model": retrieval_model(selected_method, args.top_k, args.threshold,
                                                    selected_method == "semantic_search"),
            })

        try:
            response = retrieve(method)
        except ApiError as exc:
            if not (case.startswith("exact_code") and method == "full_text_search"
                    and args.exact_fallback == "semantic_search" and exc.status in {400, 500, 501}):
                raise
            fallback_reason = str(exc)
            method = "semantic_search"
            response = retrieve(method)
        rankings = []
        for rank, record in enumerate(response.get("records", []), 1):
            segment = record.get("segment", {})
            content = segment.get("content", "")
            rankings.append({"rank": rank, "codes": sorted(set(re.findall(r"\bEST-\d+\b", content))),
                             "score": record.get("score"), "document": segment.get("document"),
                             "document_id": segment.get("document_id"), "content": content})
        expected_rank = next((item["rank"] for item in rankings if expected in item["codes"]), None) if expected else None
        # This is retrieval evaluation, not a claim that any returned neighbor is an answer.
        passed = expected_rank == 1 if expected else not rankings
        results.append({"case": case, "query": query, "expected_code": expected,
                        "requested_method": requested_method, "actual_method": method,
                        "fallback_reason": fallback_reason, "expected_rank": expected_rank,
                        "passed": passed, "rankings": rankings,
                        "interpretation": "retrieval candidates; scores are not calibrated confidence"})
    report = {"dataset_id": args.dataset_id, "threshold": args.threshold, "top_k": args.top_k,
              "passed": sum(item["passed"] for item in results), "total": len(results),
              "note": "Negative passes only when retrieval abstains. Tune threshold using more labeled queries.",
              "results": results}
    from evaluate import retrieval_metrics
    report["metrics"] = retrieval_metrics(results)
    serialized = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized + "\n", encoding="utf-8")
    print(serialized)
    return 0 if all(item["passed"] for item in results) else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:18080/v1")
    parser.add_argument("--http-timeout", type=float, default=120)
    subparsers = parser.add_subparsers(dest="command", required=True)
    seed_parser = subparsers.add_parser("seed", help="Create or reuse this exact demo corpus")
    seed_parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parent / "data")
    seed_parser.add_argument("--dataset-name", help="Optional unique name (max 40 characters)")
    seed_parser.add_argument("--index-timeout", type=float, default=600)
    seed_parser.add_argument("--poll-interval", type=float, default=2)
    test_parser = subparsers.add_parser("test", help="Evaluate retrieval queries; failures exit 1")
    test_parser.add_argument("dataset_id")
    test_parser.add_argument("--suite", choices=["smoke", "extended"], default="smoke",
                             help="5 smoke or 50 labeled retrieval queries")
    test_parser.add_argument("--threshold", type=float, default=SEMANTIC_THRESHOLD)
    test_parser.add_argument("--top-k", type=int, default=3)
    test_parser.add_argument("--output", type=Path, help="Write UTF-8 JSON report as well as stdout")
    test_parser.add_argument("--exact-method", choices=["full_text_search", "semantic_search"], default="full_text_search")
    test_parser.add_argument("--exact-fallback", choices=["none", "semantic_search"], default="none",
                             help="Opt in to semantic retry on exact full-text HTTP 400/500/501")
    args = parser.parse_args()
    if args.http_timeout <= 0:
        parser.error("--http-timeout must be positive")
    if args.command == "test" and (not 0 <= args.threshold <= 1 or args.top_k < 1):
        parser.error("--threshold must be 0..1 and --top-k must be positive")
    if args.command == "seed" and (args.index_timeout <= 0 or args.poll_interval <= 0
                                    or args.dataset_name is not None and not 1 <= len(args.dataset_name) <= 40):
        parser.error("Invalid dataset name or nonpositive polling timeout/interval")
    key = os.environ.get("DIFY_KNOWLEDGE_API_KEY")
    if not key:
        parser.error("Set DIFY_KNOWLEDGE_API_KEY to a Dify Knowledge API key")
    client = Client(args.base_url, key, args.http_timeout)
    try:
        if args.command == "seed":
            seed(client, args)
            return 0
        return test(client, args)
    except (RuntimeError, ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
