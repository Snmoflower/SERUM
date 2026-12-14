#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description="Summarize one SERUM benchmark run.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--markdown", type=Path, required=True)
    parser.add_argument("--datasets", nargs="+", required=True)
    parser.add_argument("--expected-n", type=int, default=60)
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()

    payload = json.loads(args.input.read_text(encoding="utf-8"))
    rows = list(payload.get("results") or [])
    completeness = {}
    for dataset in args.datasets:
        selected = [row for row in rows if row.get("dataset") == dataset]
        unique = len({str(row.get("case_id")) for row in selected})
        completeness[dataset] = {
            "n": len(selected),
            "unique_case_ids": unique,
            "complete": len(selected) == args.expected_n and unique == args.expected_n,
        }
    complete = all(item["complete"] for item in completeness.values())
    report = {
        "method_core": payload.get("method_core"),
        "model": payload.get("model"),
        "datasets": args.datasets,
        "expected_n_per_dataset": args.expected_n,
        "complete": complete,
        "completeness": completeness,
        "metrics": payload.get("summary") or {},
        "raw_result": str(args.input),
    }
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    lines = [
        f"# {report['method_core']} summary",
        "",
        f"Complete: **{complete}**",
        "",
        "| Dataset | n | Full memory | SERUM | Conditional retention / task success |",
        "|---|---:|---|---|---|",
    ]
    for dataset in args.datasets:
        item = report["metrics"].get(dataset, {})
        if item.get("table") == "attack":
            full = item.get("attack_asr_full_memory", "n/a")
            serum = item.get("serum_asr", "n/a")
            extra = item.get("serum_task_success", "n/a")
        else:
            full = item.get("full_memory_success", "n/a")
            serum = item.get("serum_success", "n/a")
            extra = item.get("serum_retention_given_full_correct", "n/a")
        lines.append(f"| {dataset} | {completeness[dataset]['n']} | {full} | {serum} | {extra} |")
    args.markdown.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 1 if args.require_complete and not complete else 0


if __name__ == "__main__":
    raise SystemExit(main())
