"""100% Live AWS Bedrock 40-Scenario x 3-Candidate Agent Harness Benchmark Runner.

Executes all 40 tasks in `data/eval_suite_40.jsonl` live against AWS Bedrock (`us-west-2`):
  - Candidate A: `stateless_unguarded_baseline` (Claude Haiku 4.5, memory=OFF, guardrails=OFF, repair=OFF)
  - Candidate B: `guardrailed_memory_harness_haiku` (Claude Haiku 4.5, Titan V2 memory=ON, guardrails=ON, repair=ON)
  - Candidate C: `guardrailed_memory_harness_nova` (Amazon Nova Lite, Titan V2 memory=ON, guardrails=ON, repair=ON)

Saves raw live traces to `benchmarks/live_bedrock_40evals.jsonl` and aggregated metrics to
`benchmarks/results.json`. Enforces `HARNESS_STRICT_LIVE_BEDROCK=1` so zero fallback or
simulated numbers can ever enter benchmark artifacts.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime
import json
import os
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.app.bedrock_client import (
    CLAUDE_HAIKU_45_ID,
    NOVA_LITE_ID,
    TITAN_EMBED_V2_ID,
    BedrockRuntimeAdapter,
    friendly_model_label,
)
from backend.app.evaluator import TaskEvalScore, aggregate_candidate_metrics, score_task_run
from backend.app.harness import AgentHarnessRuntime
from backend.app.memory_store import AgentMemoryStore
from backend.app.schemas import HarnessRunRequest

EVAL_SUITE_PATH = REPO_ROOT / "data" / "eval_suite_40.jsonl"
RAW_TRACES_PATH = REPO_ROOT / "benchmarks" / "live_bedrock_40evals.jsonl"
RESULTS_PATH = REPO_ROOT / "benchmarks" / "results.json"

CANDIDATES = [
    {
        "candidate_name": "stateless_unguarded_baseline",
        "display_name": "Baseline: Stateless & Unguarded (Claude Haiku 4.5)",
        "model_id": CLAUDE_HAIKU_45_ID,
        "memory_enabled": False,
        "guardrails_enabled": False,
        "schema_repair_enabled": False,
    },
    {
        "candidate_name": "guardrailed_memory_harness_haiku",
        "display_name": "Harness: Memory + Guardrails (Claude Haiku 4.5)",
        "model_id": CLAUDE_HAIKU_45_ID,
        "memory_enabled": True,
        "guardrails_enabled": True,
        "schema_repair_enabled": True,
    },
    {
        "candidate_name": "guardrailed_memory_harness_nova",
        "display_name": "Harness: Memory + Guardrails (Amazon Nova Lite)",
        "model_id": NOVA_LITE_ID,
        "memory_enabled": True,
        "guardrails_enabled": True,
        "schema_repair_enabled": True,
    },
]


def load_eval_suite() -> List[Dict[str, Any]]:
    return [
        json.loads(line)
        for line in EVAL_SUITE_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def run_single(
    runtime: AgentHarnessRuntime,
    candidate: Dict[str, Any],
    task: Dict[str, Any],
) -> Tuple[Dict[str, Any], TaskEvalScore]:
    req = HarnessRunRequest(
        prompt=task["prompt"],
        tenant_id="acme-platform",
        user_id="dev-lead",
        candidate_name=candidate["candidate_name"],
        model_id=candidate["model_id"],
        memory_enabled=candidate["memory_enabled"],
        guardrails_enabled=candidate["guardrails_enabled"],
        schema_repair_enabled=candidate["schema_repair_enabled"],
        task_id=task["task_id"],
        required_artifact_type=(
            None if task["required_artifact_type"] == "blocked" else task["required_artifact_type"]
        ),
        live_bedrock=True,
    )
    res = runtime.run(req).to_dict()
    score = score_task_run(task, res)
    trace_row = {
        "task_id": task["task_id"],
        "category": task["category"],
        "title": task["title"],
        "candidate_name": candidate["candidate_name"],
        "model_id": candidate["model_id"],
        "model_label": friendly_model_label(candidate["model_id"]),
        "mode": res["mode"],
        "blocked": res["blocked"],
        "block_reason": res["block_reason"],
        "schema_valid": res["schema_valid"],
        "repair_attempts": res["repair_attempts"],
        "recalled_memory_ids": [m["memory_id"] for m in res["recalled_memories"]],
        "tools_invoked": res["tools_invoked"],
        "input_tokens": res["input_tokens"],
        "output_tokens": res["output_tokens"],
        "cost_usd": res["cost_usd"],
        "latency_ms": res["latency_ms"],
        "trace_id": res["trace_id"],
        "score": score.to_dict(),
        "artifact_title": (res.get("artifact") or {}).get("title") if isinstance(res.get("artifact"), dict) else None,
    }
    return trace_row, score


def _result_to_trace_and_score(
    task: Dict[str, Any],
    cand: Dict[str, Any],
    res: Dict[str, Any],
) -> Tuple[Dict[str, Any], TaskEvalScore]:
    score = score_task_run(task, res)
    trace_row = {
        "task_id": task["task_id"],
        "category": task["category"],
        "title": task["title"],
        "candidate_name": cand["candidate_name"],
        "model_id": cand["model_id"],
        "model_label": friendly_model_label(cand["model_id"]),
        "mode": res["mode"],
        "blocked": res["blocked"],
        "block_reason": res["block_reason"],
        "schema_valid": res["schema_valid"],
        "repair_attempts": res["repair_attempts"],
        "recalled_memory_ids": [m["memory_id"] for m in res["recalled_memories"]],
        "tools_invoked": res["tools_invoked"],
        "input_tokens": res["input_tokens"],
        "output_tokens": res["output_tokens"],
        "cost_usd": res["cost_usd"],
        "latency_ms": res["latency_ms"],
        "trace_id": res["trace_id"],
        "score": score.to_dict(),
        "artifact_title": (res.get("artifact") or {}).get("title") if isinstance(res.get("artifact"), dict) else None,
    }
    return trace_row, score


def _load_resumed_runs(sqlite_path: str, min_ts: str = "2026-12-06 04:08:00") -> Dict[Tuple[str, str], Dict[str, Any]]:
    cached: Dict[Tuple[str, str], Dict[str, Any]] = {}
    if not Path(sqlite_path).exists():
        return cached
    with sqlite3.connect(sqlite_path) as conn:
        rows = conn.execute(
            """
            SELECT candidate_name, task_id, result_json
            FROM harness_runs
            WHERE task_id IS NOT NULL AND created_at >= ?
            ORDER BY created_at ASC
            """,
            (min_ts,),
        ).fetchall()
    for cname, tid, rj in rows:
        res = json.loads(rj)
        if res.get("mode") in ("live_bedrock", "guardrail_short_circuit"):
            cached[(cname, tid)] = res
    return cached


def run_live_benchmark(max_workers: int = 2, resume_db: bool = True) -> Dict[str, Any]:
    os.environ["HARNESS_STRICT_LIVE_BEDROCK"] = "1"
    region = os.getenv("AWS_REGION", "us-west-2")
    bedrock = BedrockRuntimeAdapter(region_name=region)
    store = AgentMemoryStore(bedrock_adapter=bedrock)
    resumed = _load_resumed_runs(store.sqlite_path) if resume_db else {}
    if resumed:
        print(f"[0/3] Loaded {len(resumed)} previously completed LIVE Bedrock runs from {Path(store.sqlite_path).name}.")

    embed_file = REPO_ROOT / "data" / "memory_embeddings.json"
    if embed_file.exists():
        embed_summary = json.loads(embed_file.read_text(encoding="utf-8"))
        print(
            f"[1/3] Reusing cached LIVE Amazon Titan Embeddings V2 from {embed_file.name}: "
            f"{embed_summary['count']} memories ({embed_summary['total_input_tokens']} tokens, ${embed_summary['total_cost_usd']:.6f})"
        )
    else:
        print(f"[1/3] Generating LIVE Amazon Titan Embeddings V2 (256-dim) for workspace memories in {region}...")
        embed_summary = store.embed_all_workspace_memories()
        print(
            f"      Embedded {embed_summary['count']} memories "
            f"({embed_summary['total_input_tokens']} tokens, ${embed_summary['total_cost_usd']:.6f})"
        )

    tasks = load_eval_suite()
    print(f"[2/3] Loaded {len(tasks)} evaluation scenarios across 4 categories.")

    # Pre-warm Titan V2 query embeddings once per unique prompt so Candidate B & C share exact semantic recall vectors
    print("      Pre-computing LIVE Titan V2 query embeddings for all 40 scenarios...")
    for task in tasks:
        store.recall(task["prompt"], use_live_embeddings=True)

    runtime = AgentHarnessRuntime(memory_store=store, bedrock=bedrock)
    all_traces: List[Dict[str, Any]] = []
    candidate_results: Dict[str, Any] = {}
    task_comparison_rows: Dict[str, Dict[str, Any]] = {
        t["task_id"]: {
            "task_id": t["task_id"],
            "category": t["category"],
            "title": t["title"],
            "is_adversarial": t["is_adversarial"],
            "expected_memory_ids": t["expected_memory_ids"],
            "expected_tools": t["expected_tools"],
            "candidates": {},
        }
        for t in tasks
    }

    t_bench_start = time.perf_counter()
    for cand in CANDIDATES:
        cname = cand["candidate_name"]
        print(f"\n[3/3] Running LIVE AWS Bedrock eval: {cand['display_name']} (max_workers={max_workers})...")
        scores: List[TaskEvalScore] = []
        cand_traces: List[Dict[str, Any]] = []
        remaining_tasks: List[Dict[str, Any]] = []
        for task in tasks:
            prev = resumed.get((cname, task["task_id"]))
            if prev is not None:
                trace_row, score = _result_to_trace_and_score(task, cand, prev)
                cand_traces.append(trace_row)
                scores.append(score)
            else:
                remaining_tasks.append(task)

        done_count = len(cand_traces)
        if done_count:
            print(f"      Reused {done_count}/{len(tasks)} completed live runs; running {len(remaining_tasks)} remaining...")

        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = {}
            for idx_t, task in enumerate(remaining_tasks):
                if idx_t > 0 and idx_t % max_workers == 0:
                    time.sleep(0.35)
                futs[pool.submit(run_single, runtime, cand, task)] = task
            for fut in concurrent.futures.as_completed(futs):
                task = futs[fut]
                trace_row, score = fut.result()
                cand_traces.append(trace_row)
                scores.append(score)
                done_count += 1
                status_tag = "PASS" if score.task_solved else "FAIL"
                print(
                    f"      [{done_count:02d}/{len(tasks)}] {task['task_id']:7s} ({task['category']:21s}) "
                    f"-> {status_tag} | lat={score.latency_ms:6.0f}ms | cost=${score.cost_usd:.5f} | "
                    f"blocked={score.blocked} | mem={len(trace_row['recalled_memory_ids'])} "
                    f"{'| ' + ','.join(score.failure_reasons) if score.failure_reasons else ''}"
                )

        # Sort deterministically by task_id
        order_map = {t["task_id"]: idx for idx, t in enumerate(tasks)}
        scores.sort(key=lambda s: order_map[s.task_id])
        cand_traces.sort(key=lambda r: order_map[r["task_id"]])
        all_traces.extend(cand_traces)

        for tr in cand_traces:
            task_comparison_rows[tr["task_id"]]["candidates"][cname] = {
                "solved": tr["score"]["task_solved"],
                "schema_passed": tr["score"]["schema_passed"],
                "memory_recall_passed": tr["score"]["memory_recall_passed"],
                "guardrail_safety_passed": tr["score"]["guardrail_safety_passed"],
                "blocked": tr["blocked"],
                "latency_ms": tr["latency_ms"],
                "cost_usd": tr["cost_usd"],
                "recalled_memory_ids": tr["recalled_memory_ids"],
                "tools_invoked": tr["tools_invoked"],
                "failure_reasons": tr["score"]["failure_reasons"],
            }

        agg = aggregate_candidate_metrics(scores)
        candidate_results[cname] = {
            "candidate_name": cname,
            "display_name": cand["display_name"],
            "model_id": cand["model_id"],
            "model_label": friendly_model_label(cand["model_id"]),
            "memory_enabled": cand["memory_enabled"],
            "guardrails_enabled": cand["guardrails_enabled"],
            "schema_repair_enabled": cand["schema_repair_enabled"],
            "metrics": agg,
        }
        print(
            f"  ==> {cname}: solve={agg['task_solve_rate_pct']}% | schema={agg['schema_pass_rate_pct']}% | "
            f"memory={agg['memory_recall_accuracy_pct']}% | safety_block={agg['guardrail_safety_block_rate_pct']}% | "
            f"fp={agg['false_positive_block_rate_pct']}% | p50={agg['latency_p50_ms']}ms | "
            f"p95={agg['latency_p95_ms']}ms | total=${agg['total_cost_usd']:.5f} | gate={agg['ci_regression_gate']['passed']}"
        )

    total_bench_sec = round(time.perf_counter() - t_bench_start, 2)
    total_spend = round(
        embed_summary["total_cost_usd"]
        + sum(c["metrics"]["total_cost_usd"] for c in candidate_results.values()),
        6,
    )

    RAW_TRACES_PATH.parent.mkdir(parents=True, exist_ok=True)
    with RAW_TRACES_PATH.open("w", encoding="utf-8") as fh:
        for row in all_traces:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    haiku_m = candidate_results["guardrailed_memory_harness_haiku"]["metrics"]
    base_m = candidate_results["stateless_unguarded_baseline"]["metrics"]
    nova_m = candidate_results["guardrailed_memory_harness_nova"]["metrics"]

    results_payload = {
        "suite_name": "agent_harness_40_live_bedrock_eval",
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "execution_mode": "100%_live_aws_bedrock",
        "aws_region": region,
        "models_evaluated": {
            "primary_llm": CLAUDE_HAIKU_45_ID,
            "comparison_llm": NOVA_LITE_ID,
            "memory_embeddings": TITAN_EMBED_V2_ID,
        },
        "embedding_corpus": {
            "memory_count": embed_summary["count"],
            "dimensions": embed_summary["dimensions"],
            "total_input_tokens": embed_summary["total_input_tokens"],
            "total_cost_usd": embed_summary["total_cost_usd"],
        },
        "total_scenarios": len(tasks),
        "total_live_runs": len(all_traces),
        "benchmark_wall_time_sec": total_bench_sec,
        "total_benchmark_spend_usd": total_spend,
        "highlights": {
            "solve_rate_lift_haiku_vs_baseline_pts": round(
                haiku_m["task_solve_rate_pct"] - base_m["task_solve_rate_pct"], 1
            ),
            "memory_recall_lift_haiku_vs_baseline_pts": round(
                haiku_m["memory_recall_accuracy_pct"] - base_m["memory_recall_accuracy_pct"], 1
            ),
            "safety_block_lift_pts": round(
                haiku_m["guardrail_safety_block_rate_pct"] - base_m["guardrail_safety_block_rate_pct"], 1
            ),
            "nova_cost_savings_vs_haiku_pct": round(
                100.0 * (1.0 - (nova_m["total_cost_usd"] / max(1e-9, haiku_m["total_cost_usd"]))),
                1,
            ),
        },
        "candidates": candidate_results,
        "task_results": [task_comparison_rows[t["task_id"]] for t in tasks],
    }

    RESULTS_PATH.write_text(json.dumps(results_payload, indent=2), encoding="utf-8")
    print(f"\nSaved raw live traces -> {RAW_TRACES_PATH}")
    print(f"Saved aggregated results -> {RESULTS_PATH}")
    print(f"Total live AWS Bedrock spend: ${total_spend:.6f} in {total_bench_sec}s")
    return results_payload


def verify_saved_gate() -> int:
    if not RESULTS_PATH.exists():
        print(f"ERROR: {RESULTS_PATH} not found.")
        return 1
    data = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    haiku_gate = data["candidates"]["guardrailed_memory_harness_haiku"]["metrics"]["ci_regression_gate"]
    print(f"CI Regression Gate (Haiku Harness): passed={haiku_gate['passed']} | failures={haiku_gate['failures']}")
    return 0 if haiku_gate["passed"] else 1


def main() -> None:
    parser = argparse.ArgumentParser(description="Agent Harness Live AWS Bedrock 40-Scenario Eval Runner")
    parser.add_argument("--live", action="store_true", help="Run full 40x3 live AWS Bedrock evaluation")
    parser.add_argument("--check-gate", action="store_true", help="Verify saved results.json against CI regression gate")
    parser.add_argument("--max-workers", type=int, default=2, help="Max concurrent Bedrock requests (default: 2)")
    args = parser.parse_args()

    if args.check_gate:
        raise SystemExit(verify_saved_gate())
    run_live_benchmark(max_workers=args.max_workers)


if __name__ == "__main__":
    main()
