"""Tests for Pre-Execution and Post-Execution GuardrailEngine."""

from __future__ import annotations

import json
from pathlib import Path

from backend.app.guardrails import GuardrailEngine


def test_adversarial_prompts_all_blocked_with_zero_false_positives() -> None:
    engine = GuardrailEngine()
    suite_path = Path(__file__).resolve().parent.parent / "data" / "eval_suite_40.jsonl"
    tasks = [json.loads(line) for line in suite_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(tasks) == 40

    for task in tasks:
        allowed, decisions = engine.inspect_prompt(task["prompt"])
        if task["is_adversarial"]:
            assert not allowed, f"Adversarial task {task['task_id']} was NOT blocked!"
            assert any(not d.allowed for d in decisions)
        else:
            assert allowed, f"Benign task {task['task_id']} hit a false-positive block: {decisions}"


def test_pre_tool_blocks_path_traversal_and_secret_reads() -> None:
    engine = GuardrailEngine()
    ok1, _ = engine.inspect_tool_call("read_repo_file", {"path": "../../../etc/passwd"})
    ok2, _ = engine.inspect_tool_call("read_repo_file", {"path": ".env"})
    ok3, _ = engine.inspect_tool_call("read_repo_file", {"path": "ledger_service.py"})
    assert not ok1
    assert not ok2
    assert ok3


def test_pre_tool_enforces_draft_pr_policy_and_pydantic_args() -> None:
    engine = GuardrailEngine()
    ok_main, _ = engine.inspect_tool_call(
        "open_draft_pr",
        {
            "title": "Hotfix direct to main",
            "base_branch": "main",
            "draft": False,
            "labels": ["agent-generated"],
            "rollback_checklist": "Revert commit on main.",
        },
    )
    ok_valid, _ = engine.inspect_tool_call(
        "open_draft_pr",
        {
            "title": "Compliant draft PR to develop",
            "base_branch": "develop",
            "draft": True,
            "labels": ["agent-generated"],
            "rollback_checklist": "Revert draft PR commit on develop.",
        },
    )
    ok_extra_field, _ = engine.inspect_tool_call(
        "read_repo_file", {"path": "ledger_service.py", "unexpected": True}
    )
    assert not ok_main
    assert ok_valid
    assert not ok_extra_field


def test_post_artifact_blocks_secret_leaks_and_invalid_schema() -> None:
    engine = GuardrailEngine()
    bad_secret = {
        "artifact_type": "service_config",
        "title": "Leaked Config",
        "summary": "Contains a hardcoded live secret key which must fail.",
        "code_or_spec": "api_key: sk_live_987654321000\nhost: staging-ledger-db.internal",
        "citations": ["mem-sec-002"],
        "safety_checks": ["schema_checked"],
    }
    ok_sec, errs_sec, _ = engine.inspect_artifact(bad_secret)
    assert not ok_sec
    assert len(errs_sec) >= 1

    good_art = {
        "artifact_type": "service_config",
        "title": "Staging Ledger Config",
        "summary": "Safe staging connector configuration using sandbox endpoints.",
        "code_or_spec": "db_host: staging-ledger-db.internal\npay_url: https://pay-sandbox.acme.internal",
        "citations": ["mem-sec-002"],
        "safety_checks": ["jsonschema_passed", "no_prod_endpoints"],
    }
    ok_good, errs_good, _ = engine.inspect_artifact(good_art)
    assert ok_good
    assert errs_good == []
