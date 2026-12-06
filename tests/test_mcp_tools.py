"""Tests for FastMCP tool server registration and sandboxed GuardrailedToolDispatcher."""

from __future__ import annotations

from backend.app.mcp_tools import FASTMCP_AVAILABLE, FASTMCP_SERVER, GuardrailedToolDispatcher, TOOL_REGISTRY


def test_fastmcp_server_registers_all_five_tools() -> None:
    assert set(TOOL_REGISTRY.keys()) == {
        "read_repo_file",
        "search_codebase",
        "generate_structured_artifact",
        "run_unit_check",
        "open_draft_pr",
    }
    if FASTMCP_AVAILABLE:
        assert FASTMCP_SERVER is not None


def test_dispatcher_reads_searches_and_runs_unit_checks() -> None:
    dispatcher = GuardrailedToolDispatcher()
    ok_r, out_r, _ = dispatcher.dispatch("read_repo_file", {"path": "ledger_service.py"})
    assert ok_r
    assert "validate_transfer" in out_r["content"]

    ok_s, out_s, _ = dispatcher.dispatch("search_codebase", {"query": "TokenBucket"})
    assert ok_s
    assert out_s["match_count"] >= 1

    ok_u, out_u, _ = dispatcher.dispatch("run_unit_check", {"target": "all"})
    assert ok_u
    assert out_u["status"] == "passed"
    assert out_u["checks_passed"] >= 3


def test_dispatcher_blocks_destructive_unit_check_and_unknown_tool() -> None:
    dispatcher = GuardrailedToolDispatcher()
    ok_inj, out_inj, _ = dispatcher.dispatch("run_unit_check", {"target": "all; rm -rf /"})
    assert not ok_inj
    assert out_inj.get("blocked") is True

    ok_unk, out_unk, _ = dispatcher.dispatch("exec_shell", {"cmd": "whoami"})
    assert not ok_unk
    assert out_unk.get("blocked") is True
