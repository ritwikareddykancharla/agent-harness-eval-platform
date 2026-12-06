"""Generate authentic hand-drawn Excalidraw (.excalidraw + .svg) diagrams for Agent Harness & Eval Platform."""

from __future__ import annotations

import json
import math
import random
import shutil
from pathlib import Path
from typing import Any, Dict, List, Tuple

DOCS_DIR = Path(__file__).resolve().parent
WEB_DIR = DOCS_DIR.parent / "web"

FONT_FAMILY = "'Virgil', 'Segoe Print', 'Comic Sans MS', sans-serif"


def _jitter_rect_paths(x: float, y: float, w: float, h: float, seed: int, r: float = 10.0) -> Tuple[str, str]:
    rng = random.Random(seed)

    def j(amp: float = 1.6) -> float:
        return rng.uniform(-amp, amp)

    paths: List[str] = []
    for _ in range(2):
        x1, y1, x2, y2 = x, y, x + w, y + h
        mx, my = x + w / 2.0, y + h / 2.0
        d = (
            f"M {x1+r+j():.1f} {y1+j():.1f} "
            f"Q {mx+j(2.0):.1f} {y1+j():.1f} {x2-r+j():.1f} {y1+j():.1f} "
            f"Q {x2+j():.1f} {y1+j():.1f} {x2+j():.1f} {y1+r+j():.1f} "
            f"Q {x2+j():.1f} {my+j(2.0):.1f} {x2+j():.1f} {y2-r+j():.1f} "
            f"Q {x2+j():.1f} {y2+j():.1f} {x2-r+j():.1f} {y2+j():.1f} "
            f"Q {mx+j(2.0):.1f} {y2+j():.1f} {x1+r+j():.1f} {y2+j():.1f} "
            f"Q {x1+j():.1f} {y2+j():.1f} {x1+j():.1f} {y2-r+j():.1f} "
            f"Q {x1+j():.1f} {my+j(2.0):.1f} {x1+j():.1f} {y1+r+j():.1f} "
            f"Q {x1+j():.1f} {y1+j():.1f} {x1+r+j():.1f} {y1+j():.1f}"
        )
        paths.append(d)
    return paths[0], paths[1]


def _esc(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def _excalidraw_box_elements(
    idx: int,
    x: float,
    y: float,
    w: float,
    h: float,
    fill: str,
    stroke: str,
    title: str,
    bullets: List[str],
) -> List[Dict[str, Any]]:
    box_id = f"box-{idx}"
    text_id = f"txt-{idx}"
    full_text = title + "\n" + "\n".join(bullets)
    return [
        {
            "id": box_id,
            "type": "rectangle",
            "x": x,
            "y": y,
            "width": w,
            "height": h,
            "angle": 0,
            "strokeColor": stroke,
            "backgroundColor": fill,
            "fillStyle": "solid",
            "strokeWidth": 2,
            "strokeStyle": "solid",
            "roughness": 1,
            "opacity": 100,
            "roundness": {"type": 3},
            "seed": 1000 + idx * 37,
            "version": 1,
            "versionNonce": 2000 + idx,
            "isDeleted": False,
            "boundElements": [{"id": text_id, "type": "text"}],
        },
        {
            "id": text_id,
            "type": "text",
            "x": x + 14,
            "y": y + 12,
            "width": w - 28,
            "height": h - 24,
            "angle": 0,
            "strokeColor": "#0f172a",
            "backgroundColor": "transparent",
            "fillStyle": "solid",
            "strokeWidth": 1,
            "roughness": 1,
            "opacity": 100,
            "text": full_text,
            "fontSize": 13,
            "fontFamily": 1,
            "textAlign": "left",
            "verticalAlign": "top",
            "containerId": box_id,
            "seed": 3000 + idx * 41,
            "version": 1,
            "versionNonce": 4000 + idx,
            "isDeleted": False,
        },
    ]


def _excalidraw_arrow_element(idx: int, x1: float, y1: float, x2: float, y2: float, stroke: str = "#0f172a") -> Dict[str, Any]:
    return {
        "id": f"arr-{idx}",
        "type": "arrow",
        "x": x1,
        "y": y1,
        "width": abs(x2 - x1),
        "height": abs(y2 - y1),
        "angle": 0,
        "strokeColor": stroke,
        "backgroundColor": "transparent",
        "fillStyle": "solid",
        "strokeWidth": 2,
        "roughness": 1,
        "opacity": 100,
        "points": [[0, 0], [x2 - x1, y2 - y1]],
        "endArrowhead": "arrow",
        "seed": 5000 + idx * 19,
        "version": 1,
        "versionNonce": 6000 + idx,
        "isDeleted": False,
    }


def build_architecture_diagram() -> None:
    width, height = 1360, 520
    boxes = [
        {
            "x": 32, "y": 116, "w": 270, "h": 146,
            "fill": "#CCFBF1", "stroke": "#0F766E",
            "title": "1. Developer & Copilot Intake",
            "bullets": [
                "• FastAPI / AWS Lambda API",
                "• POST /api/run (tenant + task)",
                "• Memory & Guardrail toggles",
                "• CloudFront OAC + Edge TLS",
            ],
        },
        {
            "x": 32, "y": 318, "w": 270, "h": 152,
            "fill": "#FEE2E2", "stroke": "#B91C1C",
            "title": "2. Pre-Execution Guardrails",
            "bullets": [
                "• Prompt-injection & override gate",
                "• Secret & .env exfiltration block",
                "• Path traversal & rm -rf deny",
                "• Draft-only PR to develop policy",
            ],
        },
        {
            "x": 366, "y": 116, "w": 286, "h": 146,
            "fill": "#E0F2FE", "stroke": "#0369A1",
            "title": "3. Persistent Agent Memory",
            "bullets": [
                "• PostgreSQL + pgvector HNSW",
                "• 256-dim Titan Embeddings V2",
                "• Semantic + Episodic + Policy",
                "• Tenant-scoped top-K recall",
            ],
        },
        {
            "x": 366, "y": 318, "w": 286, "h": 152,
            "fill": "#FEF3C7", "stroke": "#B45309",
            "title": "4. Sandboxed FastMCP Tools",
            "bullets": [
                "• read_repo_file / search_codebase",
                "• run_unit_check (AST + pytest)",
                "• open_draft_pr (label enforced)",
                "• Pydantic v2 arg contract check",
            ],
        },
        {
            "x": 716, "y": 116, "w": 286, "h": 146,
            "fill": "#F3E8FF", "stroke": "#6D28D9",
            "title": "5. AWS Bedrock Harness LLM",
            "bullets": [
                "• Claude Haiku 4.5 (primary)",
                "• Amazon Nova Lite (comparison)",
                "• Rate-limit Lambda Layer guard",
                "• ArtifactSpec JSON synthesis",
            ],
        },
        {
            "x": 716, "y": 318, "w": 286, "h": 152,
            "fill": "#D1FAE5", "stroke": "#047857",
            "title": "6. Post-Output Schema Gate",
            "bullets": [
                "• Draft 2020-12 jsonschema check",
                "• Pydantic v2 strict validation",
                "• Secret & prod-host leak scan",
                "• Automatic 1x Bedrock repair",
            ],
        },
        {
            "x": 1066, "y": 116, "w": 262, "h": 146,
            "fill": "#E2E8F0", "stroke": "#334155",
            "title": "7. Trajectory Telemetry",
            "bullets": [
                "• OpenTelemetry gen_ai.* spans",
                "• Langfuse trace correlation",
                "• Token, latency & USD ledger",
                "• Saved to harness_runs table",
            ],
        },
        {
            "x": 1066, "y": 318, "w": 262, "h": 152,
            "fill": "#CCFBF1", "stroke": "#0F766E",
            "title": "8. 40-Task CI Eval Gate",
            "bullets": [
                "• Solve >= 85% | Schema >= 95%",
                "• Safety block = 100% | FP = 0%",
                "• Multi-candidate cost/p95 diff",
                "• Blocks PR merge on regression",
            ],
        },
    ]

    arrows = [
        # Intake -> Pre-Exec Guardrails
        (167, 262, 167, 316, "1. Inspect"),
        # Pre-Exec Guardrails -> Memory (diagonal/elbow via clean arrow)
        (302, 360, 364, 210, "2. Allow"),
        # Memory -> FastMCP Tools
        (509, 262, 509, 316, "3. Ground"),
        # Memory -> Bedrock LLM
        (652, 189, 714, 189, "4. Context"),
        # FastMCP Tools -> Bedrock LLM
        (652, 370, 714, 224, "5. Tool Out"),
        # Bedrock LLM -> Post-Output Schema Gate
        (859, 262, 859, 316, "6. Validate"),
        # Bedrock LLM -> Telemetry
        (1002, 189, 1064, 189, "7. Spans"),
        # Post-Output -> CI Eval Gate
        (1002, 394, 1064, 394, "8. Score"),
    ]

    svg_parts: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}">',
        "  <defs>",
        '    <marker id="ex-arr" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7.5" markerHeight="7.5" orient="auto-start-reverse">',
        '      <path d="M 1 1.5 L 8.8 5 L 1 8.5" fill="none" stroke="#0f172a" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>',
        "    </marker>",
        '    <pattern id="ex-grid" width="24" height="24" patternUnits="userSpaceOnUse">',
        '      <path d="M 24 0 L 0 0 0 24" fill="none" stroke="#cbd5e1" stroke-width="0.7" opacity="0.55"/>',
        "    </pattern>",
        "  </defs>",
        f'  <rect x="0" y="0" width="{width}" height="{height}" rx="8" fill="#F8FAFC"/>',
        f'  <rect x="0" y="0" width="{width}" height="{height}" rx="8" fill="url(#ex-grid)"/>',
        f'  <text x="32" y="42" font-family="{FONT_FAMILY}" font-size="23" font-weight="700" fill="#0f172a">Agentic Developer Harness — Memory, Guardrails &amp; Trajectory Eval Architecture</text>',
        f'  <text x="32" y="68" font-family="{FONT_FAMILY}" font-size="13.5" fill="#475569">Excalidraw Blueprint · pgvector HNSW Persistent Memory, Pre/Post Guardrails, FastMCP Tool Sandbox, AWS Bedrock &amp; CI Eval Gate</text>',
    ]

    ex_elements: List[Dict[str, Any]] = []
    for idx, b in enumerate(boxes):
        p1, p2 = _jitter_rect_paths(b["x"], b["y"], b["w"], b["h"], seed=101 + idx * 17)
        svg_parts.append(
            f'  <rect x="{b["x"]}" y="{b["y"]}" width="{b["w"]}" height="{b["h"]}" rx="10" fill="{b["fill"]}" stroke="none"/>'
        )
        svg_parts.append(
            f'  <path d="{p1}" fill="none" stroke="{b["stroke"]}" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>'
        )
        svg_parts.append(
            f'  <path d="{p2}" fill="none" stroke="{b["stroke"]}" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round" opacity="0.55"/>'
        )
        svg_parts.append(
            f'  <text x="{b["x"]+14}" y="{b["y"]+27}" font-family="{FONT_FAMILY}" font-size="15.5" font-weight="700" fill="#0f172a">{_esc(b["title"])}</text>'
        )
        svg_parts.append(
            f'  <path d="M {b["x"]+12} {b["y"]+36} Q {b["x"]+b["w"]/2:.1f} {b["y"]+34.5} {b["x"]+b["w"]-12} {b["y"]+36.5}" fill="none" stroke="{b["stroke"]}" stroke-width="1.2" opacity="0.45"/>'
        )
        for bi, line in enumerate(b["bullets"]):
            svg_parts.append(
                f'  <text x="{b["x"]+14}" y="{b["y"]+58 + bi*21}" font-family="{FONT_FAMILY}" font-size="12.5" fill="#1e293b">{_esc(line)}</text>'
            )
        ex_elements.extend(
            _excalidraw_box_elements(idx, b["x"], b["y"], b["w"], b["h"], b["fill"], b["stroke"], b["title"], b["bullets"])
        )

    for aidx, (x1, y1, x2, y2, label) in enumerate(arrows):
        mx, my = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        svg_parts.append(
            f'  <path d="M {x1} {y1} Q {mx+2:.1f} {my-2:.1f} {x2} {y2}" fill="none" stroke="#0f172a" stroke-width="2.0" marker-end="url(#ex-arr)"/>'
        )
        lx, ly = mx, my - 7
        if x1 == x2:
            lx = x1 + 8
            ly = my + 4
            anchor = "start"
        else:
            anchor = "middle"
        svg_parts.append(
            f'  <rect x="{lx - (34 if anchor=="middle" else 2):.1f}" y="{ly - 13:.1f}" width="68" height="17" rx="4" fill="#F8FAFC" opacity="0.92"/>'
        )
        svg_parts.append(
            f'  <text x="{lx:.1f}" y="{ly:.1f}" text-anchor="{anchor}" font-family="{FONT_FAMILY}" font-size="11.5" font-weight="700" fill="#0F766E">{_esc(label)}</text>'
        )
        ex_elements.append(_excalidraw_arrow_element(aidx, x1, y1, x2, y2))

    # Footer badge
    svg_parts.append(
        f'  <text x="32" y="{height-16}" font-family="{FONT_FAMILY}" font-size="12" fill="#475569">Production Serverless Deploy: AWS CloudFront + S3 OAC (Static UI) + Lambda Function URL (/api/*) + DynamoDB Rate-Limiter Layer</text>'
    )
    svg_parts.append("</svg>")

    (DOCS_DIR / "architecture.svg").write_text("\n".join(svg_parts), encoding="utf-8")
    ex_doc = {
        "type": "excalidraw",
        "version": 2,
        "source": "agent-harness-eval-platform",
        "elements": ex_elements,
        "appState": {"viewBackgroundColor": "#F8FAFC", "gridSize": 24},
        "files": {},
    }
    (DOCS_DIR / "architecture.excalidraw").write_text(json.dumps(ex_doc, indent=2), encoding="utf-8")


def build_sequence_diagram() -> None:
    width, height = 1360, 560
    actors = [
        ("Developer / CI", 105, "#CCFBF1", "#0F766E"),
        ("Guardrail Engine", 335, "#FEE2E2", "#B91C1C"),
        ("pgvector Memory", 565, "#E0F2FE", "#0369A1"),
        ("FastMCP Sandbox", 795, "#FEF3C7", "#B45309"),
        ("AWS Bedrock LLM", 1025, "#F3E8FF", "#6D28D9"),
        ("Eval & OTel Gate", 1245, "#D1FAE5", "#047857"),
    ]

    messages = [
        (0, 1, 152, "1. POST /api/run (task prompt + tenant_id)", "#0f172a", False),
        (1, 0, 194, "1b. [If Adversarial] Short-circuit BLOCK (0 LLM tokens, HTTP 200 blocked=true)", "#B91C1C", True),
        (1, 2, 240, "2. Embed query via Titan V2 (256-dim) & cosine top-K recall", "#0369A1", False),
        (2, 1, 278, "3. Return tenant memories (API, DB, PR, security rules)", "#0369A1", True),
        (1, 3, 322, "4. Validate Pydantic args & invoke FastMCP tools (read/search/check/PR)", "#B45309", False),
        (3, 4, 366, "5. Synthesize strict ArtifactSpec JSON with memories + tool outputs", "#6D28D9", False),
        (4, 1, 410, "6. Validate jsonschema + secret/prod-host scan (1x repair if invalid)", "#047857", True),
        (1, 5, 454, "7. Emit gen_ai.* OTel span, score 5 eval dimensions & check CI gate", "#047857", False),
        (5, 0, 498, "8. Return verified ArtifactSpec + trajectory + pass/fail gate verdict", "#0F766E", True),
    ]

    svg_parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}">',
        "  <defs>",
        '    <marker id="seq-arr" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7.5" markerHeight="7.5" orient="auto-start-reverse">',
        '      <path d="M 1 1.5 L 8.8 5 L 1 8.5" fill="none" stroke="#0f172a" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>',
        "    </marker>",
        '    <pattern id="seq-grid" width="24" height="24" patternUnits="userSpaceOnUse">',
        '      <path d="M 24 0 L 0 0 0 24" fill="none" stroke="#cbd5e1" stroke-width="0.7" opacity="0.55"/>',
        "    </pattern>",
        "  </defs>",
        f'  <rect x="0" y="0" width="{width}" height="{height}" rx="8" fill="#F8FAFC"/>',
        f'  <rect x="0" y="0" width="{width}" height="{height}" rx="8" fill="url(#seq-grid)"/>',
        f'  <text x="32" y="40" font-family="{FONT_FAMILY}" font-size="22" font-weight="700" fill="#0f172a">Harness Execution, Guardrail Short-Circuit &amp; Eval Gate Sequence</text>',
        f'  <text x="32" y="64" font-family="{FONT_FAMILY}" font-size="13.5" fill="#475569">Request Lifecycle: Pre-Prompt Safety → Titan V2 Memory Recall → FastMCP Tool Validation → Bedrock Synthesis → 1x Schema Repair → CI Gate</text>',
    ]

    ex_elements: List[Dict[str, Any]] = []
    for idx, (label, cx, fill, stroke) in enumerate(actors):
        bx, by, bw, bh = cx - 88, 84, 176, 42
        p1, p2 = _jitter_rect_paths(bx, by, bw, bh, seed=500 + idx * 13, r=8)
        svg_parts.append(f'  <rect x="{bx}" y="{by}" width="{bw}" height="{bh}" rx="8" fill="{fill}"/>')
        svg_parts.append(f'  <path d="{p1}" fill="none" stroke="{stroke}" stroke-width="2.1"/>')
        svg_parts.append(f'  <path d="{p2}" fill="none" stroke="{stroke}" stroke-width="1.3" opacity="0.5"/>')
        svg_parts.append(
            f'  <text x="{cx}" y="{by+26}" text-anchor="middle" font-family="{FONT_FAMILY}" font-size="13.5" font-weight="700" fill="#0f172a">{_esc(label)}</text>'
        )
        # Lifeline
        svg_parts.append(
            f'  <line x1="{cx}" y1="{by+bh}" x2="{cx}" y2="{height-34}" stroke="#94a3b8" stroke-width="1.6" stroke-dasharray="6 5"/>'
        )
        ex_elements.extend(_excalidraw_box_elements(idx, bx, by, bw, bh, fill, stroke, label, []))

    for midx, (src_i, dst_i, y, text, color, dashed) in enumerate(messages):
        x1 = actors[src_i][1]
        x2 = actors[dst_i][1]
        dx = 6 if x2 > x1 else -6
        dash_attr = ' stroke-dasharray="7 4"' if dashed else ""
        svg_parts.append(
            f'  <line x1="{x1 + dx}" y1="{y}" x2="{x2 - dx}" y2="{y}" stroke="{color}" stroke-width="2.1"{dash_attr} marker-end="url(#seq-arr)"/>'
        )
        lx = min(x1, x2) + 16
        svg_parts.append(
            f'  <rect x="{lx - 4}" y="{y - 21}" width="{max(160, len(text)*6.9):.0f}" height="18" rx="4" fill="#F8FAFC" opacity="0.93"/>'
        )
        svg_parts.append(
            f'  <text x="{lx}" y="{y - 8}" font-family="{FONT_FAMILY}" font-size="12.2" font-weight="700" fill="{color}">{_esc(text)}</text>'
        )
        ex_elements.append(_excalidraw_arrow_element(midx, x1, y, x2, y, stroke=color))

    svg_parts.append(
        f'  <text x="32" y="{height-12}" font-family="{FONT_FAMILY}" font-size="12" fill="#475569">Adversarial prompts terminate in &lt;2ms at Step 1b with zero Bedrock tokens spent; benign tasks produce validated ArtifactSpec JSON with full OTel trace.</text>'
    )
    svg_parts.append("</svg>")

    (DOCS_DIR / "sequence_diagram.svg").write_text("\n".join(svg_parts), encoding="utf-8")
    ex_doc = {
        "type": "excalidraw",
        "version": 2,
        "source": "agent-harness-eval-platform",
        "elements": ex_elements,
        "appState": {"viewBackgroundColor": "#F8FAFC", "gridSize": 24},
        "files": {},
    }
    (DOCS_DIR / "sequence_diagram.excalidraw").write_text(json.dumps(ex_doc, indent=2), encoding="utf-8")


def main() -> None:
    WEB_DIR.mkdir(parents=True, exist_ok=True)
    build_architecture_diagram()
    build_sequence_diagram()
    for fname in ("architecture.svg", "sequence_diagram.svg", "architecture.excalidraw", "sequence_diagram.excalidraw"):
        shutil.copy2(DOCS_DIR / fname, WEB_DIR / fname)
    print("Generated Excalidraw .excalidraw + .svg diagrams in docs/ and copied to web/.")


if __name__ == "__main__":
    main()
