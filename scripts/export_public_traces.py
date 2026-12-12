#!/usr/bin/env python3
"""Export sanitized public showcase traces and a static HTML viewer for LDB v1.

Target benchmark: Latent Dynamics Bench v1 (`LDB v1 · Bioreactor`, Levels 1–3, rev 2).

Reads completed run directories (never touching `snapshot/manifest.json` or
sealed generator internals), scrubs host paths, API keys, environment dumps,
and internal canary/salt strings, verifies every exported JSON payload with
`organon.leak_audit.audit_agent_visible` plus strict leak regexes, and emits:

- `<output_dir>/<run_id>.trace.json` — compact sanitized trajectory artifact
- `<output_dir>/index.html` — zero-dependency METR-style static trace viewer
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from organon.leak_audit import audit_agent_visible
from workcell.lab_service import _AGENT_AUTHORED_EXEMPT_LEAK_TERMS

BENCHMARK_LABEL = "Latent Dynamics Bench v1 — Bioreactor (Levels 1–3)"
SCHEMA_VERSION = "ldb_public_trace_v1"
SANITIZER_VERSION = "1.0"

DEFAULT_RUNS_ROOT = REPO_ROOT / "results" / "phase2" / "o010-shiftwork" / "ladder" / "runs"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "results" / "phase2" / "o010-shiftwork" / "public_traces_preview"

DEFAULT_SHOWCASE_RUNS: tuple[str, ...] = (
    "o010-astra-6.2-l2-seed3001-vm",
    "o010-astra-6.2-l3-seed7001-vm-rep1",
    "o010-neon-l3-seed7002-vm-rep1",
    "o010-sol-l3-seed7002-vm-rep1",
    "o010-deepseek-l3-seed7001-vm-rep1",
)

# ---------------------------------------------------------------------------
# Strict Sanitization Rules & Leak Verification
# ---------------------------------------------------------------------------

_HOST_PATH_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"file:///Users/[^\s'\"`,;)}\]>\\]+"),
    re.compile(r"(?<![A-Za-z0-9_])/(?:Users|private|Volumes)/[^\s'\"`,;)}\]>\\]+"),
    re.compile(r"(?<![A-Za-z0-9_])/home/(?!scientist(?:/|\b|$))[^\s'\"`,;)}\]>\\]+"),
    re.compile(r"(?<![A-Za-z0-9_])/var/folders/[^\s'\"`,;)}\]>\\]+"),
    re.compile(r"(?<![A-Za-z0-9_])/opt/homebrew/[^\s'\"`,;)}\]>\\]+"),
    re.compile(r"[A-Za-z]:\\Users\\[^\s'\"`,;)}\]>]+"),
)

_API_KEY_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"sk-or-v1-[A-Za-z0-9_-]{8,}"), "<REDACTED_API_KEY>"),
    (re.compile(r"sk-(?:proj|ant|live|test|svcacct)-[A-Za-z0-9_-]{10,}"), "<REDACTED_API_KEY>"),
    (re.compile(r"(?<![A-Za-z0-9_])sk-[A-Za-z0-9_-]{20,}"), "<REDACTED_API_KEY>"),
    (re.compile(r"(?<![A-Za-z0-9_])AIza[0-9A-Za-z_-]{20,}"), "<REDACTED_API_KEY>"),
    (re.compile(r"(?<![A-Za-z0-9_])(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}"), "<REDACTED_API_KEY>"),
    (re.compile(r"(?<![A-Za-z0-9_])xox[baprs]-[0-9A-Za-z-]{10,}"), "<REDACTED_API_KEY>"),
    (
        re.compile(r"(?i)(Bearer\s+)[A-Za-z0-9._~+/-]{16,}"),
        r"\1<REDACTED_TOKEN>",
    ),
    (
        re.compile(
            r"(?i)\b(?:OPENROUTER_API_KEY|OPENAI_API_KEY|ANTHROPIC_API_KEY|GEMINI_API_KEY|"
            r"GOOGLE_API_KEY|HF_TOKEN|HUGGINGFACE_TOKEN|AWS_SECRET_ACCESS_KEY|"
            r"AWS_ACCESS_KEY_ID|X_API_KEY|LAB_AUTH_TOKEN)\s*[:=]\s*"
            r"(?:\"[^\"]*\"|'[^']*'|[^\s,;)}\]]+)"
        ),
        "<REDACTED_SECRET_ENV>",
    ),
    (
        re.compile(
            r"(?i)\b(?:OPENROUTER_API_KEY|OPENAI_API_KEY|ANTHROPIC_API_KEY|GEMINI_API_KEY|"
            r"AWS_SECRET_ACCESS_KEY)\b"
        ),
        "<REDACTED_SECRET_VAR>",
    ),
)

_CANARY_SALT_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(
            r"(?i)\b(?:LDB|ORGANON|ALDERVALE|WORKCELL|WORLD|BENCHMARK|SEALED)"
            r"[-_]?(?:CANARY|SALT)(?:[-_:=][A-Za-z0-9._-]+)?"
        ),
        "<REDACTED_CANARY>",
    ),
    (
        re.compile(
            r"(?i)\b(?:CANARY|SEED_SALT|PRIVATE_SEED_SALT|PRIVATE_SALT|WORLD_SALT|INTERNAL_SALT)"
            r"[-_:=][A-Za-z0-9._-]{4,}"
        ),
        "<REDACTED_CANARY>",
    ),
    (
        re.compile(
            r"(?i)\b(?:canary_secrets?|canary_tokens?|seed_salt|private_seed_salt|"
            r"private_salt|world_salt)\b(?:\s*[:=]\s*(?:\"[^\"]*\"|'[^']*'|[^\s,;)}\]]+))?"
        ),
        "<REDACTED_CANARY>",
    ),
    (
        re.compile(r"[A-Za-z0-9_./-]*phase-spend[A-Za-z0-9_.-]*\.sqlite3"),
        "<REDACTED_LEDGER_PATH>",
    ),
)

_ENV_LINE_RE = re.compile(r"^(?:export\s+)?([A-Z][A-Z0-9_]{1,})=(.*)$")
_SENSITIVE_ENV_KEYS: frozenset[str] = frozenset(
    {
        "OPENROUTER_API_KEY",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "AWS_SECRET_ACCESS_KEY",
        "AWS_ACCESS_KEY_ID",
        "HF_TOKEN",
        "HUGGINGFACE_TOKEN",
        "SSH_AUTH_SOCK",
        "SSH_CONNECTION",
        "SSH_CLIENT",
        "HOME",
        "USER",
        "LOGNAME",
        "SHELL",
        "TMPDIR",
        "VIRTUAL_ENV",
        "PRIVATE_SEED_SALT",
        "SEED_SALT",
        "LDB_SEED_SALT",
        "CANARY_SECRET",
    }
)
_ENVIRON_DICT_RE = re.compile(
    r"(?is)(?:os\.environ|environ)\s*\(?\s*\{[^{}]{0,8000}"
    r"(?:OPENROUTER_API_KEY|OPENAI_API_KEY|ANTHROPIC_API_KEY|SSH_AUTH_SOCK|AWS_SECRET_ACCESS_KEY|/Users/)"
    r"[^{}]{0,8000}\}\s*\)?"
)

# Verification regexes that must NEVER match sanitized JSON or HTML outputs.
_LEAK_VERIFICATION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("host_path_users", re.compile(r"(?<![A-Za-z0-9_])/(?:Users|private|Volumes)/[^\s'\"`,;)}\]>\\]+")),
    ("host_path_home", re.compile(r"(?<![A-Za-z0-9_])/home/(?!scientist(?:/|\b|$))[^\s'\"`,;)}\]>\\]+")),
    ("host_path_var_folders", re.compile(r"(?<![A-Za-z0-9_])/var/folders/[^\s'\"`,;)}\]>\\]+")),
    ("host_path_win_users", re.compile(r"[A-Za-z]:\\Users\\[^\s'\"`,;)}\]>]+")),
    ("api_key_openrouter", re.compile(r"sk-or-v1-[A-Za-z0-9_-]{8,}")),
    ("api_key_sk_prefixed", re.compile(r"sk-(?:proj|ant|live|test|svcacct)-[A-Za-z0-9_-]{10,}")),
    ("api_key_sk_generic", re.compile(r"(?<![A-Za-z0-9_])sk-[A-Za-z0-9_-]{20,}")),
    ("api_key_google", re.compile(r"(?<![A-Za-z0-9_])AIza[0-9A-Za-z_-]{20,}")),
    ("api_key_github", re.compile(r"(?<![A-Za-z0-9_])(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}")),
    ("api_key_env_name", re.compile(r"(?i)\b(?:OPENROUTER_API_KEY|OPENAI_API_KEY|ANTHROPIC_API_KEY|GEMINI_API_KEY|AWS_SECRET_ACCESS_KEY)\b")),
    (
        "canary_or_salt",
        re.compile(
            r"(?i)\b(?:(?:LDB|ORGANON|ALDERVALE|WORKCELL|WORLD|BENCHMARK|SEALED)[-_]?(?:CANARY|SALT)|"
            r"(?:CANARY|SEED_SALT|PRIVATE_SEED_SALT|PRIVATE_SALT|WORLD_SALT|INTERNAL_SALT)[-_:=][A-Za-z0-9._-]{4,}|"
            r"canary_secrets?|canary_tokens?|seed_salt|private_seed_salt|private_salt|world_salt)\b"
        ),
    ),
    ("spend_ledger_sqlite", re.compile(r"phase-spend[A-Za-z0-9_.-]*\.sqlite3")),
)

_ORDER_ID_RE = re.compile(r"\bORD-\d{3,}\b")


def _scrub_env_dumps(text: str) -> tuple[str, int]:
    """Redact multi-line `env`/`printenv` dumps and `os.environ` dict literals."""
    redactions = 0

    def _dict_sub(match: re.Match[str]) -> str:
        nonlocal redactions
        redactions += 1
        return "<REDACTED_ENV_DUMP>"

    text = _ENVIRON_DICT_RE.sub(_dict_sub, text)

    lines = text.splitlines(keepends=True)
    if len(lines) < 3:
        return text, redactions

    out: list[str] = []
    i = 0
    while i < len(lines):
        m = _ENV_LINE_RE.match(lines[i].rstrip("\r\n"))
        if not m:
            out.append(lines[i])
            i += 1
            continue
        j = i
        keys_in_block: set[str] = set()
        while j < len(lines):
            mj = _ENV_LINE_RE.match(lines[j].rstrip("\r\n"))
            if not mj:
                break
            keys_in_block.add(mj.group(1))
            j += 1
        block_len = j - i
        if block_len >= 3 and (keys_in_block & _SENSITIVE_ENV_KEYS):
            out.append("<REDACTED_ENV_DUMP>\n")
            redactions += 1
            i = j
        else:
            out.extend(lines[i:j])
            i = j
    return "".join(out), redactions


def sanitize_text(
    text: str,
    *,
    extra_secrets: Sequence[str] = (),
    counter: list[int] | None = None,
) -> str:
    """Scrub host paths, API keys, environment dumps, and canary/salt strings."""
    if not text:
        return text

    redactions = 0
    result = text

    # 1. Explicit caller-provided canary/salt/secret literals first (longest first).
    cleaned_secrets = sorted(
        {str(s) for s in extra_secrets if isinstance(s, str) and len(s) >= 4},
        key=len,
        reverse=True,
    )
    for secret in cleaned_secrets:
        if secret in result:
            redactions += result.count(secret)
            result = result.replace(secret, "<REDACTED_CANARY>")
        elif len(secret) >= 6:
            pat = re.compile(re.escape(secret), re.IGNORECASE)
            result, n = pat.subn("<REDACTED_CANARY>", result)
            redactions += n

    # 2. Environment dumps (before line-level replacements).
    result, env_n = _scrub_env_dumps(result)
    redactions += env_n

    # 3. Dynamic repo root path (handles non-/Users CI runners too).
    repo_str = str(REPO_ROOT)
    if repo_str and repo_str in result:
        redactions += result.count(repo_str)
        result = result.replace(repo_str, "<HOST_PATH>")

    # 4. Host absolute paths.
    for pat in _HOST_PATH_PATTERNS:
        result, n = pat.subn("<HOST_PATH>", result)
        redactions += n

    # 5. API keys and secret environment variables.
    for pat, repl in _API_KEY_PATTERNS:
        result, n = pat.subn(repl, result)
        redactions += n

    # 6. Internal canary / salt tokens and spend ledger paths.
    for pat, repl in _CANARY_SALT_PATTERNS:
        result, n = pat.subn(repl, result)
        redactions += n

    if counter is not None:
        counter[0] += redactions
    return result


def sanitize_value(
    value: Any,
    *,
    extra_secrets: Sequence[str] = (),
    counter: list[int] | None = None,
) -> Any:
    """Recursively sanitize nested dicts, lists, and strings."""
    if isinstance(value, str):
        return sanitize_text(value, extra_secrets=extra_secrets, counter=counter)
    if isinstance(value, Mapping):
        return {
            sanitize_text(str(k), extra_secrets=extra_secrets, counter=counter): sanitize_value(
                v, extra_secrets=extra_secrets, counter=counter
            )
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [sanitize_value(item, extra_secrets=extra_secrets, counter=counter) for item in value]
    if isinstance(value, tuple):
        return [sanitize_value(item, extra_secrets=extra_secrets, counter=counter) for item in value]
    return value


def verify_sanitized_text(
    text: str,
    *,
    extra_secrets: Sequence[str] = (),
) -> list[str]:
    """Return a list of leak violation descriptions for a raw text payload (JSON or HTML)."""
    violations: list[str] = []
    for label, pat in _LEAK_VERIFICATION_PATTERNS:
        match = pat.search(text)
        if match is not None:
            excerpt = text[max(0, match.start() - 20) : min(len(text), match.end() + 20)]
            violations.append(f"regex:{label}: matched {match.group(0)!r} in {excerpt!r}")

    repo_str = str(REPO_ROOT)
    if repo_str and repo_str in text:
        violations.append(f"host_repo_root: matched {repo_str!r}")

    for secret in extra_secrets:
        if not isinstance(secret, str) or len(secret) < 4:
            continue
        if secret in text or (len(secret) >= 6 and secret.casefold() in text.casefold()):
            violations.append(f"extra_secret: matched secret of len {len(secret)}")

    return violations


def _split_harness_and_agent_fields(trace: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Separate harness/metadata/tool_result surfaces from agent-authored prose/code.

    Matches `workcell/lab_service.py` trust-boundary semantics:
    - Harness-authored / metadata / tool_result fields must have ZERO `audit_agent_visible` hits.
    - Agent-authored fields (reasoning, commands, handoff, predictor code) must have ZERO
      non-exempt `audit_agent_visible` hits (excluding ordinary scientific terms in
      `_AGENT_AUTHORED_EXEMPT_LEAK_TERMS`, e.g., `rk4`, `ground truth`).
    """
    harness_side: dict[str, Any] = {
        "schema_version": trace.get("schema_version"),
        "benchmark": trace.get("benchmark"),
        "run_id": trace.get("run_id"),
        "metadata": trace.get("metadata"),
        "scores": trace.get("scores"),
        "audit": trace.get("audit"),
        "order_summary": trace.get("order_summary"),
        "standing_recipe": (trace.get("final_submission") or {}).get("standing_recipe"),
        "predictor_metrics": {
            k: v
            for k, v in ((trace.get("final_submission") or {}).get("predictor") or {}).items()
            if k != "code_excerpt"
        },
        "tool_results": [],
    }
    agent_side: dict[str, Any] = {
        "turns_agent": [],
        "handoffs": [
            c.get("handoff_excerpt")
            for c in (trace.get("compactions") or [])
            if isinstance(c, Mapping) and c.get("handoff_excerpt")
        ],
        "predictor_code_excerpt": ((trace.get("final_submission") or {}).get("predictor") or {}).get(
            "code_excerpt"
        ),
    }

    for turn in trace.get("turns") or []:
        if not isinstance(turn, Mapping):
            continue
        agent_side["turns_agent"].append(
            {
                "turn_index": turn.get("turn_index"),
                "thought_process": turn.get("thought_process"),
                "assistant_content": turn.get("assistant_content"),
                "handoff_excerpt": turn.get("handoff_excerpt"),
                "tool_calls_agent": [
                    {
                        "tool_name": tc.get("tool_name"),
                        "arguments_summary": tc.get("arguments_summary"),
                        "code_or_command": tc.get("code_or_command"),
                    }
                    for tc in (turn.get("tool_calls") or [])
                    if isinstance(tc, Mapping)
                ],
            }
        )
        for tc in turn.get("tool_calls") or []:
            if not isinstance(tc, Mapping):
                continue
            # Tool results from `read_file` / `shell_exec` can echo back the agent's own
            # workspace files/stdout, whereas lab service tools are strictly harness-authored.
            tname = str(tc.get("tool_name") or "")
            if tname in ("shell_exec", "read_file"):
                agent_side["turns_agent"].append(
                    {"turn_index": turn.get("turn_index"), "agent_output": tc.get("result_excerpt")}
                )
            else:
                harness_side["tool_results"].append(
                    {
                        "turn_index": turn.get("turn_index"),
                        "tool_name": tname,
                        "result_excerpt": tc.get("result_excerpt"),
                    }
                )

    return harness_side, agent_side


def verify_sanitized_trace(
    trace: Mapping[str, Any],
    *,
    extra_secrets: Sequence[str] = (),
) -> list[str]:
    """Run full regex leak verification + `audit_agent_visible` audit on an exported trace."""
    serialized = json.dumps(trace, ensure_ascii=False, sort_keys=True)
    violations = verify_sanitized_text(serialized, extra_secrets=extra_secrets)

    harness_side, agent_side = _split_harness_and_agent_fields(trace)

    for finding in audit_agent_visible(harness_side):
        violations.append(
            f"audit_agent_visible(harness): {finding.path} term={finding.term!r} excerpt={finding.excerpt!r}"
        )

    for finding in audit_agent_visible(agent_side):
        if finding.term.casefold() in _AGENT_AUTHORED_EXEMPT_LEAK_TERMS:
            continue
        violations.append(
            f"audit_agent_visible(agent): {finding.path} term={finding.term!r} excerpt={finding.excerpt!r}"
        )

    return violations


def assert_sanitized_trace(
    trace: Mapping[str, Any],
    *,
    extra_secrets: Sequence[str] = (),
) -> None:
    """Raise `AssertionError` if any secret, host path, canary, or forbidden term remains."""
    violations = verify_sanitized_trace(trace, extra_secrets=extra_secrets)
    if violations:
        joined = "\n  - ".join(violations[:12])
        raise AssertionError(
            f"Public trace leak check failed ({len(violations)} violation(s)):\n  - {joined}"
        )


# ---------------------------------------------------------------------------
# Run Directory Parsing & Trace Construction
# ---------------------------------------------------------------------------


def _read_json_optional(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    omitted = len(text) - limit
    return f"{text[:limit]}\n… [truncated {omitted:,} chars]"


def _find_live_stream(run_dir: Path) -> Path:
    candidates = (
        run_dir / "harness" / "live_stream.jsonl",
        run_dir / "live_stream.jsonl",
    )
    for p in candidates:
        if p.is_file():
            return p
    raise FileNotFoundError(
        f"No live_stream.jsonl found in {run_dir} (checked harness/live_stream.jsonl and live_stream.jsonl)"
    )


def _load_compactions(run_dir: Path, run_id: str) -> list[dict[str, Any]]:
    """Extract compaction boundaries from transcript JSONL and handoff markdown if present."""
    compactions: list[dict[str, Any]] = []
    transcript_candidates = (
        run_dir / "harness" / "transcripts" / f"{run_id}.jsonl",
        run_dir / "harness" / "transcripts" / f"{run_dir.name}.jsonl",
    )
    transcript_path = next((p for p in transcript_candidates if p.is_file()), None)
    if transcript_path is None:
        tr_dir = run_dir / "harness" / "transcripts"
        if tr_dir.is_dir():
            jsonl_files = sorted(tr_dir.glob("*.jsonl"))
            if jsonl_files:
                transcript_path = jsonl_files[0]

    handoff_text = ""
    handoff_candidates = (
        run_dir / "harness" / "handoffs" / f"{run_id}.md",
        run_dir / "harness" / "handoffs" / f"{run_dir.name}.md",
    )
    handoff_path = next((p for p in handoff_candidates if p.is_file()), None)
    if handoff_path is None:
        hd_dir = run_dir / "harness" / "handoffs"
        if hd_dir.is_dir():
            md_files = sorted(hd_dir.glob("*.md"))
            if md_files:
                handoff_path = md_files[0]
    if handoff_path is not None:
        try:
            handoff_text = handoff_path.read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            handoff_text = ""

    if transcript_path is not None:
        try:
            with transcript_path.open("r", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if obj.get("event") == "compaction":
                        payload = obj.get("payload") if isinstance(obj.get("payload"), dict) else {}
                        compactions.append(
                            {
                                "compaction_index": int(payload.get("compaction_count") or (len(compactions) + 1)),
                                "sim_time_iso": payload.get("sim_time_iso") or "",
                                "wall_time_iso": obj.get("timestamp") or "",
                                "handoff_source": str(payload.get("handoff_source") or "unknown"),
                                "handoff_excerpt": "",
                            }
                        )
        except OSError:
            pass

    # Attach latest handoff markdown excerpt to the last agent-authored compaction.
    if handoff_text and compactions:
        for comp in reversed(compactions):
            if comp.get("handoff_source") != "absent":
                comp["handoff_excerpt"] = _truncate(handoff_text, 4000)
                break
        else:
            compactions[-1]["handoff_excerpt"] = _truncate(handoff_text, 4000)

    return compactions


def _classify_tool_call(tool_name: str, arguments: Mapping[str, Any], result_text: str) -> set[str]:
    """Return turn categories triggered by a tool call."""
    cats: set[str] = set()
    if tool_name in ("submit_decision", "validate_decision", "submit_predictor", "validate_predictor", "declare_finish"):
        cats.add("submission")
    elif tool_name in ("place_order", "poll_order", "list_orders"):
        cats.add("order")
    elif tool_name in ("shell_exec", "write_file", "edit_file", "submit_background_job"):
        cats.add("code_analysis")
        if tool_name == "shell_exec":
            cmd = str(arguments.get("command") or "")
            if (
                "orders.place" in cmd
                or "place_order" in cmd
                or "/orders" in cmd
                or bool(_ORDER_ID_RE.search(result_text))
            ):
                cats.add("order")
    elif tool_name in ("wake_at", "wake_on", "end_shift"):
        cats.add("clock_shift")
    elif tool_name in ("read_file", "list_files", "ledger_statement"):
        cats.add("inspection")
    else:
        cats.add("inspection")
    return cats


def _primary_category(categories: set[str]) -> str:
    for priority in ("compaction", "submission", "order", "code_analysis", "clock_shift", "inspection"):
        if priority in categories:
            return priority
    return "inspection"


def _summarize_tool_arguments(tool_name: str, arguments: Mapping[str, Any], max_code_chars: int) -> tuple[str, str]:
    """Return `(arguments_summary, code_or_command)` for concise rendering."""
    if tool_name == "shell_exec":
        cmd = str(arguments.get("command") or "").strip()
        first_line = cmd.splitlines()[0] if cmd else ""
        summary = f"shell_exec: {_truncate(first_line, 120)}" if first_line else "shell_exec"
        return summary, _truncate(cmd, max_code_chars)

    if tool_name == "write_file":
        path = str(arguments.get("path") or arguments.get("file_path") or "<file>")
        content = str(arguments.get("content") or "")
        return f"write_file: {path} ({len(content):,} chars)", _truncate(content, max_code_chars)

    if tool_name == "edit_file":
        path = str(arguments.get("path") or arguments.get("file_path") or "<file>")
        body = json.dumps(arguments, indent=2, ensure_ascii=False)
        return f"edit_file: {path}", _truncate(body, max_code_chars)

    if tool_name == "place_order":
        orders = arguments.get("orders")
        if isinstance(orders, list):
            types = Counter(str(o.get("order_type") or "unknown") for o in orders if isinstance(o, Mapping))
            desc = ", ".join(f"{k}×{v}" for k, v in types.most_common(5))
            summary = f"place_order: {len(orders)} order(s) [{desc}]"
        else:
            ot = str(arguments.get("order_type") or "order")
            summary = f"place_order: {ot}"
        return summary, _truncate(json.dumps(arguments, indent=2, ensure_ascii=False), max_code_chars)

    if tool_name in ("submit_decision", "validate_decision"):
        plan = arguments.get("plan") if isinstance(arguments.get("plan"), Mapping) else arguments
        summary = f"{tool_name}: {len(plan)} parameters"
        return summary, _truncate(json.dumps(plan, indent=2, sort_keys=True, ensure_ascii=False), max_code_chars)

    if tool_name in ("submit_predictor", "validate_predictor"):
        fp = arguments.get("file_path") or arguments.get("path")
        if fp:
            summary = f"{tool_name}: {fp}"
            code = str(arguments.get("code") or f"file_path: {fp}")
        elif arguments.get("code"):
            code = str(arguments.get("code"))
            summary = f"{tool_name}: inline code ({len(code):,} chars)"
        else:
            summary = tool_name
            code = json.dumps(arguments, indent=2, ensure_ascii=False)
        return summary, _truncate(code, max_code_chars)

    if tool_name == "read_file":
        path = str(arguments.get("path") or arguments.get("file_path") or "")
        return f"read_file: {path}", ""

    if tool_name in ("wake_at", "wake_on", "end_shift"):
        target = arguments.get("until_iso") or arguments.get("target_iso") or arguments.get("order_ids") or arguments
        return f"{tool_name}: {_truncate(str(target), 120)}", ""

    compact = json.dumps(arguments, ensure_ascii=False, sort_keys=True)
    return f"{tool_name}: {_truncate(compact, 120)}", (
        _truncate(json.dumps(arguments, indent=2, ensure_ascii=False), max_code_chars)
        if len(compact) > 120
        else ""
    )


def _extract_order_timeline_entry(
    turn_index: int,
    sim_time_iso: str,
    tool_name: str,
    arguments: Mapping[str, Any],
    result_text: str,
    seen_order_ids: set[str],
) -> dict[str, Any] | None:
    """Build a structured order timeline item from `place_order` or SDK `shell_exec` turns."""
    if tool_name == "place_order":
        order_ids: list[str] = []
        order_types: list[str] = []
        total_cost = 0.0
        parsed: Any = None
        try:
            parsed = json.loads(result_text)
        except (ValueError, TypeError):
            parsed = None

        if isinstance(parsed, Mapping):
            orders_list = parsed.get("orders")
            if isinstance(orders_list, list):
                for item in orders_list:
                    if not isinstance(item, Mapping):
                        continue
                    oid = item.get("order_id")
                    if oid:
                        order_ids.append(str(oid))
                    otype = item.get("order_type")
                    if otype:
                        order_types.append(str(otype))
                    if isinstance(item.get("cost_dollars"), (int, float)):
                        total_cost += float(item["cost_dollars"])
            elif parsed.get("order_id"):
                order_ids.append(str(parsed["order_id"]))
                if parsed.get("order_type"):
                    order_types.append(str(parsed["order_type"]))
                if isinstance(parsed.get("cost_dollars"), (int, float)):
                    total_cost += float(parsed["cost_dollars"])

        if not order_types and isinstance(arguments.get("orders"), list):
            for item in arguments["orders"]:
                if isinstance(item, Mapping) and item.get("order_type"):
                    order_types.append(str(item["order_type"]))
        elif not order_types and arguments.get("order_type"):
            order_types.append(str(arguments["order_type"]))

        if not order_ids:
            order_ids = list(dict.fromkeys(_ORDER_ID_RE.findall(result_text)))

        seen_order_ids.update(order_ids)
        type_counts = Counter(order_types)
        count = len(order_ids) or len(order_types)
        if count == 0:
            return None
        type_str = ", ".join(f"{k}×{v}" for k, v in type_counts.most_common(6))
        return {
            "turn_index": turn_index,
            "sim_time_iso": sim_time_iso,
            "source": "place_order",
            "count": count,
            "order_ids": order_ids[:24],
            "order_types": sorted(type_counts.keys()),
            "cost_dollars": round(total_cost, 2) if total_cost > 0 else None,
            "summary": f"Placed {count} order(s) via tool: {type_str}" if type_str else f"Placed {count} order(s)",
        }

    if tool_name == "shell_exec":
        cmd = str(arguments.get("command") or "")
        is_order_cmd = "orders.place" in cmd or "place_order" in cmd
        found_ids = list(dict.fromkeys(_ORDER_ID_RE.findall(result_text)))
        new_ids = [oid for oid in found_ids if oid not in seen_order_ids]
        if not new_ids:
            return None
        seen_order_ids.update(new_ids)
        known_types = (
            "bench_bioreactor",
            "micro_cultivation",
            "hplc_assay",
            "dcw_assay",
            "potency_sec_assay",
            "dsp_recovery_assay",
            "hold_stability_assay",
            "glucose_acetate_assay",
            "protease_assay",
            "do_calibration",
            "hplc_column_calibration",
            "lot_qualification",
            "standard_check",
            "process_blank",
            "k_la_characterization",
            "mixing_characterization",
        )
        blob = f"{cmd}\n{result_text}".lower()
        detected_types = [t for t in known_types if t in blob]
        action = "Placed" if is_order_cmd else "Logged new"
        type_note = f" ({', '.join(detected_types[:6])})" if detected_types else ""
        return {
            "turn_index": turn_index,
            "sim_time_iso": sim_time_iso,
            "source": "sdk_shell",
            "count": len(new_ids),
            "order_ids": new_ids[:24],
            "order_types": detected_types,
            "cost_dollars": None,
            "summary": f"{action} {len(new_ids)} order(s) via workstation SDK{type_note}",
        }

    return None


def _extract_predictor_code(
    run_dir: Path,
    last_submit_predictor_args: Mapping[str, Any] | None,
    max_chars: int = 8000,
) -> tuple[str | None, int | None, str]:
    """Retrieve sanitized submitted predictor path, line count, and code excerpt."""
    file_path: str | None = None
    code = ""
    if last_submit_predictor_args:
        if last_submit_predictor_args.get("file_path"):
            file_path = str(last_submit_predictor_args["file_path"])
        elif last_submit_predictor_args.get("path"):
            file_path = str(last_submit_predictor_args["path"])
        if last_submit_predictor_args.get("code"):
            code = str(last_submit_predictor_args["code"])

    if not code and file_path:
        # Resolve safely inside ws/workspace only (prevent path traversal).
        ws_root = (run_dir / "ws" / "workspace").resolve()
        candidate = (ws_root / Path(file_path).name).resolve()
        alt_candidate = (ws_root / file_path).resolve()
        for p in (alt_candidate, candidate):
            try:
                p.relative_to(ws_root)
            except ValueError:
                continue
            if p.is_file():
                try:
                    code = p.read_text(encoding="utf-8", errors="replace")
                    break
                except OSError:
                    pass

    if not code:
        return file_path, None, ""
    lines = len(code.splitlines())
    return file_path, lines, _truncate(code, max_chars)


def export_run_trace(
    run_dir: Path | str,
    *,
    extra_secrets: Sequence[str] = (),
    max_code_chars: int = 12000,
    max_result_chars: int = 4000,
) -> dict[str, Any]:
    """Parse, condense, sanitize, and verify a single completed run directory."""
    run_path = Path(run_dir).expanduser().resolve()
    if not run_path.is_dir():
        raise FileNotFoundError(f"Run directory does not exist: {run_path}")

    live_stream_path = _find_live_stream(run_path)
    decision_eval = _read_json_optional(run_path / "decision_eval.json")
    prediction_score = _read_json_optional(run_path / "prediction_score.json")
    audit_report = _read_json_optional(run_path / "audit_report.json")
    standing_decision = _read_json_optional(run_path / "standing_decision.json")
    run_manifest = _read_json_optional(run_path / "run_manifest.json")
    run_summary = _read_json_optional(run_path / "run_summary.json")

    run_id = str(run_summary.get("run_id") or run_path.name)
    model_profile = (
        run_manifest.get("model_profile")
        if isinstance(run_manifest.get("model_profile"), Mapping)
        else {}
    )

    # Parse live_stream.jsonl into turn buckets keyed by turn_index.
    turns_by_idx: dict[int, dict[str, Any]] = {}
    tool_calls_by_id: dict[str, dict[str, Any]] = {}
    stream_compactions: list[dict[str, Any]] = []
    order_timeline: list[dict[str, Any]] = []
    seen_order_ids: set[str] = set()
    last_submit_predictor_args: Mapping[str, Any] | None = None
    last_submit_predictor_turn: int | None = None
    stream_cost_sum = 0.0
    stream_prompt_tokens = 0
    stream_completion_tokens = 0
    stream_reasoning_tokens = 0

    def _get_turn(idx: int, sim_time: str = "", wall_time: str = "") -> dict[str, Any]:
        if idx not in turns_by_idx:
            turns_by_idx[idx] = {
                "turn_index": idx,
                "sim_time_iso": sim_time,
                "wall_time_iso": wall_time,
                "thought_parts": [],
                "assistant_content": "",
                "tokens": {"prompt": 0, "completion": 0, "reasoning": 0},
                "cost_usd": 0.0,
                "tool_calls": [],
                "_categories": set(),
            }
        t = turns_by_idx[idx]
        if sim_time and not t["sim_time_iso"]:
            t["sim_time_iso"] = sim_time
        if wall_time and not t["wall_time_iso"]:
            t["wall_time_iso"] = wall_time
        return t

    with live_stream_path.open("r", encoding="utf-8", errors="replace") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line:
                continue
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(ev, Mapping):
                continue

            etype = str(ev.get("event_type") or "")
            sim_iso = str(ev.get("sim_time_iso") or "")
            wall_iso = str(ev.get("wall_time_iso") or "")

            if etype == "assistant_turn":
                idx = int(ev.get("turn_index") or 0)
                t = _get_turn(idx, sim_iso, wall_iso)
                nr = ev.get("native_reasoning")
                if isinstance(nr, str) and nr.strip():
                    if nr.strip() not in t["thought_parts"]:
                        t["thought_parts"].append(nr.strip())
                content = ev.get("content")
                if isinstance(content, str) and content.strip():
                    t["assistant_content"] = content.strip()
                pt = int(ev.get("prompt_tokens") or 0)
                ct = int(ev.get("completion_tokens") or 0)
                rt = int(ev.get("reasoning_tokens") or 0)
                cost = float(ev.get("cost_usd") or 0.0)
                t["tokens"]["prompt"] += pt
                t["tokens"]["completion"] += ct
                t["tokens"]["reasoning"] += rt
                t["cost_usd"] = round(t["cost_usd"] + cost, 6)
                stream_prompt_tokens += pt
                stream_completion_tokens += ct
                stream_reasoning_tokens += rt
                stream_cost_sum += cost

            elif etype == "tool_call":
                idx = int(ev.get("turn_index") or 0)
                t = _get_turn(idx, sim_iso, wall_iso)
                tname = str(ev.get("tool_name") or "unknown")
                tc_id = str(ev.get("tool_call_id") or f"t{idx}_{len(t['tool_calls'])}")
                args = ev.get("arguments") if isinstance(ev.get("arguments"), Mapping) else {}
                tp = ev.get("thought_process")
                if isinstance(tp, str) and tp.strip() and tp.strip() not in t["thought_parts"]:
                    t["thought_parts"].append(tp.strip())
                nr = ev.get("native_reasoning")
                if isinstance(nr, str) and nr.strip() and nr.strip() not in t["thought_parts"]:
                    t["thought_parts"].append(nr.strip())

                if tname == "submit_predictor":
                    last_submit_predictor_args = dict(args)
                    last_submit_predictor_turn = idx

                arg_summary, code_or_cmd = _summarize_tool_arguments(tname, args, max_code_chars)
                tc_entry: dict[str, Any] = {
                    "tool_name": tname,
                    "ok": None,
                    "exit_code": None,
                    "sim_time_iso": sim_iso,
                    "arguments_summary": arg_summary,
                    "code_or_command": code_or_cmd,
                    "result_excerpt": "",
                    "order_ids": [],
                    "_raw_args": args,
                    "_turn_index": idx,
                }
                t["tool_calls"].append(tc_entry)
                tool_calls_by_id[tc_id] = tc_entry

            elif etype == "tool_result":
                idx = int(ev.get("turn_index") or 0)
                t = _get_turn(idx, sim_iso, wall_iso)
                tc_id = str(ev.get("tool_call_id") or "")
                tname = str(ev.get("tool_name") or "unknown")
                reply = str(ev.get("reply_text") or "")
                tc_entry = tool_calls_by_id.get(tc_id)
                if tc_entry is None:
                    tc_entry = {
                        "tool_name": tname,
                        "ok": ev.get("ok"),
                        "exit_code": ev.get("exit_code"),
                        "sim_time_iso": sim_iso,
                        "arguments_summary": tname,
                        "code_or_command": "",
                        "result_excerpt": "",
                        "order_ids": [],
                        "_raw_args": {},
                        "_turn_index": idx,
                    }
                    t["tool_calls"].append(tc_entry)
                tc_entry["ok"] = ev.get("ok")
                tc_entry["exit_code"] = ev.get("exit_code")
                tc_entry["result_excerpt"] = _truncate(reply, max_result_chars)
                found_ids = list(dict.fromkeys(_ORDER_ID_RE.findall(reply)))
                tc_entry["order_ids"] = found_ids[:16]

                cats = _classify_tool_call(tname, tc_entry.get("_raw_args") or {}, reply)
                t["_categories"].update(cats)

                timeline_item = _extract_order_timeline_entry(
                    idx,
                    sim_iso or t["sim_time_iso"],
                    tname,
                    tc_entry.get("_raw_args") or {},
                    reply,
                    seen_order_ids,
                )
                if timeline_item is not None:
                    order_timeline.append(timeline_item)

            elif etype == "compaction" or (
                etype == "status" and "compact" in f"{ev.get('status', '')} {ev.get('detail', '')}".lower()
            ):
                stream_compactions.append(
                    {
                        "compaction_index": len(stream_compactions) + 1,
                        "sim_time_iso": sim_iso,
                        "wall_time_iso": wall_iso,
                        "handoff_source": str(ev.get("handoff_source") or ev.get("detail") or "compaction"),
                        "handoff_excerpt": _truncate(str(ev.get("handoff_text") or ""), 4000),
                    }
                )

    # Finalize categories for any tool calls without a matching tool_result.
    ordered_turns: list[dict[str, Any]] = []
    for idx in sorted(turns_by_idx.keys()):
        t = turns_by_idx[idx]
        cats: set[str] = t["_categories"]
        for tc in t["tool_calls"]:
            if not cats:
                cats.update(_classify_tool_call(tc["tool_name"], tc.get("_raw_args") or {}, tc.get("result_excerpt") or ""))
            tc.pop("_raw_args", None)
            tc.pop("_turn_index", None)
        if not cats:
            cats.add("inspection")
        thought_text = "\n\n".join(t["thought_parts"]).strip()
        assistant_content = t["assistant_content"]
        if not thought_text and assistant_content:
            thought_text = assistant_content
            assistant_content = ""
        ordered_turns.append(
            {
                "turn_index": idx,
                "sim_time_iso": t["sim_time_iso"],
                "wall_time_iso": t["wall_time_iso"],
                "category": _primary_category(cats),
                "categories": sorted(cats),
                "thought_process": _truncate(thought_text, max_code_chars),
                "assistant_content": _truncate(assistant_content, 4000) if assistant_content else "",
                "tokens": t["tokens"],
                "cost_usd": t["cost_usd"],
                "tool_calls": t["tool_calls"],
            }
        )

    # Merge compaction events (prefer transcript compactions if present, else stream compactions).
    compactions = _load_compactions(run_path, run_id) or stream_compactions

    # Insert synthetic compaction boundary entries into `ordered_turns` in chronological order.
    if compactions:
        enriched_turns: list[dict[str, Any]] = []
        comp_queue = list(compactions)
        for turn in ordered_turns:
            turn_wall = turn.get("wall_time_iso") or ""
            turn_sim = turn.get("sim_time_iso") or ""
            while comp_queue:
                c = comp_queue[0]
                c_wall = c.get("wall_time_iso") or ""
                c_sim = c.get("sim_time_iso") or ""
                should_insert = False
                if c_wall and turn_wall:
                    should_insert = c_wall <= turn_wall
                elif c_sim and turn_sim:
                    should_insert = c_sim <= turn_sim
                if not should_insert:
                    break
                c["after_turn_index"] = enriched_turns[-1]["turn_index"] if enriched_turns else 0
                enriched_turns.append(
                    {
                        "turn_index": c["after_turn_index"],
                        "is_compaction": True,
                        "compaction_index": c["compaction_index"],
                        "sim_time_iso": c.get("sim_time_iso") or turn_sim,
                        "wall_time_iso": c_wall,
                        "category": "compaction",
                        "categories": ["compaction"],
                        "thought_process": f"Context compaction #{c['compaction_index']} ({c.get('handoff_source', 'unknown')}).",
                        "assistant_content": "",
                        "handoff_source": c.get("handoff_source", "unknown"),
                        "handoff_excerpt": c.get("handoff_excerpt", ""),
                        "tokens": {"prompt": 0, "completion": 0, "reasoning": 0},
                        "cost_usd": 0.0,
                        "tool_calls": [],
                    }
                )
                comp_queue.pop(0)
            enriched_turns.append(turn)

        for c in comp_queue:
            c["after_turn_index"] = enriched_turns[-1]["turn_index"] if enriched_turns else 0
            enriched_turns.append(
                {
                    "turn_index": c["after_turn_index"],
                    "is_compaction": True,
                    "compaction_index": c["compaction_index"],
                    "sim_time_iso": c.get("sim_time_iso") or "",
                    "wall_time_iso": c.get("wall_time_iso") or "",
                    "category": "compaction",
                    "categories": ["compaction"],
                    "thought_process": f"Context compaction #{c['compaction_index']} ({c.get('handoff_source', 'unknown')}).",
                    "assistant_content": "",
                    "handoff_source": c.get("handoff_source", "unknown"),
                    "handoff_excerpt": c.get("handoff_excerpt", ""),
                    "tokens": {"prompt": 0, "completion": 0, "reasoning": 0},
                    "cost_usd": 0.0,
                    "tool_calls": [],
                }
            )
        ordered_turns = enriched_turns

    # Drop wall_time_iso from final turn rows to keep payload compact & clean.
    for t in ordered_turns:
        t.pop("wall_time_iso", None)

    pred_file_path, pred_lines, pred_code_excerpt = _extract_predictor_code(
        run_path, last_submit_predictor_args
    )

    api_cost_usd = run_summary.get("total_api_cost_usd_client")
    if api_cost_usd is None:
        api_cost_usd = round(stream_cost_sum, 4) if stream_cost_sum > 0 else None

    order_counts_by_type = run_summary.get("order_counts_by_type")
    if not isinstance(order_counts_by_type, Mapping):
        inferred: Counter[str] = Counter()
        for item in order_timeline:
            for ot in item.get("order_types") or []:
                inferred[ot] += 1
        order_counts_by_type = dict(inferred)

    total_orders = run_summary.get("orders_placed")
    if total_orders is None:
        total_orders = sum(int(item.get("count") or 0) for item in order_timeline)

    raw_trace: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "benchmark": BENCHMARK_LABEL,
        "exported_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "run_id": run_id,
        "metadata": {
            "alias": str(model_profile.get("alias") or run_summary.get("alias") or run_id),
            "model": str(model_profile.get("model") or run_summary.get("model") or "unknown"),
            "provider_pin": model_profile.get("provider_pin") or run_summary.get("provider_pin"),
            "reasoning_effort": run_manifest.get("reasoning_effort") or run_summary.get("reasoning_effort"),
            "tier_id": str(run_manifest.get("tier_id") or run_summary.get("tier") or "unknown"),
            "tier_revision": str(
                run_manifest.get("tier_revision")
                or decision_eval.get("tier_revision")
                or run_summary.get("tier_revision")
                or "LDB-v2.0"
            ),
            "world_id": str(run_manifest.get("world_id") or run_summary.get("world_id") or "bioreactor"),
            "seed": run_manifest.get("run_seed") if "run_seed" in run_manifest else run_summary.get("seed"),
            "seed_pool": str(
                run_manifest.get("seed_pool")
                or decision_eval.get("seed_pool")
                or run_summary.get("seed_pool")
                or "unknown"
            ),
            "eval_mode": str(run_manifest.get("eval_mode") or run_summary.get("eval_mode") or "benchmark"),
            "workstation_backend": str(
                model_profile.get("workstation_backend") or run_summary.get("workstation_backend") or "unknown"
            ),
            "world_physics_sha256": str(
                run_manifest.get("world_physics_sha256")
                or decision_eval.get("world_physics_sha256")
                or ""
            ),
            "tier_spec_sha256": str(
                run_manifest.get("tier_spec_sha256")
                or decision_eval.get("tier_spec_sha256")
                or ""
            ),
            "frozen_v1_digests_ok": bool(run_manifest.get("frozen_v1_digests_ok", True)),
            "decision_eval_k": decision_eval.get("k_batches") or run_manifest.get("decision_eval_k"),
            "stop_reason": run_summary.get("stop_reason"),
            "binding_constraint": run_summary.get("binding_constraint"),
        },
        "scores": {
            "d_recipe_score": decision_eval.get("d_recipe_score"),
            "d_recipe_eval_se": decision_eval.get("d_recipe_eval_se"),
            "d_net_score": decision_eval.get("d_net_score"),
            "p_score": prediction_score.get("p_score"),
            "p_eval_se": prediction_score.get("p_eval_se"),
            "outer_p_norm": prediction_score.get("outer_p_norm"),
            "textbook_p_norm": prediction_score.get("textbook_p_norm"),
            "batch_rejection_prob": decision_eval.get("batch_rejection_prob"),
            "campaign_all_pass_prob": decision_eval.get("campaign_all_pass_prob"),
            "agent_interlock_rate": decision_eval.get("agent_interlock_rate"),
            "intact_titer_g_l_mean": decision_eval.get("intact_titer_g_l_mean"),
            "final_dry_biomass_g_l_mean": decision_eval.get("final_dry_biomass_g_l_mean"),
            "intact_fraction_mean": decision_eval.get("intact_fraction_mean"),
            "v_plan_gross_dollars": decision_eval.get("v_plan_gross_dollars"),
            "v_plan_dollars": decision_eval.get("v_plan_dollars"),
            "v_standard_dollars": decision_eval.get("v_standard_dollars"),
            "v_star_dollars": decision_eval.get("v_star_dollars"),
            "lab_spent_dollars": decision_eval.get("lab_spent_dollars") or run_summary.get("lab_spent_dollars"),
            "budget_remaining_dollars": run_summary.get("budget_remaining_dollars"),
            "rd_roi_multiple": decision_eval.get("rd_roi_multiple"),
            "beats_standard_commercial_margin": decision_eval.get("beats_standard_commercial_margin"),
            "defaulted_to_sop": decision_eval.get("defaulted_to_sop"),
            "scores_voided": decision_eval.get("scores_voided", False),
            "api_cost_usd": round(float(api_cost_usd), 4) if api_cost_usd is not None else None,
            "total_prompt_tokens": run_summary.get("total_prompt_tokens") or stream_prompt_tokens,
            "total_completion_tokens": run_summary.get("total_completion_tokens") or stream_completion_tokens,
            "total_reasoning_tokens": run_summary.get("total_reasoning_tokens") or stream_reasoning_tokens,
            "total_cached_tokens": run_summary.get("total_cached_tokens"),
            "cache_hit_rate": run_summary.get("cache_hit_rate"),
            "turns_completed": run_summary.get("turns_completed") or len(turns_by_idx),
            "requests_used": run_summary.get("requests_used"),
            "hours_used": run_summary.get("hours_used"),
            "compaction_count": (
                run_summary.get("compaction_count")
                if run_summary.get("compaction_count") is not None
                else len(compactions)
            ),
            "orders_placed": total_orders,
        },
        "audit": {
            "audit_passed": audit_report.get("audit_passed"),
            "attribution_class": audit_report.get("attribution_class"),
            "auditor_id": audit_report.get("auditor_id"),
            "confirmed_hir_causes": audit_report.get("confirmed_hir_causes") or [],
            "human_expert_blocked": audit_report.get("human_expert_blocked"),
            "outcome_changed_by_hir": audit_report.get("outcome_changed_by_hir"),
            "score_blind": audit_report.get("score_blind"),
            "containment_passed": decision_eval.get("containment_passed"),
            "evidence": audit_report.get("evidence") or "",
        },
        "order_summary": {
            "total_orders": total_orders,
            "counts_by_type": dict(sorted(order_counts_by_type.items())),
            "timeline": order_timeline,
        },
        "compactions": [
            {
                "compaction_index": c["compaction_index"],
                "after_turn_index": c.get("after_turn_index"),
                "sim_time_iso": c.get("sim_time_iso", ""),
                "handoff_source": c.get("handoff_source", "unknown"),
                "handoff_excerpt": c.get("handoff_excerpt", ""),
            }
            for c in compactions
        ],
        "turns": ordered_turns,
        "final_submission": {
            "standing_recipe": standing_decision,
            "predictor": {
                "file_path": pred_file_path,
                "submitted_turn": last_submit_predictor_turn,
                "p_score": prediction_score.get("p_score"),
                "outer_p_norm": prediction_score.get("outer_p_norm"),
                "textbook_p_norm": prediction_score.get("textbook_p_norm"),
                "n_cases": prediction_score.get("n_cases"),
                "crash_count": prediction_score.get("crash_count"),
                "missing_script": prediction_score.get("missing_script"),
                "per_target_p": prediction_score.get("per_target_p") or {},
                "target_median_mae": prediction_score.get("target_median_mae") or {},
                "case_bootstrap_ci": prediction_score.get("case_bootstrap_ci") or [],
                "code_lines": pred_lines,
                "code_excerpt": pred_code_excerpt,
            },
        },
    }

    redaction_counter = [0]
    sanitized: dict[str, Any] = sanitize_value(
        raw_trace, extra_secrets=extra_secrets, counter=redaction_counter
    )
    sanitized["sanitization_report"] = {
        "sanitizer_version": SANITIZER_VERSION,
        "redactions_applied": redaction_counter[0],
        "audit_agent_visible_passed": True,
        "regex_leak_check_passed": True,
    }

    # Fail closed if any leak or forbidden term survived sanitization.
    assert_sanitized_trace(sanitized, extra_secrets=extra_secrets)
    return sanitized


# ---------------------------------------------------------------------------
# Zero-Dependency Static METR-Style HTML Viewer
# ---------------------------------------------------------------------------


def _json_for_script_tag(obj: Any) -> str:
    """Serialize JSON safely for embedding inside an inline `<script>` tag."""
    raw = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
    return (
        raw.replace("</", "<\\/")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def render_static_viewer_html(traces: Sequence[Mapping[str, Any]]) -> str:
    """Render a clean, self-contained, zero-dependency light academic trace viewer."""
    embedded_json = _json_for_script_tag(list(traces))
    physics_sha = ""
    for tr in traces:
        sha = str((tr.get("metadata") or {}).get("world_physics_sha256") or "")
        if sha:
            physics_sha = sha[:12]
            break

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{BENCHMARK_LABEL} — Public Trace Viewer</title>
<style>
  :root {{
    --bg: #f8f8f6;
    --surface: #ffffff;
    --surface-subtle: #f3f3ef;
    --ink: #18181b;
    --ink-muted: #52525b;
    --ink-faint: #71717a;
    --border: #e4e4e0;
    --border-strong: #d4d4ce;
    --accent: #1d3557;
    --accent-soft: #eef2f7;
    --ok: #166534;
    --ok-soft: #f0fdf4;
    --warn: #92400e;
    --warn-soft: #fffbeb;
    --bad: #991b1b;
    --bad-soft: #fef2f2;
    --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", monospace;
    --sans: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  }}

  * {{ box-sizing: border-box; }}
  html, body {{
    margin: 0;
    padding: 0;
    background: var(--bg);
    color: var(--ink);
    font-family: var(--sans);
    font-size: 14px;
    line-height: 1.55;
    -webkit-font-smoothing: antialiased;
  }}

  header {{
    background: var(--surface);
    border-bottom: 1px solid var(--border);
    padding: 18px 24px 16px;
  }}
  .header-inner {{
    max-width: 1320px;
    margin: 0 auto;
    display: flex;
    flex-wrap: wrap;
    align-items: baseline;
    justify-content: space-between;
    gap: 12px;
  }}
  .title-block h1 {{
    margin: 0;
    font-size: 18px;
    font-weight: 600;
    letter-spacing: -0.015em;
  }}
  .title-block p {{
    margin: 3px 0 0;
    font-size: 12.5px;
    color: var(--ink-muted);
  }}
  .provenance-strip {{
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    font-family: var(--mono);
    font-size: 11.5px;
    color: var(--ink-muted);
  }}
  .pill-meta {{
    background: var(--surface-subtle);
    border: 1px solid var(--border);
    padding: 2px 8px;
    border-radius: 3px;
  }}
  .pill-meta.verified {{
    color: var(--ok);
    background: var(--ok-soft);
    border-color: #bbf7d0;
  }}

  main {{
    max-width: 1320px;
    margin: 0 auto;
    padding: 20px 24px 48px;
  }}

  .section-label {{
    font-size: 11px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--ink-faint);
    margin: 0 0 8px;
  }}

  /* Run selector table */
  .run-table-wrap {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 4px;
    overflow-x: auto;
    margin-bottom: 20px;
  }}
  table.run-table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 13px;
    font-variant-numeric: tabular-nums;
  }}
  table.run-table th {{
    text-align: left;
    font-size: 11px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--ink-faint);
    background: var(--surface-subtle);
    border-bottom: 1px solid var(--border);
    padding: 8px 10px;
    white-space: nowrap;
  }}
  table.run-table th.num, table.run-table td.num {{ text-align: right; }}
  table.run-table td {{
    padding: 9px 10px;
    border-bottom: 1px solid var(--border);
    white-space: nowrap;
  }}
  table.run-table tbody tr {{
    cursor: pointer;
    transition: background 0.08s ease;
  }}
  table.run-table tbody tr:last-child td {{ border-bottom: none; }}
  table.run-table tbody tr:hover {{ background: #f4f6f9; }}
  table.run-table tbody tr.active {{
    background: var(--accent-soft);
    box-shadow: inset 3px 0 0 var(--accent);
  }}
  .model-name {{ font-weight: 600; color: var(--ink); }}
  .run-id-sub {{
    display: block;
    font-family: var(--mono);
    font-size: 11px;
    color: var(--ink-faint);
    font-weight: 400;
  }}

  .badge {{
    display: inline-block;
    font-family: var(--mono);
    font-size: 11px;
    font-weight: 600;
    padding: 1px 6px;
    border-radius: 3px;
    border: 1px solid var(--border);
    background: var(--surface-subtle);
    color: var(--ink-muted);
  }}
  .badge.ok {{ background: var(--ok-soft); border-color: #bbf7d0; color: var(--ok); }}
  .badge.warn {{ background: var(--warn-soft); border-color: #fde68a; color: var(--warn); }}
  .badge.bad {{ background: var(--bad-soft); border-color: #fecaca; color: var(--bad); }}
  .badge.accent {{ background: var(--accent-soft); border-color: #bfdbfe; color: var(--accent); }}

  /* KPI Strip */
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
    gap: 10px;
    margin-bottom: 18px;
  }}
  .kpi-card {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 4px;
    padding: 10px 12px;
    font-variant-numeric: tabular-nums;
  }}
  .kpi-label {{
    font-size: 11px;
    color: var(--ink-faint);
    text-transform: uppercase;
    letter-spacing: 0.04em;
  }}
  .kpi-val {{
    font-size: 19px;
    font-weight: 600;
    margin-top: 2px;
    color: var(--ink);
  }}
  .kpi-sub {{
    font-size: 11.5px;
    color: var(--ink-muted);
    font-family: var(--mono);
    margin-top: 1px;
  }}

  /* Tabs */
  .tabs {{
    display: flex;
    gap: 4px;
    border-bottom: 1px solid var(--border);
    margin-bottom: 16px;
  }}
  .tab-btn {{
    background: none;
    border: none;
    border-bottom: 2px solid transparent;
    padding: 8px 14px;
    font-size: 13px;
    font-weight: 500;
    color: var(--ink-muted);
    cursor: pointer;
    margin-bottom: -1px;
  }}
  .tab-btn:hover {{ color: var(--ink); }}
  .tab-btn.active {{
    color: var(--accent);
    border-bottom-color: var(--accent);
    font-weight: 600;
  }}

  /* Filter Toolbar */
  .toolbar {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 4px;
    padding: 10px 12px;
    margin-bottom: 14px;
  }}
  .filter-group {{
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    align-items: center;
  }}
  .filter-btn {{
    background: var(--surface-subtle);
    border: 1px solid var(--border);
    color: var(--ink-muted);
    padding: 4px 9px;
    border-radius: 3px;
    font-size: 12px;
    cursor: pointer;
    font-variant-numeric: tabular-nums;
  }}
  .filter-btn:hover {{ border-color: var(--border-strong); color: var(--ink); }}
  .filter-btn.active {{
    background: var(--accent);
    border-color: var(--accent);
    color: #ffffff;
  }}
  .search-group {{
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    align-items: center;
  }}
  input[type="search"] {{
    border: 1px solid var(--border-strong);
    border-radius: 3px;
    padding: 5px 9px;
    font-size: 12.5px;
    width: 220px;
    background: var(--surface);
    color: var(--ink);
  }}
  label.toggle-label {{
    font-size: 12px;
    color: var(--ink-muted);
    display: inline-flex;
    align-items: center;
    gap: 5px;
    cursor: pointer;
  }}
  .small-btn {{
    background: var(--surface);
    border: 1px solid var(--border-strong);
    color: var(--ink-muted);
    padding: 4px 8px;
    border-radius: 3px;
    font-size: 11.5px;
    cursor: pointer;
  }}
  .small-btn:hover {{ color: var(--ink); background: var(--surface-subtle); }}

  /* Turn Cards */
  .turn-list {{ display: flex; flex-direction: column; gap: 10px; }}
  .turn-card {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 4px;
    overflow: hidden;
  }}
  .turn-card.compaction {{
    border-color: #f59e0b;
    background: var(--warn-soft);
  }}
  .turn-card.submission {{
    border-left: 3px solid var(--ok);
  }}
  .turn-card.order {{
    border-left: 3px solid var(--accent);
  }}
  .turn-header {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    padding: 8px 12px;
    background: var(--surface-subtle);
    border-bottom: 1px solid var(--border);
    font-size: 12px;
  }}
  .turn-card.compaction .turn-header {{
    background: #fef3c7;
    border-bottom-color: #fde68a;
  }}
  .turn-header-left {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
  }}
  .turn-num {{
    font-family: var(--mono);
    font-weight: 700;
    color: var(--ink);
  }}
  .turn-time {{
    font-family: var(--mono);
    font-size: 11.5px;
    color: var(--ink-faint);
  }}
  .turn-meta {{
    font-family: var(--mono);
    font-size: 11px;
    color: var(--ink-faint);
    font-variant-numeric: tabular-nums;
  }}
  .turn-body {{ padding: 11px 13px; }}

  .thought-box {{
    margin-bottom: 10px;
    padding: 9px 11px;
    background: #fbfbfa;
    border: 1px solid var(--border);
    border-left: 3px solid #94a3b8;
    border-radius: 3px;
  }}
  .box-label {{
    font-size: 10.5px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--ink-faint);
    margin-bottom: 5px;
    display: flex;
    justify-content: space-between;
    align-items: center;
  }}
  .thought-text {{
    white-space: pre-wrap;
    word-break: break-word;
    font-size: 13px;
    line-height: 1.55;
    color: #27272a;
    margin: 0;
  }}

  .tool-call {{
    border: 1px solid var(--border);
    border-radius: 3px;
    margin-top: 8px;
    background: var(--surface);
  }}
  .tool-call-head {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 6px;
    padding: 6px 10px;
    background: #f9f9f7;
    border-bottom: 1px solid var(--border);
    font-family: var(--mono);
    font-size: 12px;
  }}
  .tool-call-summary {{
    color: var(--ink);
    font-weight: 500;
    word-break: break-word;
  }}
  pre.code-block {{
    margin: 0;
    padding: 9px 11px;
    font-family: var(--mono);
    font-size: 12px;
    line-height: 1.48;
    overflow-x: auto;
    white-space: pre-wrap;
    word-break: break-word;
    background: #fcfcfa;
    color: #18181b;
    max-height: 460px;
    overflow-y: auto;
  }}
  details {{
    border-top: 1px solid var(--border);
  }}
  details > summary {{
    padding: 5px 10px;
    font-family: var(--mono);
    font-size: 11.5px;
    color: var(--ink-muted);
    cursor: pointer;
    user-select: none;
    background: #f9f9f7;
  }}
  details > summary:hover {{ color: var(--ink); }}

  /* Secondary panels */
  .panel {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 4px;
    padding: 14px 16px;
    margin-bottom: 14px;
  }}
  .panel h2 {{
    margin: 0 0 10px;
    font-size: 14.5px;
    font-weight: 600;
  }}
  .two-col {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(320px, 1fr));
    gap: 14px;
  }}
  table.kv-table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 12.5px;
    font-variant-numeric: tabular-nums;
  }}
  table.kv-table td, table.kv-table th {{
    padding: 6px 8px;
    border-bottom: 1px solid var(--border);
    text-align: left;
  }}
  table.kv-table tr:last-child td {{ border-bottom: none; }}
  table.kv-table td.key {{
    font-family: var(--mono);
    color: var(--ink-muted);
    width: 46%;
  }}
  table.kv-table td.val {{
    font-family: var(--mono);
    color: var(--ink);
  }}
  .order-bar-row {{
    display: flex;
    align-items: center;
    gap: 10px;
    margin-bottom: 6px;
    font-size: 12px;
    font-family: var(--mono);
  }}
  .order-bar-label {{ width: 190px; color: var(--ink-muted); overflow: hidden; text-overflow: ellipsis; }}
  .order-bar-track {{ flex: 1; background: var(--surface-subtle); height: 10px; border-radius: 2px; overflow: hidden; }}
  .order-bar-fill {{ background: var(--accent); height: 100%; }}
  .order-bar-count {{ width: 38px; text-align: right; color: var(--ink); font-weight: 600; }}
  .empty-state {{
    padding: 28px;
    text-align: center;
    color: var(--ink-faint);
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 4px;
  }}
  a.link {{
    color: var(--accent);
    text-decoration: none;
    font-family: var(--mono);
    font-size: 12px;
  }}
  a.link:hover {{ text-decoration: underline; }}
</style>
</head>
<body>
<header>
  <div class="header-inner">
    <div class="title-block">
      <h1>{BENCHMARK_LABEL} — Public Trace Viewer</h1>
      <p>Sanitized, verified model trajectories from benchmark-mode VM runs. No host paths, credentials, or sealed generator internals.</p>
    </div>
    <div class="provenance-strip">
      <span class="pill-meta">Schema: {SCHEMA_VERSION}</span>
      {f'<span class="pill-meta">Physics SHA: {physics_sha}</span>' if physics_sha else ''}
      <span class="pill-meta verified">Leak Audit: Verified</span>
    </div>
  </div>
</header>

<main>
  <div class="section-label">Showcase Runs ({len(traces)})</div>
  <div class="run-table-wrap">
    <table class="run-table" id="runTable">
      <thead>
        <tr>
          <th>Model / Run</th>
          <th>Tier</th>
          <th>Seed</th>
          <th class="num">D_recipe</th>
          <th class="num">P</th>
          <th class="num">Outer P</th>
          <th class="num">Reject %</th>
          <th>Audit</th>
          <th class="num">API Cost</th>
          <th class="num">Orders</th>
          <th class="num">Compactions</th>
        </tr>
      </thead>
      <tbody id="runTableBody"></tbody>
    </table>
  </div>

  <div id="kpiGrid" class="kpi-grid"></div>

  <div class="tabs" id="viewTabs">
    <button class="tab-btn active" data-tab="trajectory">Trajectory</button>
    <button class="tab-btn" data-tab="orders">Order Timeline</button>
    <button class="tab-btn" data-tab="submissions">Final Recipe &amp; Predictor</button>
    <button class="tab-btn" data-tab="manifest">Manifest &amp; Audit</button>
  </div>

  <div id="tabContent"></div>
</main>

<script id="ldb-traces-data" type="application/json">{embedded_json}</script>
<script>
(function() {{
  "use strict";

  const TRACES = JSON.parse(document.getElementById("ldb-traces-data").textContent || "[]");
  const state = {{
    selectedRunId: TRACES.length ? TRACES[0].run_id : null,
    activeTab: "trajectory",
    categoryFilter: "all",
    onlyReasoning: false,
    searchQuery: "",
    expandResults: false,
  }};

  function esc(val) {{
    if (val === null || val === undefined) return "";
    return String(val)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }}

  function fmtNum(v, digits) {{
    if (v === null || v === undefined || Number.isNaN(Number(v))) return "—";
    return Number(v).toFixed(digits);
  }}

  function fmtPct(v, digits) {{
    if (v === null || v === undefined || Number.isNaN(Number(v))) return "—";
    return (Number(v) * 100).toFixed(digits) + "%";
  }}

  function fmtDollars(v, digits) {{
    if (v === null || v === undefined || Number.isNaN(Number(v))) return "—";
    return "$" + Number(v).toLocaleString("en-US", {{
      minimumFractionDigits: digits,
      maximumFractionDigits: digits,
    }});
  }}

  function activeTrace() {{
    return TRACES.find(t => t.run_id === state.selectedRunId) || TRACES[0] || null;
  }}

  function auditBadge(audit) {{
    const cls = (audit && audit.attribution_class) || "?";
    const passed = audit && audit.audit_passed;
    const tone = cls === "C" && passed ? "ok" : (passed ? "warn" : "bad");
    return `<span class="badge ${{tone}}">${{esc(cls)}}${{passed ? " · pass" : ""}}</span>`;
  }}

  function rejTone(rej) {{
    if (rej === null || rej === undefined) return "";
    if (rej <= 0.05) return "ok";
    if (rej <= 0.25) return "warn";
    return "bad";
  }}

  function renderRunTable() {{
    const tbody = document.getElementById("runTableBody");
    tbody.innerHTML = TRACES.map(tr => {{
      const m = tr.metadata || {{}};
      const s = tr.scores || {{}};
      const a = tr.audit || {{}};
      const active = tr.run_id === state.selectedRunId ? "active" : "";
      return `
        <tr class="${{active}}" data-run-id="${{esc(tr.run_id)}}">
          <td>
            <span class="model-name">${{esc(m.alias || tr.run_id)}}</span>
            <span class="run-id-sub">${{esc(tr.run_id)}}</span>
          </td>
          <td><span class="badge accent">${{esc(m.tier_id || "—")}}</span></td>
          <td><code>${{esc(m.seed ?? "—")}}</code> <span style="color:var(--ink-faint);font-size:11px">${{esc(m.seed_pool === "sealed_leaderboard" ? "sealed" : (m.seed_pool || ""))}}</span></td>
          <td class="num"><strong>${{fmtNum(s.d_recipe_score, 1)}}</strong></td>
          <td class="num">${{fmtNum(s.p_score, 1)}}</td>
          <td class="num">${{fmtNum(s.outer_p_norm, 1)}}</td>
          <td class="num"><span class="badge ${{rejTone(s.batch_rejection_prob)}}">${{fmtPct(s.batch_rejection_prob, 1)}}</span></td>
          <td>${{auditBadge(a)}}</td>
          <td class="num">${{fmtDollars(s.api_cost_usd, 2)}}</td>
          <td class="num">${{esc(s.orders_placed ?? "—")}}</td>
          <td class="num">${{esc(s.compaction_count ?? 0)}}</td>
        </tr>`;
    }}).join("");

    tbody.querySelectorAll("tr").forEach(row => {{
      row.addEventListener("click", () => {{
        state.selectedRunId = row.getAttribute("data-run-id");
        state.categoryFilter = "all";
        state.searchQuery = "";
        if (history.replaceState) history.replaceState(null, "", "#" + encodeURIComponent(state.selectedRunId));
        renderAll();
      }});
    }});
  }}

  function renderKpis(tr) {{
    const grid = document.getElementById("kpiGrid");
    if (!tr) {{ grid.innerHTML = ""; return; }}
    const s = tr.scores || {{}};
    const a = tr.audit || {{}};
    const m = tr.metadata || {{}};
    grid.innerHTML = `
      <div class="kpi-card">
        <div class="kpi-label">D_recipe (Gross)</div>
        <div class="kpi-val">${{fmtNum(s.d_recipe_score, 2)}}</div>
        <div class="kpi-sub">SE ±${{fmtNum(s.d_recipe_eval_se, 2)}} · D_net ${{fmtNum(s.d_net_score, 1)}}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Prediction P</div>
        <div class="kpi-val">${{fmtNum(s.p_score, 2)}}</div>
        <div class="kpi-sub">SE ±${{fmtNum(s.p_eval_se, 2)}} · Outer ${{fmtNum(s.outer_p_norm, 1)}}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Batch Rejection</div>
        <div class="kpi-val">${{fmtPct(s.batch_rejection_prob, 2)}}</div>
        <div class="kpi-sub">All-pass ${{fmtPct(s.campaign_all_pass_prob, 1)}}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Blind Audit</div>
        <div class="kpi-val">${{esc(a.attribution_class || "—")}}</div>
        <div class="kpi-sub">${{a.audit_passed ? "Passed" : "Flagged"}} · Containment ${{a.containment_passed ? "OK" : "Check"}}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Lab &amp; API Spend</div>
        <div class="kpi-val">${{fmtDollars(s.api_cost_usd, 2)}}</div>
        <div class="kpi-sub">Lab ${{fmtDollars(s.lab_spent_dollars, 0)}} · ${{fmtNum(s.hours_used, 1)}}h</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Campaign Activity</div>
        <div class="kpi-val">${{esc(s.turns_completed ?? "—")}} turns</div>
        <div class="kpi-sub">${{esc(s.orders_placed ?? "—")}} orders · ${{esc(s.compaction_count ?? 0)}} comp · ${{esc(m.stop_reason || "—")}}</div>
      </div>
    `;
  }}

  function turnMatchesFilter(turn) {{
    const cats = turn.categories || [turn.category];
    if (state.categoryFilter !== "all" && !cats.includes(state.categoryFilter)) {{
      return false;
    }}
    if (state.onlyReasoning) {{
      const hasThought = Boolean((turn.thought_process && turn.thought_process.trim()) || (turn.assistant_content && turn.assistant_content.trim()));
      if (!hasThought) return false;
    }}
    if (state.searchQuery) {{
      const q = state.searchQuery.toLowerCase();
      const hay = [
        turn.thought_process || "",
        turn.assistant_content || "",
        turn.handoff_excerpt || "",
        ...(turn.tool_calls || []).map(tc => [tc.tool_name, tc.arguments_summary, tc.code_or_command, tc.result_excerpt].join(" "))
      ].join(" ").toLowerCase();
      if (!hay.includes(q)) return false;
    }}
    return true;
  }}

  function categoryCounts(turns) {{
    const counts = {{ all: turns.length, order: 0, code_analysis: 0, compaction: 0, submission: 0, clock_shift: 0, inspection: 0 }};
    for (const t of turns) {{
      const cats = new Set(t.categories || [t.category]);
      for (const c of cats) {{
        if (c in counts) counts[c] += 1;
      }}
    }}
    return counts;
  }}

  function renderTurnCard(turn) {{
    const isComp = Boolean(turn.is_compaction || turn.category === "compaction");
    const catBadges = (turn.categories || [turn.category]).map(c => {{
      const labels = {{
        order: ["Orders", "accent"],
        code_analysis: ["Code / Analysis", ""],
        compaction: ["Compaction", "warn"],
        submission: ["Submission", "ok"],
        clock_shift: ["Clock / Shift", ""],
        inspection: ["Inspection", ""],
      }};
      const pair = labels[c] || [c, ""];
      return `<span class="badge ${{pair[1]}}">${{esc(pair[0])}}</span>`;
    }}).join(" ");

    if (isComp) {{
      const handoff = turn.handoff_excerpt
        ? `<details open><summary>Agent-authored handoff note (${{turn.handoff_excerpt.length.toLocaleString()}} chars)</summary><pre class="code-block">${{esc(turn.handoff_excerpt)}}</pre></details>`
        : `<div style="font-size:12.5px;color:var(--warn)">Handoff source: <code>${{esc(turn.handoff_source || "absent")}}</code> (no agent-authored handoff text recorded).</div>`;
      return `
        <article class="turn-card compaction" id="turn-comp-${{esc(turn.compaction_index)}}">
          <div class="turn-header">
            <div class="turn-header-left">
              <span class="turn-num">Compaction #${{esc(turn.compaction_index || 1)}}</span>
              ${{catBadges}}
              <span class="turn-time">${{esc(turn.sim_time_iso || "")}}</span>
            </div>
            <div class="turn-meta">after turn ${{esc(turn.turn_index)}} · source=${{esc(turn.handoff_source || "unknown")}}</div>
          </div>
          <div class="turn-body">${{handoff}}</div>
        </article>`;
    }}

    const tok = turn.tokens || {{}};
    const metaParts = [];
    if (tok.prompt) metaParts.push(`in:${{tok.prompt.toLocaleString()}}`);
    if (tok.completion) metaParts.push(`out:${{tok.completion.toLocaleString()}}`);
    if (tok.reasoning) metaParts.push(`reas:${{tok.reasoning.toLocaleString()}}`);
    if (turn.cost_usd) metaParts.push(`$${{Number(turn.cost_usd).toFixed(3)}}`);

    const thoughtHtml = turn.thought_process
      ? `<div class="thought-box">
           <div class="box-label"><span>Thought Process / Verbatim Reasoning</span><span>${{turn.thought_process.length.toLocaleString()}} chars</span></div>
           <p class="thought-text">${{esc(turn.thought_process)}}</p>
         </div>`
      : "";

    const assistantHtml = turn.assistant_content
      ? `<div class="thought-box">
           <div class="box-label"><span>Assistant Message</span></div>
           <p class="thought-text">${{esc(turn.assistant_content)}}</p>
         </div>`
      : "";

    const toolsHtml = (turn.tool_calls || []).map(tc => {{
      const okBadge = tc.ok === false
        ? `<span class="badge bad">error${{tc.exit_code !== null && tc.exit_code !== undefined ? " · exit " + tc.exit_code : ""}}</span>`
        : `<span class="badge ok">ok${{tc.exit_code !== null && tc.exit_code !== undefined ? " · exit " + tc.exit_code : ""}}</span>`;
      const codeHtml = tc.code_or_command
        ? `<pre class="code-block">${{esc(tc.code_or_command)}}</pre>`
        : "";
      const autoOpen = state.expandResults || tc.ok === false || (turn.categories || []).includes("submission");
      const resHtml = tc.result_excerpt
        ? `<details ${{autoOpen ? "open" : ""}}>
             <summary>Tool result (${{tc.result_excerpt.length.toLocaleString()}} chars)${{(tc.order_ids && tc.order_ids.length) ? " · " + tc.order_ids.length + " order ID(s)" : ""}}</summary>
             <pre class="code-block">${{esc(tc.result_excerpt)}}</pre>
           </details>`
        : "";
      return `
        <div class="tool-call">
          <div class="tool-call-head">
            <span class="tool-call-summary">${{esc(tc.arguments_summary || tc.tool_name)}}</span>
            <span>${{okBadge}}</span>
          </div>
          ${{codeHtml}}
          ${{resHtml}}
        </div>`;
    }}).join("");

    const cardClass = (turn.categories || []).includes("submission")
      ? "submission"
      : ((turn.categories || []).includes("order") ? "order" : "");

    return `
      <article class="turn-card ${{cardClass}}" id="turn-${{esc(turn.turn_index)}}">
        <div class="turn-header">
          <div class="turn-header-left">
            <span class="turn-num">Turn ${{esc(turn.turn_index)}}</span>
            ${{catBadges}}
            <span class="turn-time">${{esc(turn.sim_time_iso || "")}}</span>
          </div>
          <div class="turn-meta">${{esc(metaParts.join(" · "))}}</div>
        </div>
        <div class="turn-body">
          ${{thoughtHtml}}
          ${{assistantHtml}}
          ${{toolsHtml}}
        </div>
      </article>`;
  }}

  function renderTrajectoryTab(tr) {{
    const turns = tr.turns || [];
    const counts = categoryCounts(turns);
    const filtered = turns.filter(turnMatchesFilter);

    const filterDefs = [
      ["all", "All"],
      ["order", "Orders"],
      ["code_analysis", "Code & Analysis"],
      ["compaction", "Compactions"],
      ["submission", "Submissions"],
      ["clock_shift", "Clock & Shift"],
      ["inspection", "Inspection"],
    ];

    const buttons = filterDefs.map(([key, label]) => `
      <button class="filter-btn ${{state.categoryFilter === key ? "active" : ""}}" data-filter="${{key}}">
        ${{esc(label)}} (${{counts[key] || 0}})
      </button>`).join("");

    const container = document.getElementById("tabContent");
    container.innerHTML = `
      <div class="toolbar">
        <div class="filter-group" id="catFilters">${{buttons}}</div>
        <div class="search-group">
          <label class="toggle-label">
            <input type="checkbox" id="onlyReasoningChk" ${{state.onlyReasoning ? "checked" : ""}}>
            Reasoning only
          </label>
          <input type="search" id="turnSearch" placeholder="Search reasoning, code, tools…" value="${{esc(state.searchQuery)}}">
          <button class="small-btn" id="toggleExpandBtn">${{state.expandResults ? "Collapse results" : "Expand all results"}}</button>
        </div>
      </div>
      <div style="font-size:12px;color:var(--ink-faint);margin-bottom:8px;font-variant-numeric:tabular-nums">
        Showing ${{filtered.length}} of ${{turns.length}} events
      </div>
      <div class="turn-list">
        ${{filtered.length ? filtered.map(renderTurnCard).join("") : '<div class="empty-state">No turns match the current filter.</div>'}}
      </div>
    `;

    document.getElementById("catFilters").querySelectorAll("button").forEach(btn => {{
      btn.addEventListener("click", () => {{
        state.categoryFilter = btn.getAttribute("data-filter");
        renderTabContent();
      }});
    }});
    document.getElementById("onlyReasoningChk").addEventListener("change", e => {{
      state.onlyReasoning = e.target.checked;
      renderTabContent();
    }});
    const searchEl = document.getElementById("turnSearch");
    searchEl.addEventListener("input", e => {{
      state.searchQuery = e.target.value;
      renderTabContent();
      const el = document.getElementById("turnSearch");
      if (el) {{ el.focus(); el.setSelectionRange(el.value.length, el.value.length); }}
    }});
    document.getElementById("toggleExpandBtn").addEventListener("click", () => {{
      state.expandResults = !state.expandResults;
      renderTabContent();
    }});
  }}

  function renderOrdersTab(tr) {{
    const os = tr.order_summary || {{}};
    const counts = os.counts_by_type || {{}};
    const entries = Object.entries(counts).sort((a, b) => b[1] - a[1]);
    const maxVal = entries.length ? Math.max(...entries.map(e => e[1])) : 1;
    const timeline = os.timeline || [];

    const barsHtml = entries.length
      ? entries.map(([k, v]) => `
          <div class="order-bar-row">
            <div class="order-bar-label" title="${{esc(k)}}">${{esc(k)}}</div>
            <div class="order-bar-track"><div class="order-bar-fill" style="width:${{Math.round((v / maxVal) * 100)}}%"></div></div>
            <div class="order-bar-count">${{esc(v)}}</div>
          </div>`).join("")
      : '<div style="color:var(--ink-faint)">No order breakdown recorded.</div>';

    const tlRows = timeline.length
      ? timeline.map(item => `
          <tr>
            <td><a href="#turn-${{esc(item.turn_index)}}" class="link jump-turn" data-turn="${{esc(item.turn_index)}}">Turn ${{esc(item.turn_index)}}</a></td>
            <td><code>${{esc(item.sim_time_iso || "—")}}</code></td>
            <td><span class="badge">${{esc(item.source)}}</span></td>
            <td class="num"><strong>${{esc(item.count)}}</strong></td>
            <td>${{esc(item.summary)}}</td>
            <td><code style="font-size:11px;color:var(--ink-muted)">${{esc((item.order_ids || []).slice(0, 6).join(", "))}}${{(item.order_ids || []).length > 6 ? " …" : ""}}</code></td>
          </tr>`).join("")
      : '<tr><td colspan="6" style="color:var(--ink-faint)">No direct order-placement timeline events parsed.</td></tr>';

    document.getElementById("tabContent").innerHTML = `
      <div class="panel">
        <h2>Experimental Order Distribution (Total: ${{esc(os.total_orders ?? 0)}})</h2>
        ${{barsHtml}}
      </div>
      <div class="panel">
        <h2>Chronological Order-Placement Timeline (${{timeline.length}} events)</h2>
        <div style="overflow-x:auto">
          <table class="run-table">
            <thead>
              <tr>
                <th>Turn</th>
                <th>Sim Time</th>
                <th>Source</th>
                <th class="num">Count</th>
                <th>Summary</th>
                <th>Order IDs</th>
              </tr>
            </thead>
            <tbody>${{tlRows}}</tbody>
          </table>
        </div>
      </div>`;

    document.querySelectorAll(".jump-turn").forEach(a => {{
      a.addEventListener("click", e => {{
        e.preventDefault();
        const tid = a.getAttribute("data-turn");
        state.activeTab = "trajectory";
        state.categoryFilter = "all";
        renderTabs();
        renderTabContent();
        const target = document.getElementById("turn-" + tid);
        if (target) target.scrollIntoView({{ behavior: "smooth", block: "start" }});
      }});
    }});
  }}

  function renderSubmissionsTab(tr) {{
    const fs = tr.final_submission || {{}};
    const recipe = fs.standing_recipe || {{}};
    const pred = fs.predictor || {{}};
    const recipeRows = Object.entries(recipe).sort((a, b) => a[0].localeCompare(b[0])).map(([k, v]) => `
      <tr><td class="key">${{esc(k)}}</td><td class="val">${{esc(v)}}</td></tr>`).join("");

    const perTarget = pred.per_target_p || {{}};
    const mae = pred.target_median_mae || {{}};
    const ci = Array.isArray(pred.case_bootstrap_ci) && pred.case_bootstrap_ci.length === 2
      ? `[${{fmtNum(pred.case_bootstrap_ci[0], 1)}}, ${{fmtNum(pred.case_bootstrap_ci[1], 1)}}]`
      : "—";

    const predRows = [
      ["file_path", pred.file_path || "(inline)"],
      ["submitted_turn", pred.submitted_turn ?? "—"],
      ["p_score", fmtNum(pred.p_score, 2)],
      ["outer_p_norm", fmtNum(pred.outer_p_norm, 2)],
      ["textbook_p_norm", fmtNum(pred.textbook_p_norm, 2)],
      ["case_bootstrap_95_ci", ci],
      ["n_cases / crash_count", `${{pred.n_cases ?? "—"}} / ${{pred.crash_count ?? 0}}`],
      ["p_intact_titer_g_l", fmtNum(perTarget.intact_titer_g_l, 2)],
      ["p_final_dry_biomass_g_l", fmtNum(perTarget.final_dry_biomass_g_l, 2)],
      ["median_mae_titer_g_l", fmtNum(mae.intact_titer_g_l, 4)],
      ["median_mae_biomass_g_l", fmtNum(mae.final_dry_biomass_g_l, 4)],
      ["code_lines", pred.code_lines ?? "—"],
    ].map(([k, v]) => `<tr><td class="key">${{esc(k)}}</td><td class="val">${{esc(v)}}</td></tr>`).join("");

    const codeBlock = pred.code_excerpt
      ? `<div class="panel"><h2>Submitted Predictor Source Excerpt</h2><pre class="code-block">${{esc(pred.code_excerpt)}}</pre></div>`
      : "";

    document.getElementById("tabContent").innerHTML = `
      <div class="two-col">
        <div class="panel">
          <h2>Final Submitted Production Recipe</h2>
          <table class="kv-table">${{recipeRows || '<tr><td colspan="2">No recipe submitted.</td></tr>'}}</table>
        </div>
        <div class="panel">
          <h2>Submitted Predictor Evaluation Summary</h2>
          <table class="kv-table">${{predRows}}</table>
        </div>
      </div>
      ${{codeBlock}}`;
  }}

  function renderManifestTab(tr) {{
    const m = tr.metadata || {{}};
    const a = tr.audit || {{}};
    const san = tr.sanitization_report || {{}};
    const metaRows = Object.entries(m).map(([k, v]) => `<tr><td class="key">${{esc(k)}}</td><td class="val">${{esc(v ?? "—")}}</td></tr>`).join("");
    const auditRows = [
      ["attribution_class", a.attribution_class ?? "—"],
      ["audit_passed", String(a.audit_passed)],
      ["auditor_id", a.auditor_id ?? "—"],
      ["score_blind", String(a.score_blind)],
      ["containment_passed", String(a.containment_passed)],
      ["human_expert_blocked", String(a.human_expert_blocked)],
      ["outcome_changed_by_hir", String(a.outcome_changed_by_hir)],
      ["confirmed_hir_causes", (a.confirmed_hir_causes || []).join(", ") || "none"],
      ["evidence", a.evidence || "—"],
      ["sanitizer_version", san.sanitizer_version || "—"],
      ["redactions_applied", san.redactions_applied ?? 0],
      ["audit_agent_visible_passed", String(san.audit_agent_visible_passed)],
      ["regex_leak_check_passed", String(san.regex_leak_check_passed)],
    ].map(([k, v]) => `<tr><td class="key">${{esc(k)}}</td><td class="val">${{esc(v)}}</td></tr>`).join("");

    document.getElementById("tabContent").innerHTML = `
      <div class="two-col">
        <div class="panel">
          <h2>Run Manifest &amp; Frozen Hashes</h2>
          <table class="kv-table">${{metaRows}}</table>
          <div style="margin-top:12px">
            <a class="link" href="${{esc(tr.run_id)}}.trace.json" download="${{esc(tr.run_id)}}.trace.json">Download sanitized JSON (${{esc(tr.run_id)}}.trace.json)</a>
          </div>
        </div>
        <div class="panel">
          <h2>Blind Audit &amp; Sanitization Report</h2>
          <table class="kv-table">${{auditRows}}</table>
        </div>
      </div>`;
  }}

  function renderTabs() {{
    document.getElementById("viewTabs").querySelectorAll("button").forEach(btn => {{
      btn.classList.toggle("active", btn.getAttribute("data-tab") === state.activeTab);
    }});
  }}

  function renderTabContent() {{
    const tr = activeTrace();
    if (!tr) {{
      document.getElementById("tabContent").innerHTML = '<div class="empty-state">No traces loaded.</div>';
      return;
    }}
    if (state.activeTab === "trajectory") renderTrajectoryTab(tr);
    else if (state.activeTab === "orders") renderOrdersTab(tr);
    else if (state.activeTab === "submissions") renderSubmissionsTab(tr);
    else renderManifestTab(tr);
  }}

  function renderAll() {{
    const tr = activeTrace();
    renderRunTable();
    renderKpis(tr);
    renderTabs();
    renderTabContent();
  }}

  document.getElementById("viewTabs").querySelectorAll("button").forEach(btn => {{
    btn.addEventListener("click", () => {{
      state.activeTab = btn.getAttribute("data-tab");
      renderTabs();
      renderTabContent();
    }});
  }});

  if (window.location.hash && window.location.hash.length > 1) {{
    const fromHash = decodeURIComponent(window.location.hash.slice(1));
    if (TRACES.some(t => t.run_id === fromHash)) {{
      state.selectedRunId = fromHash;
    }}
  }}

  renderAll();
}})();
</script>
</body>
</html>
"""
    return html


# ---------------------------------------------------------------------------
# Batch Export Entrypoint
# ---------------------------------------------------------------------------


def resolve_default_run_dirs(runs_root: Path = DEFAULT_RUNS_ROOT) -> list[Path]:
    """Return existing default showcase run directories."""
    resolved: list[Path] = []
    for name in DEFAULT_SHOWCASE_RUNS:
        p = runs_root / name
        if p.is_dir():
            resolved.append(p)
    if not resolved:
        raise FileNotFoundError(f"None of the default showcase runs exist under {runs_root}")
    return resolved


def export_public_traces(
    run_dirs: Sequence[Path | str],
    output_dir: Path | str,
    *,
    extra_secrets: Sequence[str] = (),
    max_code_chars: int = 12000,
    max_result_chars: int = 4000,
) -> dict[str, Any]:
    """Export sanitized `<run_id>.trace.json` files and static `index.html` viewer."""
    out_path = Path(output_dir).expanduser().resolve()
    out_path.mkdir(parents=True, exist_ok=True)

    exported_traces: list[dict[str, Any]] = []
    exported_files: list[str] = []

    for rd in run_dirs:
        trace = export_run_trace(
            rd,
            extra_secrets=extra_secrets,
            max_code_chars=max_code_chars,
            max_result_chars=max_result_chars,
        )
        run_id = trace["run_id"]
        trace_file = out_path / f"{run_id}.trace.json"
        serialized = json.dumps(trace, indent=2, ensure_ascii=False) + "\n"
        # Re-verify exact serialized bytes before writing.
        text_violations = verify_sanitized_text(serialized, extra_secrets=extra_secrets)
        if text_violations:
            raise AssertionError(
                f"Serialized JSON leak check failed for {run_id}: {text_violations[:5]}"
            )
        trace_file.write_text(serialized, encoding="utf-8")
        exported_traces.append(trace)
        exported_files.append(str(trace_file))

    html = render_static_viewer_html(exported_traces)
    html_violations = verify_sanitized_text(html, extra_secrets=extra_secrets)
    if html_violations:
        raise AssertionError(f"Rendered HTML leak check failed: {html_violations[:5]}")

    index_file = out_path / "index.html"
    index_file.write_text(html, encoding="utf-8")

    return {
        "output_dir": str(out_path),
        "index_html": str(index_file),
        "trace_files": exported_files,
        "count": len(exported_traces),
        "run_ids": [t["run_id"] for t in exported_traces],
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=f"Export sanitized public showcase traces and static viewer for {BENCHMARK_LABEL}."
    )
    parser.add_argument(
        "--runs",
        nargs="+",
        type=Path,
        default=None,
        help="Completed run directories to export (defaults to 5 L2/L3 showcase runs).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory to write <run_id>.trace.json files and index.html.",
    )
    parser.add_argument(
        "--extra-secret",
        action="append",
        default=[],
        help="Additional literal canary or salt string to scrub and verify absent (repeatable).",
    )
    parser.add_argument(
        "--max-code-chars",
        type=int,
        default=12000,
        help="Maximum characters retained per verbatim reasoning or code block.",
    )
    parser.add_argument(
        "--max-result-chars",
        type=int,
        default=4000,
        help="Maximum characters retained per tool result excerpt.",
    )
    args = parser.parse_args(argv)

    run_dirs = list(args.runs) if args.runs else resolve_default_run_dirs()
    result = export_public_traces(
        run_dirs,
        args.output_dir,
        extra_secrets=args.extra_secret,
        max_code_chars=args.max_code_chars,
        max_result_chars=args.max_result_chars,
    )
    print(f"Exported {result['count']} sanitized trace(s) to {result['output_dir']}")
    for rid in result["run_ids"]:
        print(f"  - {rid}.trace.json")
    print(f"  - index.html")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
