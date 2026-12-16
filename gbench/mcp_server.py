# -*- coding: utf-8 -*-
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""gbench-mcp: a read-only MCP server over gBench's catalog and local results.

MCP clients (Claude Code, Cursor, Codex...) start it over stdio to discover
benchmarks and read finished runs (`gbench-mcp` or
`python -m gbench.mcp_server`). It never runs a benchmark and never writes.
Install it with `pip install "gbench[mcp]"`. Four tools:

- list_benchmarks: the suites gBench can run, by pillar, with what each needs.
- list_runs: the runs under a results directory, newest first.
- get_run_summary: one run's scores, each with its provenance.
- compare_runs: whether runs are comparable, and their scores side by side.

The tools return compact JSON built from the same code gbench-web uses, so
what an agent reads matches the Web UI. The `mcp` package is imported only
when the server starts: importing this module needs nothing beyond gBench.
(A module, not a gbench/mcp package: with gbench/ on sys.path such a package
would shadow the SDK's top-level `mcp`.)
"""

from __future__ import annotations

import argparse
import functools
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

INSTRUCTIONS = """\
Read-only access to gBench: its benchmark catalog and the results of runs
already on this machine. It never starts a run.

Start with list_benchmarks (filter by pillar or query) or list_runs. Report
scores as gBench wrote them, with run_id and scaffold_id. A score of null is
withheld (the record's status and *_withheld_reason say why): it is a harness
or infrastructure problem, never 0. Compare scores only when compare_runs
says comparable is true, or name the divergences when it says false.
"""

#: Per-record fields get_run_summary keeps: the score, its status and its
#: provenance (docs/results.md). Every *_withheld_reason field is kept too.
SUMMARY_FIELDS = (
    "benchmark_type",
    "eval_name",
    "campaign",
    "model_name",
    "thinking",
    "metric",
    "accuracy",
    "pass_rate",
    "status",
    "status_reason",
    "scaffold_id",
    "subject_id",
    "leaderboard_comparable",
    "leaderboard_comparable_reason",
    "served_model_id",
    "eval_limit",
    "total_questions",
    "correct_answers",
    "failed_requests",
    "total_scenarios",
    "passed_scenarios",
    "duration_s",
)

DEFAULT_RESULTS_DIR = "results"


@functools.lru_cache(maxsize=1)
def _catalog() -> Dict[str, Any]:
    from gbench.web.cli_contract import discover_catalog

    return discover_catalog()


def _norm(text: str) -> str:
    return " ".join(text.replace("&", "and").lower().split())


def list_benchmarks(
    pillar: Optional[str] = None, query: Optional[str] = None
) -> Dict[str, Any]:
    """The catalog, one compact row per suite, filtered by pillar and query."""
    from gbench.smoke import GEMINI_SUITES, LOGPROB_SUITES

    cat = _catalog()
    pillars = [p["label"] for p in cat["pillars"]]
    want = _norm(pillar) if pillar else None
    if want is not None and not any(want in _norm(p) for p in pillars):
        raise ValueError(
            f"no pillar matches {pillar!r}; pillars: " + ", ".join(pillars)
        )
    q = query.lower().strip() if query else ""
    rows = []
    for s in cat["suites"]:
        if want is not None and want not in _norm(s["pillar"]):
            continue
        if (
            q
            and q not in s["name"].lower()
            and not any(q in c.lower() for c in s["categories"])
        ):
            continue
        rows.append(
            {
                "name": s["name"],
                "pillar": s["pillar"],
                "categories": s["categories"],
                "named_only": s["named_only"],
                "tool_calling": s["tool_calling"],
                "sandboxed": s["sandboxed"],
                "per_task_network": s["per_task_network"],
                "gemini_judge": s["name"] in GEMINI_SUITES,
                "logprobs": s["name"] in LOGPROB_SUITES,
                "license_tier": s["license_tier"],
                "gated": s["gated"],
            }
        )
    return {
        "count": len(rows),
        "pillars": pillars,
        "groups": {
            "audio": cat["audio_suites"],
            "pt": cat["pt_suites"],
            "safety": cat["safety_suites"],
        },
        "golden_tasks": [t["id"] for t in cat["golden_tasks"]],
        "benchmarks": rows,
        "notes": (
            "Run a suite with "
            "`gbench --endpoint URL --model ID --evals NAME`. "
            "named_only suites run only when named; sandboxed suites need "
            "bubblewrap; per_task_network suites need Docker networks; "
            "gemini_judge suites need GEMINI_API_KEY; logprobs suites need "
            "/v1/completions with logprobs."
        ),
    }


def _compact(rec: Dict[str, Any], full: bool) -> Dict[str, Any]:
    if full:
        return dict(rec)
    out = {k: rec[k] for k in SUMMARY_FIELDS if k in rec}
    out.update(
        {k: v for k, v in rec.items() if k.endswith("_withheld_reason")}
    )
    return out


def _records(entry: Dict[str, Any]) -> List[Dict[str, Any]]:
    summary = entry.get("summary") or {}
    recs = summary.get("models") if isinstance(summary, dict) else None
    return [r for r in recs or [] if isinstance(r, dict)]


def _score(rec: Dict[str, Any]) -> Any:
    for key in ("accuracy", "pass_rate"):
        if key in rec:
            return rec[key]
    return None


class Results:
    """The runs under one results directory, through gbench-web's index."""

    def __init__(self, results_dir: Path | str) -> None:
        from gbench.web.gcs_sync import GcsSyncManager

        self.results_dir = Path(results_dir).resolve()
        self._mgr = GcsSyncManager(self.results_dir)

    def _entry(self, run_id: str) -> Dict[str, Any]:
        from gbench.web.security import PathSecurityError, validate_run_id

        try:
            clean = validate_run_id(run_id)
        except PathSecurityError as exc:
            raise ValueError(str(exc)) from None
        for entry in self._mgr.list_runs():
            if entry["run_id"] == clean:
                return entry
        raise ValueError(
            f"no run {run_id!r} in {self.results_dir}; "
            "list_runs gives the run ids"
        )

    def list_runs(
        self,
        limit: int = 20,
        model: Optional[str] = None,
        suite: Optional[str] = None,
    ) -> Dict[str, Any]:
        rows = []
        for entry in self._mgr.list_runs():
            recs = _records(entry)
            models = [str(m) for m in entry.get("models") or []]
            suites = sorted(
                {str(r["eval_name"]) for r in recs if r.get("eval_name")}
            )
            if model and not any(model.lower() in m.lower() for m in models):
                continue
            if suite and suite not in suites:
                continue
            statuses: Dict[str, int] = {}
            for r in recs:
                st = str(r.get("status") or "unknown")
                statuses[st] = statuses.get(st, 0) + 1
            rows.append(
                {
                    "run_id": entry["run_id"],
                    "started_at": entry.get("started_at"),
                    "models": models,
                    "benchmark_mode": entry.get("benchmark_mode"),
                    "suites": suites,
                    "records": len(recs),
                    "statuses": statuses,
                    "has_summary": bool(entry.get("summary")),
                    "gbench_commit": entry.get("gbench_commit"),
                    "tags": entry.get("tags") or [],
                }
            )
        limit = max(1, min(int(limit), 200))
        return {
            "results_dir": str(self.results_dir),
            "total": len(rows),
            "runs": rows[:limit],
        }

    def get_run_summary(
        self, run_id: str, full: bool = False
    ) -> Dict[str, Any]:
        entry = self._entry(run_id)
        summary = entry.get("summary") or {}
        meta = entry.get("metadata") or {}
        gb = meta.get("gbench") if isinstance(meta.get("gbench"), dict) else {}
        return {
            "run_id": entry["run_id"],
            "started_at": entry.get("started_at"),
            "models": entry.get("models") or [],
            "benchmark_mode": entry.get("benchmark_mode"),
            "preset": meta.get("preset"),
            "eval_limit": meta.get("eval_limit"),
            "gbench": {
                "commit": entry.get("gbench_commit"),
                "dirty": gb.get("dirty"),
            },
            "has_summary": bool(summary),
            "records": [_compact(r, full) for r in _records(entry)],
            "failures": (summary.get("failures") or [])
            if isinstance(summary, dict)
            else [],
        }

    def compare_runs(self, run_ids: List[str]) -> Dict[str, Any]:
        ids = [str(r) for r in run_ids]
        if len(ids) < 2:
            raise ValueError("compare_runs needs two or more run ids")
        for rid in ids:
            self._entry(rid)
        cmp = self._mgr.compare_runs(ids)
        scores: Dict[tuple, Dict[str, Any]] = {}
        for detail in cmp["runs"]:
            for rec in _records(detail):
                key = (
                    rec.get("benchmark_type"),
                    rec.get("eval_name") or rec.get("campaign"),
                    rec.get("model_name"),
                    bool(rec.get("thinking")),
                )
                row = scores.setdefault(
                    key,
                    {
                        "benchmark_type": key[0],
                        "name": key[1],
                        "model_name": key[2],
                        "thinking": key[3],
                        "by_run": {},
                    },
                )
                row["by_run"][detail["run_id"]] = {
                    "score": _score(rec),
                    "status": rec.get("status"),
                    "scaffold_id": rec.get("scaffold_id"),
                }
        return {
            "run_ids": ids,
            "comparable": cmp["comparable"],
            "scaffold_ids": cmp["scaffold_ids"],
            "divergences": cmp["divergences"],
            "scaffold_diffs": [
                {
                    "pillar": d.get("pillar"),
                    "scaffold_ids": d.get("scaffold_ids"),
                    "changed_fields": sorted(d.get("fields") or {}),
                }
                for d in cmp["scaffold_diffs"]
            ],
            "failure_diffs": cmp["failure_diffs"],
            "scores": list(scores.values()),
        }


def build_server(results_dir: Path | str = DEFAULT_RESULTS_DIR) -> Any:
    """The MCP server, with its four read-only tools bound to results_dir."""
    from mcp.server.mcpserver import MCPServer
    from mcp.server.mcpserver.exceptions import ToolError
    from mcp.types import ToolAnnotations

    import gbench

    results = Results(results_dir)
    server = MCPServer(
        name="gbench",
        title="gBench",
        version=gbench.__version__,
        instructions=INSTRUCTIONS,
    )
    read_only = ToolAnnotations(
        read_only_hint=True,
        destructive_hint=False,
        idempotent_hint=True,
        open_world_hint=False,
    )

    def call(fn, *args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except ValueError as exc:
            raise ToolError(str(exc)) from None

    @server.tool(name="list_benchmarks", annotations=read_only)
    def _list_benchmarks(
        pillar: Optional[str] = None, query: Optional[str] = None
    ) -> Dict[str, Any]:
        """List the benchmark suites gBench can run, with what each needs.

        pillar: part of a pillar's name (e.g. "coding", "agentic").
        query: part of a suite's name or category (e.g. "swe", "math").
        """
        return call(list_benchmarks, pillar, query)

    @server.tool(name="list_runs", annotations=read_only)
    def _list_runs(
        limit: int = 20,
        model: Optional[str] = None,
        suite: Optional[str] = None,
    ) -> Dict[str, Any]:
        """List the benchmark runs in the results directory, newest first.

        limit: how many runs (1 to 200). model: part of a model name.
        suite: a suite every listed run has a result for.
        """
        return call(results.list_runs, limit, model, suite)

    @server.tool(name="get_run_summary", annotations=read_only)
    def _get_run_summary(run_id: str, full: bool = False) -> Dict[str, Any]:
        """One run's scores, each with its status, scaffold_id and
        leaderboard_comparable. full: every field of each summary record."""
        return call(results.get_run_summary, run_id, full)

    @server.tool(name="compare_runs", annotations=read_only)
    def _compare_runs(run_ids: List[str]) -> Dict[str, Any]:
        """Compare two or more runs: whether they are comparable (same
        scaffold), what diverges, and each score side by side."""
        return call(results.compare_runs, run_ids)

    return server


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="gbench-mcp",
        description="Read-only MCP server (stdio) over gBench's benchmark "
        "catalog and the runs in a results directory.",
    )
    parser.add_argument(
        "--results-dir",
        default=DEFAULT_RESULTS_DIR,
        help="Benchmark results directory (default: ./results).",
    )
    parser.add_argument(
        "--version", action="store_true", help="Print the version and exit."
    )
    args = parser.parse_args(argv)
    import gbench

    if args.version:
        print(f"gbench-mcp {gbench.__version__}")
        return 0
    try:
        server = build_server(args.results_dir)
    except ImportError as exc:
        if (exc.name or "").split(".")[0] != "mcp":
            raise
        print(
            'gbench-mcp needs the mcp package: pip install "gbench[mcp]"',
            file=sys.stderr,
        )
        return 2
    server.run("stdio")
    return 0


if __name__ == "__main__":
    sys.exit(main())
