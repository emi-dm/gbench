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

"""gbench-mcp (gbench/mcp_server.py): the read-only MCP server."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest

from gbench import mcp_server
from gbench.mcp_server import Results, list_benchmarks


def _write_run(
    root: Path,
    run_id: str,
    records: List[Dict[str, Any]],
    *,
    scaffold_id: str = "sc_eval_1",
    failures: Optional[List[Dict[str, Any]]] = None,
) -> None:
    rdir = root / run_id
    rdir.mkdir(parents=True)
    meta = {
        "timestamp": run_id,
        "host": "node-1",
        "models": ["google/gemma-4-E4B-it"],
        "benchmark_mode": "evals only",
        "preset": "default",
        "eval_limit": 20,
        "gbench": {"commit": "sha-1", "dirty": False},
        "conditions": [
            {
                "pillar": "evals",
                "model": "google/gemma-4-E4B-it",
                "format": "hf",
                "scaffold": {"scaffold_id": scaffold_id, "pinned": {}},
            }
        ],
    }
    (rdir / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    summary = {
        "timestamp": run_id,
        "models": records,
        "failures": failures or [],
    }
    (rdir / "summary.json").write_text(json.dumps(summary), encoding="utf-8")


def _rec(
    eval_name: str,
    accuracy: Optional[float],
    *,
    status: str = "success",
    scaffold_id: str = "sc_eval_1",
    **extra: Any,
) -> Dict[str, Any]:
    return {
        "benchmark_type": "eval",
        "eval_name": eval_name,
        "model_name": "google/gemma-4-E4B-it",
        "format": "hf",
        "thinking": False,
        "accuracy": accuracy,
        "status": status,
        "status_reason": None,
        "scaffold_id": scaffold_id,
        "subject_id": "sb_1",
        "leaderboard_comparable": True,
        "leaderboard_comparable_reason": None,
        "run_shape": {"temperature": 0.0},
        "decode_tok_s": {"observed_median": 50.0},
        **extra,
    }


@pytest.fixture
def results(tmp_path: Path) -> Path:
    _write_run(
        tmp_path, "05-01-100000", [_rec("gsm8k", 71.0), _rec("ifeval", 80.5)]
    )
    _write_run(
        tmp_path, "05-02-100000", [_rec("gsm8k", 74.0), _rec("ifeval", 79.0)]
    )
    _write_run(
        tmp_path,
        "05-03-100000",
        [
            _rec(
                "gsm8k",
                None,
                status="infra_required",
                accuracy_withheld_reason="grader image gbench-x missing",
                scaffold_id="sc_eval_2",
            )
        ],
        scaffold_id="sc_eval_2",
    )
    return tmp_path


# -- the tools, without the MCP layer ---------------------------------------


def test_list_benchmarks_filters_by_pillar_and_query():
    everything = list_benchmarks()
    assert everything["count"] == len(everything["benchmarks"]) > 100
    coding = list_benchmarks(pillar="coding")
    assert coding["count"] and all(
        b["pillar"] == "CODING & ALGORITHMIC DESIGN"
        for b in coding["benchmarks"]
    )
    assert [b["name"] for b in list_benchmarks(query="gsm8k")["benchmarks"]][
        0
    ] == "gsm8k"
    agentic = list_benchmarks(pillar="tool use & agentic")
    assert agentic["count"] and agentic["count"] < everything["count"]


def test_list_benchmarks_says_what_a_suite_needs():
    from gbench.smoke import GEMINI_SUITES

    by = {b["name"]: b for b in list_benchmarks()["benchmarks"]}
    judged = sorted(set(GEMINI_SUITES) & set(by))[0]
    assert by[judged]["gemini_judge"] is True
    assert by["gsm8k"]["gemini_judge"] is False
    for key in (
        "sandboxed",
        "per_task_network",
        "tool_calling",
        "logprobs",
        "gated",
    ):
        assert isinstance(by["gsm8k"][key], bool), key


def test_an_unknown_pillar_names_the_pillars():
    with pytest.raises(ValueError, match="pillars: GENERAL KNOWLEDGE"):
        list_benchmarks(pillar="cooking")


def test_list_runs_is_newest_first_and_filters(results: Path):
    r = Results(results).list_runs()
    assert [x["run_id"] for x in r["runs"]] == [
        "05-03-100000",
        "05-02-100000",
        "05-01-100000",
    ]
    assert r["runs"][1]["suites"] == ["gsm8k", "ifeval"]
    assert r["runs"][0]["statuses"] == {"infra_required": 1}
    assert Results(results).list_runs(limit=1)["total"] == 3
    assert len(Results(results).list_runs(limit=1)["runs"]) == 1
    assert [
        x["run_id"] for x in Results(results).list_runs(suite="ifeval")["runs"]
    ] == ["05-02-100000", "05-01-100000"]
    assert Results(results).list_runs(model="gemma-4")["total"] == 3
    assert Results(results).list_runs(model="qwen")["total"] == 0


def test_get_run_summary_keeps_scores_with_their_provenance(results: Path):
    s = Results(results).get_run_summary("05-01-100000")
    assert s["gbench"] == {"commit": "sha-1", "dirty": False}
    gsm = s["records"][0]
    assert gsm["accuracy"] == 71.0
    assert gsm["scaffold_id"] == "sc_eval_1" and gsm["subject_id"] == "sb_1"
    assert gsm["leaderboard_comparable"] is True
    assert "decode_tok_s" not in gsm and "run_shape" not in gsm, (
        "compact by default"
    )
    full = Results(results).get_run_summary("05-01-100000", full=True)[
        "records"
    ][0]
    assert full["decode_tok_s"] == {"observed_median": 50.0}


def test_a_withheld_score_stays_null_with_its_reason(results: Path):
    rec = Results(results).get_run_summary("05-03-100000")["records"][0]
    assert rec["accuracy"] is None
    assert rec["status"] == "infra_required"
    assert rec["accuracy_withheld_reason"] == "grader image gbench-x missing"


@pytest.mark.parametrize("run_id", ["06-01-000000", "../etc", "a/b"])
def test_an_unknown_or_unsafe_run_id_is_an_error(results: Path, run_id: str):
    with pytest.raises(ValueError):
        Results(results).get_run_summary(run_id)


def test_compare_runs_under_one_scaffold(results: Path):
    c = Results(results).compare_runs(["05-01-100000", "05-02-100000"])
    assert c["comparable"] is True, c["divergences"]
    assert c["scaffold_ids"] == ["sc_eval_1"]
    gsm = next(s for s in c["scores"] if s["name"] == "gsm8k")
    assert gsm["by_run"] == {
        "05-01-100000": {
            "score": 71.0,
            "status": "success",
            "scaffold_id": "sc_eval_1",
        },
        "05-02-100000": {
            "score": 74.0,
            "status": "success",
            "scaffold_id": "sc_eval_1",
        },
    }


def test_compare_runs_across_scaffolds_is_not_comparable(results: Path):
    c = Results(results).compare_runs(["05-02-100000", "05-03-100000"])
    assert c["comparable"] is False
    assert "scaffold_id" in c["divergences"]
    assert c["scaffold_diffs"][0]["scaffold_ids"] == {
        "05-02-100000": "sc_eval_1",
        "05-03-100000": "sc_eval_2",
    }
    assert "runs" not in c, "the full run details stay out of the answer"


def test_compare_runs_needs_two_known_runs(results: Path):
    with pytest.raises(ValueError, match="two or more"):
        Results(results).compare_runs(["05-01-100000"])
    with pytest.raises(ValueError, match="no run"):
        Results(results).compare_runs(["05-01-100000", "nope"])


def test_importing_the_server_module_does_not_import_the_sdk():
    code = "import sys, gbench.mcp_server; print('mcp' in sys.modules)"
    out = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    assert out == "False"


def test_version_and_a_missing_sdk(monkeypatch, capsys):
    import gbench

    assert mcp_server.main(["--version"]) == 0
    assert (
        capsys.readouterr().out.strip() == f"gbench-mcp {gbench.__version__}"
    )
    monkeypatch.setitem(sys.modules, "mcp", None)
    monkeypatch.setitem(sys.modules, "mcp.server", None)
    monkeypatch.setitem(sys.modules, "mcp.server.mcpserver", None)
    assert mcp_server.main(["--results-dir", "."]) == 2
    assert 'pip install "gbench[mcp]"' in capsys.readouterr().err


def test_the_console_script_is_declared():
    import tomllib

    with open(
        Path(__file__).resolve().parents[1] / "pyproject.toml", "rb"
    ) as f:
        project = tomllib.load(f)["project"]
    assert project["scripts"]["gbench-mcp"] == "gbench.mcp_server:main"
    assert any(
        r.startswith("mcp") for r in project["optional-dependencies"]["mcp"]
    )


# -- over MCP ---------------------------------------------------------------


async def test_the_tools_over_mcp_are_read_only(results: Path):
    pytest.importorskip("mcp")
    from mcp.client import Client

    async with Client(mcp_server.build_server(results)) as client:
        assert client.server_info.name == "gbench"
        assert "never 0" in (client.instructions or "")
        tools = {t.name: t for t in (await client.list_tools()).tools}
        assert set(tools) == {
            "list_benchmarks",
            "list_runs",
            "get_run_summary",
            "compare_runs",
        }
        for t in tools.values():
            assert t.annotations.read_only_hint is True, t.name
            assert t.annotations.destructive_hint is False, t.name
        r = await client.call_tool(
            "compare_runs", {"run_ids": ["05-01-100000", "05-02-100000"]}
        )
        assert not r.is_error
        assert r.structured_content["result"]["comparable"] is True
        bad = await client.call_tool("get_run_summary", {"run_id": "nope"})
        assert bad.is_error
        assert "list_runs gives the run ids" in bad.content[0].text


async def test_gbench_mcp_over_stdio(results: Path):
    pytest.importorskip("mcp")
    from mcp.client import Client
    from mcp.client.stdio import StdioServerParameters

    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "gbench.mcp_server", "--results-dir", str(results)],
    )
    async with Client(params) as client:
        r = await client.call_tool("list_runs", {"limit": 2})
        assert not r.is_error
        runs = r.structured_content["result"]["runs"]
        assert [x["run_id"] for x in runs] == ["05-03-100000", "05-02-100000"]
