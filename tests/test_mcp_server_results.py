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

"""gbench-mcp's view of a results directory (gbench/mcp_server/results.py)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import pytest

from gbench.mcp_server.results import Results


def _eval(name: str, accuracy: float | None, **extra: Any) -> Dict[str, Any]:
    return {
        "benchmark_type": "eval",
        "eval_name": name,
        "model_name": "org/model-a",
        "format": "hf",
        "thinking": False,
        "accuracy": accuracy,
        "status": "success",
        "scaffold_id": "sc_1",
        "run_shape": {"temperature": 0.0},
        **extra,
    }


def _failure(name: str) -> Dict[str, Any]:
    """What cli.py records for a suite that did not run."""
    return _eval(
        name,
        None,
        status="error",
        failed=True,
        error="[INFRA REQUIRED] no image",
        accuracy_withheld_reason="the suite did not run",
    )


def _write_run(root: Path, run_id: str, records, failures=(), **meta) -> None:
    run = root / run_id
    run.mkdir()
    metadata = {
        "timestamp": run_id,
        "models": ["org/model-a"],
        "gbench": {"commit": "sha-1"},
        **meta,
    }
    (run / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    summary = {"models": list(records), "failures": list(failures)}
    (run / "summary.json").write_text(json.dumps(summary), encoding="utf-8")


@pytest.fixture
def results(tmp_path: Path) -> Results:
    _write_run(tmp_path, "05-01-100000", [_eval("gsm8k", 71.0)])
    _write_run(
        tmp_path,
        "05-02-100000",
        [_eval("gsm8k", 74.0)],
        [_failure("bigcodebench")],
    )
    _write_run(
        tmp_path, "05-03-100000", [], [_failure("lcb")], models=["org/b"]
    )
    return Results(tmp_path)


def _ids(listing: Dict[str, Any]) -> list[str]:
    return [run["run_id"] for run in listing["runs"]]


def test_runs_are_listed_newest_first(results):
    listing = results.list_runs()
    assert _ids(listing) == ["05-03-100000", "05-02-100000", "05-01-100000"]
    assert listing["total"] == 3


def test_runs_are_paged(results):
    page = results.list_runs(limit=1, offset=1)
    assert _ids(page) == ["05-02-100000"]
    assert page["total"] == 3


def test_a_failed_suite_is_listed_apart_and_can_be_found(results):
    run = results.list_runs(suite="bigcodebench")["runs"][0]
    assert run["suites"] == ["gsm8k"]
    assert run["failed_suites"] == ["bigcodebench"]
    assert run["statuses"] == {"success": 1, "error": 1}


def test_runs_filter_by_part_of_a_model_name(results):
    assert _ids(results.list_runs(model="MODEL-A")) == [
        "05-02-100000",
        "05-01-100000",
    ]
    assert results.list_runs(model="nope")["total"] == 0


def test_a_missing_results_directory_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="does not exist"):
        Results(tmp_path / "nope").list_runs()


def test_a_run_without_a_summary_says_so(tmp_path):
    (tmp_path / "05-04-100000").mkdir()
    (tmp_path / "05-04-100000" / "metadata.json").write_text("{}")
    [run] = Results(tmp_path).list_runs()["runs"]
    assert run["has_summary"] is False


def test_a_run_summary_includes_its_failures(results):
    out = results.get_run_summary("05-02-100000")
    assert out["gbench_commit"] == "sha-1"
    ok, failed = out["records"]
    assert ok["metrics"][0]["value"] == 74.0
    assert failed["failed"] is True
    assert failed["config"]["eval_name"] == "bigcodebench"
    assert failed["metrics"][0]["value"] is None
    assert failed["reason"] == "[INFRA REQUIRED] no image"


def test_a_run_summary_filters_by_suite_and_type(results):
    def names(**filters):
        out = results.get_run_summary("05-02-100000", **filters)
        return [r["config"]["eval_name"] for r in out["records"]]

    assert names(name="gsm8k") == ["gsm8k"]
    assert names(benchmark_type="eval") == ["gsm8k", "bigcodebench"]
    assert names(benchmark_type="serving") == []


@pytest.mark.parametrize("run_id", ["06-01-000000", "../etc", "a/b", ""])
def test_an_unknown_or_unsafe_run_id_is_an_error(results, run_id):
    with pytest.raises(ValueError):
        results.get_run_summary(run_id)
