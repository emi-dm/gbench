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

"""gbench-mcp's headline metrics (gbench/mcp_server/metrics.py)."""

from __future__ import annotations

from gbench.mcp_server.metrics import record_metrics


def test_an_eval_score_defaults_to_higher_is_better():
    rec = {"benchmark_type": "eval", "eval_name": "gsm8k", "accuracy": 71.0}
    assert record_metrics(rec) == [
        {
            "name": "accuracy",
            "value": 71.0,
            "unit": "accuracy_pct",
            "higher_is_better": True,
        }
    ]


def test_an_error_rate_says_that_lower_is_better():
    rec = {
        "benchmark_type": "eval",
        "accuracy": 4.1,
        "metric": "wer_pct",
        "higher_is_better": False,
    }
    [metric] = record_metrics(rec)
    assert metric["unit"] == "wer_pct"
    assert metric["higher_is_better"] is False


def test_a_withheld_score_is_null_with_its_reason():
    rec = {
        "benchmark_type": "eval",
        "accuracy": None,
        "accuracy_withheld_reason": "the suite did not run",
        "error": "[INFRA REQUIRED] no image",
    }
    [metric] = record_metrics(rec)
    assert metric["value"] is None
    assert metric["withheld_reason"] == "the suite did not run"


def test_a_score_of_zero_is_not_withheld():
    [metric] = record_metrics({"benchmark_type": "quality", "pass_rate": 0.0})
    assert metric["value"] == 0.0
    assert "withheld_reason" not in metric


def test_the_golden_score_is_its_accuracy_percent():
    [metric] = record_metrics(
        {"benchmark_type": "golden", "accuracy_percent": 90.9}
    )
    assert (metric["name"], metric["value"]) == ("accuracy_percent", 90.9)
