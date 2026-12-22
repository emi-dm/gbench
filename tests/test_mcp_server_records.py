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

"""gbench-mcp's record shape (gbench/mcp_server/records.py)."""

from __future__ import annotations

import pytest

from gbench.mcp_server.records import record_config, record_subject


def test_an_eval_is_configured_by_its_suite_and_thinking():
    rec = {
        "benchmark_type": "eval",
        "eval_name": "gsm8k",
        "run_shape": {"thinking": True},
    }
    assert record_config(rec) == {
        "benchmark_type": "eval",
        "eval_name": "gsm8k",
        "thinking": True,
    }


@pytest.mark.parametrize("btype", ["serving", "serving_multimodal"])
def test_serving_records_of_a_sweep_keep_apart(btype):
    configs = [
        record_config({"benchmark_type": btype, "batch_size": b})
        for b in (1, 8)
    ]
    assert [c["batch_size"] for c in configs] == ["1", "8"]
    assert configs[0]["multimodal"] is (btype != "serving")


def test_a_golden_record_is_configured_by_its_track():
    rec = {"benchmark_type": "golden", "golden_track": "all"}
    assert record_config(rec) == {
        "benchmark_type": "golden",
        "golden_track": "all",
    }


def test_the_config_leaves_the_subject_out():
    rec = {"benchmark_type": "eval", "eval_name": "ifeval"}
    a = {**rec, "model_name": "org/a", "format": "hf", "subject_id": "sb_a"}
    b = {**rec, "model_name": "org/b", "format": "gguf"}
    assert record_config(a) == record_config(b)
    assert record_subject(a) == {
        "model": "org/a",
        "format": "hf",
        "subject_id": "sb_a",
    }
    assert record_subject(b) == {"model": "org/b", "format": "gguf"}
