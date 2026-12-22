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

"""One shape for the summary.json records of every pillar.

A record keeps gBench's own field names and values (docs/results.md): nothing
is rescored here. Its config is the key gbench-web pairs records on, so two
records with the same config are the ones a comparison puts side by side.
"""

from __future__ import annotations

from typing import Any, Dict

from gbench.web.gcs_sync import _record_key

#: The names of _record_key's positions, by the length of the key it returns.
_KEY_NAMES = {
    2: ("benchmark_type", "golden_track"),
    3: ("benchmark_type", "eval_name", "thinking"),
    4: ("benchmark_type", "campaign", "multimodal", "scenario"),
    6: (
        "benchmark_type",
        "campaign",
        "multimodal",
        "batch_size",
        "input_length",
        "output_length",
    ),
}


def record_config(rec: Dict[str, Any]) -> Dict[str, Any]:
    """What was measured, without who was: the fields records pair on."""
    key = _record_key(rec)
    names = _KEY_NAMES[len(key)]
    return {n: v for n, v in zip(names, key, strict=True) if v != ""}


def record_subject(rec: Dict[str, Any]) -> Dict[str, Any]:
    """The model that was measured, as the record identifies it."""
    model = rec.get("model_name") or rec.get("model")
    out = {
        "model": model or rec.get("model_short"),
        "format": rec.get("format"),
        "subject_id": rec.get("subject_id"),
    }
    return {k: v for k, v in out.items() if v is not None}
