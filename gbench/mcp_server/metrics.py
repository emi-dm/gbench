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

"""The headline metrics of a summary.json record, by pillar.

Every metric is named after the field gBench wrote it to and says which way is
better. A value of None is withheld, never 0, and carries the reason; a metric
the record does not have is left out.
"""

from __future__ import annotations

from typing import Any, Dict, List

#: The field and unit of the one score of a pillar that judges the model.
_SCORES = {
    "eval": ("accuracy", "accuracy_pct"),
    "golden": ("accuracy_percent", "percent"),
    "quality": ("pass_rate", "percent"),
}


def _withheld_reason(rec: Dict[str, Any], field: str) -> str:
    for key in (f"{field}_withheld_reason", "status_reason", "error"):
        if rec.get(key):
            return str(rec[key])
    return f"no reason recorded (status: {rec.get('status')})"


def _score_metrics(rec: Dict[str, Any]) -> List[Dict[str, Any]]:
    field, unit = _SCORES[rec["benchmark_type"]]
    out = {
        "name": field,
        "value": rec.get(field),
        "unit": rec.get("metric") or unit,
        "higher_is_better": rec.get("higher_is_better") is not False,
    }
    if out["value"] is None:
        out["withheld_reason"] = _withheld_reason(rec, field)
    return [out]


def record_metrics(rec: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The record's headline metrics, the primary one first."""
    if rec.get("benchmark_type") in _SCORES:
        return _score_metrics(rec)
    return []
