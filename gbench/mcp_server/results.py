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

"""The runs under one results directory, read through gbench-web's index."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from gbench.mcp_server.records import record_status, summarize_record
from gbench.web.gcs_sync import GcsSyncManager, _is_failed_record
from gbench.web.security import validate_run_id


def _records(entry: Dict[str, Any]) -> List[Tuple[Dict[str, Any], bool]]:
    """Every record of a run's summary.json, with whether it failed."""
    summary = entry.get("summary") or {}
    out = []
    for field in ("models", "failures"):
        for rec in summary.get(field) or []:
            if isinstance(rec, dict):
                failed = field == "failures" or _is_failed_record(rec, set())
                out.append((rec, failed))
    return out


def _suites(entry: Dict[str, Any], *, failed: bool) -> List[str]:
    names = {
        str(rec["eval_name"])
        for rec, rec_failed in _records(entry)
        if rec.get("eval_name") and rec_failed is failed
    }
    return sorted(names)


def _summaries(
    entry: Dict[str, Any], benchmark_type: Optional[str], name: Optional[str]
) -> List[Dict[str, Any]]:
    """The run's records in the common shape, those the filters keep."""
    return [
        summary
        for rec, failed in _records(entry)
        if benchmark_type in (None, rec.get("benchmark_type"))
        and name in (None, rec.get("eval_name"))
        for summary in summarize_record(rec, failed)
    ]


def _run_header(entry: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "run_id": entry["run_id"],
        "started_at": entry.get("started_at"),
        "models": [str(m) for m in entry.get("models") or []],
        "benchmark_mode": entry.get("benchmark_mode"),
        "tags": entry.get("tags") or [],
        "gbench_commit": entry.get("gbench_commit"),
        # False: the run is still going, or stopped before its summary.
        "has_summary": bool(entry.get("summary")),
    }


class Results:
    """Reads local runs only: no bucket is configured, and nothing written."""

    def __init__(self, results_dir: Path | str) -> None:
        self.results_dir = Path(results_dir).resolve()
        self._index = GcsSyncManager(self.results_dir)

    def _entries(self) -> List[Dict[str, Any]]:
        # Checked on each call: the first run may create the directory later.
        if not self.results_dir.is_dir():
            raise ValueError(
                f"the results directory {self.results_dir} does not exist; "
                "start gbench-mcp with --results-dir set to the directory "
                "gbench writes its runs to"
            )
        return self._index.list_runs()

    def list_runs(
        self,
        model: Optional[str] = None,
        suite: Optional[str] = None,
        limit: int = 20,
        offset: int = 0,
    ) -> Dict[str, Any]:
        """The runs, newest first, that match every filter given."""
        rows = []
        for entry in self._entries():
            row = _run_header(entry)
            row["suites"] = _suites(entry, failed=False)
            row["failed_suites"] = _suites(entry, failed=True)
            if model and not any(
                model.lower() in m.lower() for m in row["models"]
            ):
                continue
            if suite and suite not in row["suites"] + row["failed_suites"]:
                continue
            row["statuses"] = dict(
                Counter(
                    record_status(r, failed) for r, failed in _records(entry)
                )
            )
            rows.append(row)
        return {
            "results_dir": str(self.results_dir),
            "total": len(rows),
            "runs": rows[offset : offset + limit],
        }

    def _entry(self, run_id: str) -> Dict[str, Any]:
        clean = validate_run_id(run_id)
        for entry in self._entries():
            if entry["run_id"] == clean:
                return entry
        raise ValueError(
            f"no run {run_id!r} in {self.results_dir}; "
            "list_runs gives the run ids"
        )

    def get_run_summary(
        self,
        run_id: str,
        benchmark_type: Optional[str] = None,
        name: Optional[str] = None,
    ) -> Dict[str, Any]:
        """One run's results, failures included, in the common shape."""
        entry = self._entry(run_id)
        meta = entry.get("metadata") or {}
        gbench = meta.get("gbench") or {}
        return {
            **_run_header(entry),
            "gbench_dirty": gbench.get("dirty"),
            "preset": meta.get("preset"),
            "eval_limit": meta.get("eval_limit"),
            "records": _summaries(entry, benchmark_type, name),
        }
