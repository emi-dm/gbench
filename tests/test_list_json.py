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

"""`--list ... --json` and `--eval-provenance --json` (gbench/listing.py)."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from gbench import cli

REPO = Path(__file__).resolve().parents[1]


def _json(capsys, *argv: str) -> dict:
    assert cli.main(list(argv)) == 0
    out = capsys.readouterr().out
    return json.loads(out)


def test_list_all_json_is_one_document(capsys):
    doc = _json(capsys, "--list", "all", "--json")
    import gbench

    assert doc["schema_version"] == 1
    assert doc["gbench_version"] == gbench.__version__
    assert doc["list"] == "all"
    for key in (
        "pillars",
        "suites",
        "evals_groups",
        "presets",
        "golden_tasks",
        "models",
        "tokenizers",
        "plugins",
    ):
        assert key in doc, key


@pytest.mark.parametrize(
    "what, keys",
    [
        ("evals", {"suites", "evals_groups"}),
        ("pillars", {"pillars"}),
        ("golden", {"golden_tasks"}),
        ("presets", {"presets"}),
    ],
)
def test_list_one_kind_json_has_only_that(capsys, what, keys):
    doc = _json(capsys, "--list", what, "--json")
    assert set(doc) - {"schema_version", "gbench_version", "list"} == keys


def test_every_suite_is_listed_with_what_the_registry_says(capsys):
    """The listing reads the registry the run uses: no field can drift."""
    from gbench.runners.eval_suites import (
        SANDBOXED_SUITES,
        SUITES,
        suite_requires_tool_calling,
    )
    from gbench.runners.eval_suites.licenses import suite_license_info
    from gbench.runners.evals import (
        BUILTIN_PILLARS,
        NAMED_ONLY_SUITES,
        builtin_all_suites,
        builtin_pt_suites,
    )
    from gbench.smoke import AGENT_SUITES, GEMINI_SUITES, LOGPROB_SUITES
    from gbench.utils.calibrate import PER_TASK_NETWORK_SUITES

    rows = _json(capsys, "--list", "evals", "--json")["suites"]
    by = {r["name"]: r for r in rows}
    assert len(by) == len(rows) == len(SUITES)
    assert set(by) == set(SUITES)
    pillar_of = {e: p for p, evs in BUILTIN_PILLARS for e in evs}
    for name, r in by.items():
        assert r["pillar"] == pillar_of.get(name), name
        assert r["named_only"] == (name in NAMED_ONLY_SUITES), name
        assert ("all" in r["evals_groups"]) == (
            name in builtin_all_suites()
        ), name
        assert ("pt" in r["evals_groups"]) == (name in builtin_pt_suites()), (
            name
        )
        needs = r["needs"]
        assert needs["tool_call_parser"] == bool(
            suite_requires_tool_calling(name)
        )
        assert needs["bubblewrap"] == (name in SANDBOXED_SUITES), name
        assert needs["docker_network_per_task"] == (
            name in PER_TASK_NETWORK_SUITES
        )
        assert needs["gemini_api_key"] == (name in GEMINI_SUITES), name
        assert needs["logprobs"] == (name in LOGPROB_SUITES), name
        assert r["agent_loop"] == (name in AGENT_SUITES), name
        lic = suite_license_info(name)
        assert r["license"] == {
            "id": lic.license_id,
            "tier": lic.license_tier,
            "gated": bool(lic.gated),
        }, name
        if r["docs"] is not None:
            assert (REPO / r["docs"]).is_file(), r["docs"]


def test_named_only_suites_are_not_in_evals_all(capsys):
    from gbench.runners.evals import NAMED_ONLY_SUITES

    by = {
        r["name"]: r
        for r in _json(capsys, "--list", "evals", "--json")["suites"]
    }
    for name in NAMED_ONLY_SUITES:
        if name in by:
            assert (
                by[name]["named_only"]
                and "all" not in by[name]["evals_groups"]
            )


def test_every_built_in_suite_has_its_guide(capsys):
    from gbench.runners.evals import BUILTIN_PILLARS

    built_in = {e for _, evs in BUILTIN_PILLARS for e in evs}
    by = {
        r["name"]: r
        for r in _json(capsys, "--list", "evals", "--json")["suites"]
    }
    assert [n for n in sorted(built_in) if by[n]["docs"] is None] == []


def test_pillars_json_matches_the_table(capsys):
    from gbench.runners.evals import BUILTIN_PILLARS

    pillars = _json(capsys, "--list", "pillars", "--json")["pillars"]
    assert [p["name"] for p in pillars] == [t for t, _ in BUILTIN_PILLARS]
    assert [p["suites"] for p in pillars] == [
        sorted(e) for _, e in BUILTIN_PILLARS
    ]


def test_golden_tasks_json_lists_every_task(capsys):
    tasks = _json(capsys, "--list", "golden", "--json")["golden_tasks"]
    files = sorted((REPO / "gbench" / "golden_dataset").glob("*.json"))
    assert len(tasks) == len(files) > 0
    assert all(t["id"] and "error" not in t for t in tasks)


def test_plugins_json(capsys, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GBENCH_EVAL_PLUGINS_PATH", raising=False)
    none = _json(capsys, "--list", "plugins", "--json")["plugins"]
    assert none["paths"] == [] and none["suites"] == [] and "note" in none
    examples = str(REPO / "examples" / "custom_evals")
    found = _json(
        capsys, "--list", "plugins", "--json", "--eval-plugins-dir", examples
    )["plugins"]
    assert found["paths"] == [examples]
    qa = next(s for s in found["suites"] if s["name"] == "custom_qa")
    assert "CUSTOM DOMAIN" in qa["pillar"]


def test_eval_provenance_json_agrees_with_the_table(capsys):
    doc = _json(capsys, "--eval-provenance", "--json")
    assert cli.main(["--eval-provenance"]) == 0
    head = re.search(
        r"\((\d+)/(\d+) reconciled, (\d+) version-pinned",
        capsys.readouterr().out,
    )
    assert head, "the table's header changed"
    reconciled, total, pinned = map(int, head.groups())
    assert (doc["reconciled"], len(doc["suites"]), doc["pinned"]) == (
        reconciled,
        total,
        pinned,
    )
    for row in doc["suites"]:
        assert row["status"] in ("reconciled", "unverified"), row
        if row["status"] == "reconciled":
            assert row["synced"] and isinstance(row["pinned"], bool), row


def test_json_alone_is_a_usage_error(capsys):
    with pytest.raises(SystemExit) as e:
        cli.main(["--json"])
    assert e.value.code == 2
    assert (
        "--json applies to --list and --eval-provenance"
        in capsys.readouterr().err
    )


def test_the_text_listing_is_unchanged_without_json(capsys):
    assert cli.main(["--list", "pillars"]) == 0
    out = capsys.readouterr().out
    assert out.lstrip().startswith("Built-in pillars")
    with pytest.raises(json.JSONDecodeError):
        json.loads(out)
