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

"""`gbench --list ... --json` and `gbench --eval-provenance --json`.

The same facts the --list tables print, as one JSON document on stdout, for
scripts and coding agents: which suites exist, which pillar and `--evals`
groups each belongs to, and what each needs before it can run (bubblewrap, a
tool-call parser, Docker networks, a Gemini judge key, log-probabilities, a
license or gate the --exclude-nc / --exclude-gated guards act on). Each value
comes from the registry the run itself uses, so the listing cannot drift from
what a run does. Nothing here starts a server or contacts an endpoint.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

#: Bumped when a field is removed or changes meaning (adding one does not).
SCHEMA_VERSION = 1

#: The `--evals` names that expand to a group of suites, besides suite names.
EVALS_GROUPS = ("all", "pt", "audio", "safety", "plugins")

_DOCS_EVALS = Path(__file__).resolve().parent.parent / "docs" / "evals"


def _provenance(name: str) -> Dict[str, Any]:
    from .runners.eval_suites.canonical_sync import (
        canonical_sync_for,
        entry_pinned,
    )

    cs = canonical_sync_for(name)
    if cs.get("status") != "reconciled":
        return {"status": "unverified"}
    ref = (
        cs.get("checksum")
        or cs.get("revision")
        or cs.get("dataset")
        or cs.get("upstream")
        or None
    )
    return {
        "status": "reconciled",
        "synced": cs.get("synced"),
        "pinned": bool(entry_pinned(cs)),
        "ref": ref,
    }


def suites() -> List[Dict[str, Any]]:
    """Every built-in suite, sorted by name, with its pillar and needs."""
    from .runners.eval_suites import (
        SANDBOXED_SUITES,
        SUITES,
        suite_requires_tool_calling,
    )
    from .runners.eval_suites.licenses import suite_license_info
    from .runners.evals import (
        BUILTIN_PILLARS,
        NAMED_ONLY_SUITES,
        builtin_all_suites,
        builtin_audio_suites,
        builtin_pt_suites,
        builtin_safety_suites,
    )
    from .smoke import AGENT_SUITES, GEMINI_SUITES, LOGPROB_SUITES
    from .utils.calibrate import PER_TASK_NETWORK_SUITES

    pillar_of = {e: p for p, evs in BUILTIN_PILLARS for e in evs}
    groups = {
        "all": set(builtin_all_suites()),
        "pt": set(builtin_pt_suites()),
        "audio": set(builtin_audio_suites()),
        "safety": set(builtin_safety_suites()),
    }
    rows = []
    for name in sorted(SUITES):
        lic = suite_license_info(name)
        doc = _DOCS_EVALS / f"{name}.md"
        rows.append(
            {
                "name": name,
                "pillar": pillar_of.get(name),
                "evals_groups": [
                    g
                    for g in ("all", "pt", "audio", "safety")
                    if name in groups[g]
                ],
                "named_only": name in NAMED_ONLY_SUITES,
                "needs": {
                    # The model's tool-call parser (--tool-call-parser).
                    "tool_call_parser": bool(
                        suite_requires_tool_calling(name)
                    ),
                    # Linux with bubblewrap and prctl, for model-written code.
                    "bubblewrap": name in SANDBOXED_SUITES,
                    # One Docker network per task: --sandboxes is bounded by
                    # the free networks in Docker's address pools.
                    "docker_network_per_task": name in PER_TASK_NETWORK_SUITES,
                    # The Gemini cascade: GEMINI_API_KEY or GEMINI_API_KEYS.
                    "gemini_api_key": name in GEMINI_SUITES,
                    # /v1/completions with log-probabilities (base models).
                    "logprobs": name in LOGPROB_SUITES,
                },
                "agent_loop": name in AGENT_SUITES,
                "license": {
                    "id": lic.license_id,
                    "tier": lic.license_tier,
                    "gated": bool(lic.gated),
                },
                "provenance": _provenance(name),
                "docs": (f"docs/evals/{name}.md" if doc.is_file() else None),
            }
        )
    return rows


def pillars() -> List[Dict[str, Any]]:
    from .runners.evals import BUILTIN_PILLARS, NAMED_ONLY_SUITES

    return [
        {
            "name": title,
            "suites": sorted(evs),
            "named_only": sorted(e for e in evs if e in NAMED_ONLY_SUITES),
        }
        for title, evs in BUILTIN_PILLARS
    ]


def golden_tasks() -> List[Dict[str, Any]]:
    """The Golden Set tasks (gbench/golden_dataset/*.json)."""
    rows = []
    for fp in sorted(
        (Path(__file__).parent / "golden_dataset").glob("*.json")
    ):
        try:
            data = json.loads(fp.read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            rows.append({"id": fp.stem, "error": type(e).__name__})
            continue
        rows.append(
            {
                "id": str(data.get("id", fp.stem)),
                "category": data.get("category"),
                "description": data.get("description", data.get("name")),
            }
        )
    return rows


def plugins(paths: Optional[Sequence[str]]) -> Dict[str, Any]:
    if not paths:
        return {
            "paths": [],
            "suites": [],
            "note": "no plugin directory: pass --eval-plugins-dir PATH or "
            "set GBENCH_EVAL_PLUGINS_PATH",
        }
    from .runners.eval_suites.loader import (
        CUSTOM_PILLARS,
        discover_and_register_plugins,
    )

    found = discover_and_register_plugins(list(paths))
    return {
        "paths": list(paths),
        "suites": [
            {"name": n, "pillar": CUSTOM_PILLARS.get(n, "Custom Plugin")}
            for n in sorted(found)
        ],
    }


def catalog(
    what: str = "all", plugin_paths: Optional[Sequence[str]] = None
) -> Dict[str, Any]:
    """The `--list <what> --json` document."""
    import gbench

    def show(kind: str) -> bool:
        return what in (kind, "all")

    doc: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "gbench_version": gbench.__version__,
        "list": what,
    }
    if show("pillars"):
        doc["pillars"] = pillars()
    if show("evals"):
        doc["suites"] = suites()
        doc["evals_groups"] = list(EVALS_GROUPS)
    if show("presets"):
        doc["presets"] = [
            {"name": "quick", "description": "reduced scenario set"},
            {"name": "default", "description": "full scenario set"},
        ]
    if show("golden"):
        doc["golden_tasks"] = golden_tasks()
    if show("models"):
        from .core.models import registry

        doc["models"] = {
            "builtin": [],
            "note": "each --models id is its own model: a Hugging Face repo "
            "id, a local checkpoint, a gs:// path or an endpoint's served id",
            "registered": [
                {"short_name": m.short_name, "hf_model_id": m.hf_model_id}
                for m in registry.list_all()
            ],
        }
    if show("tokenizers"):
        doc["tokenizers"] = {
            "builtin": [],
            "note": "pass a Hugging Face repo id or local path to "
            "--tokenizer; --remote-endpoint requires it",
        }
    if show("plugins"):
        doc["plugins"] = plugins(plugin_paths)
    return doc


def provenance() -> Dict[str, Any]:
    """The `--eval-provenance --json` document."""
    import gbench

    from .runners.eval_suites import SUITES

    rows = [{"name": n, **_provenance(n)} for n in sorted(SUITES)]
    return {
        "schema_version": SCHEMA_VERSION,
        "gbench_version": gbench.__version__,
        "reconciled": sum(r["status"] == "reconciled" for r in rows),
        "pinned": sum(bool(r.get("pinned")) for r in rows),
        "suites": rows,
    }
