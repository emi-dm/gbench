# MCP server (`gbench-mcp`)

`gbench-mcp` is a read-only [Model Context Protocol](https://modelcontextprotocol.io) server.
MCP clients (Claude Code, Cursor, Codex and others) start it over stdio to discover gBench's
benchmarks and to read the runs already in a results directory. It never starts a run and
never writes a file: running benchmarks stays with the `gbench` CLI and `gbench-web`.

It reuses the Web UI's backend: the catalog comes from `gbench.web.cli_contract` and the run
index and comparison from `gbench.web.gcs_sync`, so an agent reads the same runs, scores and
divergences as the [Web UI](web-ui.md) shows.

[Back to the README](../README.md)

## Installation

Install the `mcp` optional extra in your existing gBench environment:

```bash
pip install -e ".[mcp]"
```

This adds the MCP Python SDK (`mcp>=2,<3`) and exposes the `gbench-mcp` console script.
`import gbench` does not import the SDK; only starting the server does. Without the extra,
`gbench-mcp` exits 2 with the install hint.

## Running it

An MCP client starts the server itself; point it at the results directory your runs write to
(`gbench --results-dir`, `./results` by default). Use an absolute path: the client may start
the server from another working directory.

```bash
# Claude Code
claude mcp add gbench -- gbench-mcp --results-dir /path/to/results
```

Clients configured with JSON (Cursor's `.cursor/mcp.json`, Claude Desktop and others):

```json
{
  "mcpServers": {
    "gbench": {
      "command": "gbench-mcp",
      "args": ["--results-dir", "/path/to/results"]
    }
  }
}
```

`python -m gbench.mcp_server` is the same as `gbench-mcp`.

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--results-dir` | `./results` | The benchmark results directory to read. |
| `--version` | | Print the version and exit. |

Only local results are read; the Web UI's GCS sync is not used.

## Tools

Every tool is annotated read-only and not destructive, and answers with compact JSON.

| Tool | Arguments | Returns |
| :--- | :--- | :--- |
| `list_benchmarks` | `pillar` (part of a pillar's name, e.g. `coding`), `query` (part of a suite's name or category) | one row per suite: pillar, categories, and what it needs (`sandboxed`: bubblewrap; `per_task_network`: Docker networks; `gemini_judge`: `GEMINI_API_KEY`; `logprobs`: `/v1/completions` with logprobs; `tool_calling`; license tier and `gated`), plus the pillars, the `--evals` groups (`audio`, `pt`, `safety`) and the Golden Set task ids |
| `list_runs` | `limit` (1 to 200, default 20), `model` (part of a model name), `suite` | the runs newest first: run id, models, mode, the suites with a result, record statuses, gBench commit and tags |
| `get_run_summary` | `run_id`, `full` (default false) | each `summary.json` record with its score, `status`, `status_reason`, `scaffold_id`, `subject_id`, `leaderboard_comparable` and its reason, and every `*_withheld_reason`; `full` returns each record whole. Also the run's failures and gBench commit. |
| `compare_runs` | `run_ids` (two or more) | `comparable`, the scaffold ids, the divergences and, per pillar, which scaffold fields changed; each score side by side, by run |

An unknown or unsafe run id is a tool error that says to call `list_runs`.

## Reading the results

The server's instructions tell the client what [Results](results.md) says:

- A score of `null` is withheld, never 0: the record's `status` and `*_withheld_reason`
  say why (a missing grader image, an unreachable endpoint, a harness error).
- Scores are comparable only under the same scaffold. `compare_runs` reports
  `comparable: false` and the divergences (`scaffold_id`, `decode`, `dataset_snapshot`...)
  when they are not; see [Scaffold versioning](scaffold-versioning.md).
- A record with `leaderboard_comparable: false` (an `--eval-limit` subset, for example) is not
  a leaderboard number; its reason says why.
