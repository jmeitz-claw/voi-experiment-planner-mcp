# VOI / Active Experiment Planner

VOI / Active Experiment Planner is a deterministic value-of-information and optimal experimental design engine for agents that must decide which experiment, probe, or measurement to run next. Agents submit mutually exclusive hypotheses with priors, candidate actions with a utility for each hypothesis, candidate experiments with outcome likelihoods, cost, and latency, and optionally design candidates, agents, and a budget. The runtime returns the baseline decision value, the expected value of perfect information (EVPI), the expected value of sample information (EVSI) and expected information gain for each experiment, a ranking with a recommended experiment, a batch selected under budget and latency limits, a D-optimal or A-optimal design, experiment assignments to agents in parallel waves, and a deterministic explanation.

It is not a language model. It does not run experiments or judge whether a hypothesis is true. It applies fixed calculations to the hypotheses, actions, and experiments that your agents submit.

Two ways to run it:

1. **Free local/edge stdio MCP server.** Run `python3 voi_mcp_stdio.py` on your own machine. No account is needed.
2. **Hosted pay-per-call endpoint.** Call `experiment-plan` mode of the Apify Actor [PowerPoint Visual & Layout QA Verifier](https://apify.com/balmy_carving/pptx-visual-layout-qa-verifier) through the Apify MCP server or the Apify REST API. Each successful call is priced at $0.10 on the Free tier (`experiment-plan`; $0.09 Bronze, $0.08 Silver, $0.07 Gold) plus the Actor start event. Invalid input is not charged the `experiment-plan` event.

The local files are written for Python 3.12 and use only the Python standard library. They have no runtime dependencies.

## What it does

- **Submit and validate.** `submit_hypotheses_and_experiments` validates the hypotheses, actions, experiments, and agents and echoes the normalized input.
- **EVPI.** `compute_evpi` computes the baseline decision value `v0` of the best action under the current priors, the value with perfect information, and `evpi`, the difference between them. It also reports the baseline action and the best action for each hypothesis.
- **EVSI.** `score_experiment_evsi` computes, for each experiment, the expected decision value after observing its outcome, minus the baseline value, and the net EVSI after cost.
- **Information gain.** `score_information_gain` computes the expected information gain (EIG) and expected KL divergence for each experiment. `options.eig_log_base` selects `e` (default), `2`, or `10`.
- **Ranking.** `rank_next_experiments` ranks experiments by net EVSI, then EIG, then id, and names the recommended experiment.
- **Batch selection.** `select_experiment_batch` selects a batch with lazy greedy (CELF) selection under the budget limits `max_cost`, `max_latency`, `max_concurrency`, and `max_batch`, and reports the joint EIG and why selection stopped.
- **Optimal design.** `select_optimal_design` chooses design points from `design.candidates` for a design of `design.size` runs, using criterion `D` (determinant) or `A` (trace of the inverse information matrix). Replicates are allowed when `allow_replicates` is true.
- **Agent allocation.** `allocate_experiments_to_agents` assigns the selected experiments to agents and packs them into parallel waves, respecting each agent's `max_parallel`.
- **Explanation.** `explain_recommendation` returns a deterministic text summary of the baseline action, EVPI, recommendation, batch, stop reason, waves, and design.

## Local stdio MCP server

```bash
python3 voi_mcp_stdio.py
```

The server speaks MCP over standard input and output. It accepts one JSON-RPC message per line, and also accepts `Content-Length` framed messages. MCP client configuration:

```json
{
  "mcpServers": {
    "voi-experiment-planner": {
      "command": "python3",
      "args": ["/absolute/path/to/voi_mcp_stdio.py"]
    }
  }
}
```

Tools:

| Tool | Role | Purpose |
| --- | --- | --- |
| `submit_hypotheses_and_experiments` | Proposer | Validate and echo hypotheses, actions, experiments, and agents. |
| `compute_evpi` | Synthesizer | Baseline decision value V0 and expected value of perfect information. |
| `score_experiment_evsi` | Scout | Expected value of sample information for each experiment. |
| `score_information_gain` | Scout | Expected information gain and expected KL for each experiment. |
| `rank_next_experiments` | Planner | Rank experiments by net EVSI, then EIG, then id. |
| `select_experiment_batch` | Planner | Lazy-greedy / CELF batch selection under budget and latency. |
| `select_optimal_design` | Designer | D-optimal or A-optimal experimental design. |
| `allocate_experiments_to_agents` | Coordinator | Deterministic agent assignment and wave packing. |
| `explain_recommendation` | Critic | Deterministic explanation of the recommendation. |
| `experiment_plan_step` | Batch caller | Run the requested VOI operations end to end. |

Each tool takes the same input object described below, either directly as `arguments` or nested under `arguments.input`. The nine role tools force their own operation, so an `operations` list in their arguments is replaced. `experiment_plan_step` runs the `operations` you pass, or every operation applicable to the supplied data when `operations` is omitted.

### Statelessness

Every tool call is independent. The server keeps no hypotheses, experiments, or results between calls or across restarts, and each call must include all the data it needs. The same input produces the same canonical output and `result_sha256`.

## Local batch CLI

```bash
python3 voi_cli.py --input examples/demo_input.json
python3 voi_cli.py < examples/demo_input.json
```

The CLI reads one JSON payload from a file (`--input` or `-i`), or from standard input when no file is given. It prints canonical JSON (sorted keys, compact separators) followed by a newline. On success it exits 0 with `status: "ok"`. Invalid input exits 2 and prints `status: "invalid_input"` with a sorted `errors` list on standard output. The demo input runs all nine operations, and its `result_sha256` is `c43ac60340b909e3775b518f14932c09abca92b955ec819040b0a4590818ee98`.

You can also import the engine: `from voi_cli import run_experiment_plan_step`.

## Hosted pay-per-call endpoint

MCP (Streamable HTTP):

```text
https://mcp.apify.com?tools=balmy_carving/pptx-visual-layout-qa-verifier
```

- MCP tool name: `balmy_carving--pptx-visual-layout-qa-verifier`
- MCP auth: Apify OAuth, or the header `Authorization: Bearer <your Apify API token>`. Runs are billed to your Apify account. Do not commit a real token.

REST, returning the dataset items:

```bash
curl -X POST \
  "https://api.apify.com/v2/actors/balmy_carving~pptx-visual-layout-qa-verifier/run-sync-get-dataset-items" \
  -H "Authorization: Bearer <APIFY_TOKEN>" \
  -H "Content-Type: application/json" \
  -d @examples/demo_input.json
```

The same Actor checks PowerPoint decks in its default mode. Send `"mode": "experiment-plan"` to use the planner. If `mode` is omitted, an input that contains `hypotheses` and neither `fileUrl` nor `fileBase64` is also routed to the planner. `"mode": "pptx"` always runs the PowerPoint check, even if experiment-plan fields are present.

### Input

| Field | Type | Description |
| --- | --- | --- |
| `mode` | string | `"experiment-plan"`. Defaults to `"experiment-plan"` when omitted and the input is routed to the planner. |
| `hypotheses` | array | `{ "id", "prior" }`. Mutually exclusive hypotheses. Priors must be greater than 0 and are normalized if they do not sum to 1. |
| `actions` | array | `{ "id", "utility" }`. `utility` maps every hypothesis id to a number. |
| `experiments` | array | `{ "id", "agent", "cost", "latency", "outcomes" }`. Each outcome is `{ "id", "likelihood" }`, and the likelihoods for each hypothesis must sum to 1 across outcomes. `cost` must be a finite number greater than or equal to 0. |
| `design` | object | `{ "candidates": [{ "id", "row" }], "size", "criterion", "allow_replicates" }`. `criterion` is `D` or `A`. |
| `agents` | array | `{ "id", "max_parallel" }`. Agents that can run experiments in parallel waves. |
| `budget` | object | Optional limits: `max_cost`, `max_latency`, `max_concurrency`, `max_batch`, `cost_weight`. |
| `operations` | array | Optional subset of the nine operations. Omit to run every operation applicable to the supplied data. |
| `options` | object | Optional: `eig_log_base`, `tol`, `exact_design_cap`, `float_digits`. Unknown option keys are rejected. |

Limits: at most 64 hypotheses, 64 actions, 256 experiments, 32 outcomes per experiment, 128 design candidates, and 12 design dimensions.

### Output

`status: "ok"`, `engine_version`, `mode`, `operations_run`, per-operation results in `modules`, `normalized_priors`, `warnings`, and `result_sha256`, the SHA-256 of the canonical result without the hash field. Top-level `v0`, `baseline_action`, and `evpi` appear when `compute_evpi` ran; `ranking` and `recommended` when `rank_next_experiments` ran; `batch` when `select_experiment_batch` ran; `batch_latency` when `allocate_experiments_to_agents` ran; and `design` when `select_optimal_design` ran.

Demo input (shortened; the full input is `examples/demo_input.json`):

```json
{
  "mode": "experiment-plan",
  "hypotheses": [
    {"id": "h1", "prior": 0.5},
    {"id": "h2", "prior": 0.3},
    {"id": "h3", "prior": 0.2}
  ],
  "actions": [
    {"id": "ship", "utility": {"h1": 10, "h2": 2, "h3": -6}},
    {"id": "revise", "utility": {"h1": 1, "h2": 4, "h3": 3}},
    {"id": "drop", "utility": {"h1": -4, "h2": 0, "h3": 5}}
  ],
  "experiments": [
    {
      "id": "probe-a",
      "agent": "scout-1",
      "cost": 1.0,
      "latency": 2.0,
      "outcomes": [
        {"id": "pos", "likelihood": {"h1": 0.8, "h2": 0.3, "h3": 0.1}},
        {"id": "neg", "likelihood": {"h1": 0.2, "h2": 0.7, "h3": 0.9}}
      ]
    },
    {
      "id": "probe-b",
      "agent": "scout-2",
      "cost": 1.0,
      "latency": 1.0,
      "outcomes": [
        {"id": "pos", "likelihood": {"h1": 0.25, "h2": 0.75, "h3": 0.4}},
        {"id": "neg", "likelihood": {"h1": 0.75, "h2": 0.25, "h3": 0.6}}
      ]
    }
  ],
  "operations": [
    "submit_hypotheses_and_experiments",
    "compute_evpi",
    "score_experiment_evsi",
    "score_information_gain",
    "rank_next_experiments",
    "select_experiment_batch",
    "select_optimal_design",
    "allocate_experiments_to_agents",
    "explain_recommendation"
  ]
}
```

Demo result (top-level fields; the per-operation details in `modules` are left out):

```json
{
  "status": "ok",
  "mode": "experiment-plan",
  "engine_version": "0.1.0",
  "baseline_action": "ship",
  "v0": 4.4,
  "evpi": 2.8,
  "recommended": "probe-a",
  "ranking": ["probe-a", "probe-b"],
  "batch": {"joint_eig": 0.277575061697, "method": "lazy_greedy", "selected": ["probe-a", "probe-b"], "stop_reason": "no_remaining_feasible"},
  "batch_latency": 2.0,
  "design": {"counts": {"p1": 1, "p2": 1, "p3": 1, "p4": 1}, "criterion": "D", "det": 10.0, "infeasible": false, "method": "exact", "trace_inv": 2.7},
  "result_sha256": "c43ac60340b909e3775b518f14932c09abca92b955ec819040b0a4590818ee98"
}
```

Invalid input, such as an unknown hypothesis id, likelihoods that do not sum to 1, a negative cost, or an unknown operation, returns `status: "invalid_input"` with `errors` from the local CLI and MCP tools. In hosted mode it fails the run with an `invalid_input` message, writes no dataset item, and is not charged the `experiment-plan` event.

`result_sha256` is computed by the engine before the result is stored. When a stored hosted result is downloaded, whole-number values such as `2.0` can appear as `2`; re-hashing the downloaded JSON can then differ from the returned `result_sha256`.

## Price

| Event | Price | When it is charged |
| --- | --- | --- |
| `experiment-plan` | $0.10 Free tier; $0.09 Bronze, $0.08 Silver, $0.07 Gold | Once per successful planner call, after the result is saved. |
| `apify-actor-start` | $0.00005 | When the Actor starts. |

The local stdio server and CLI are free to run on your own machine. See the Actor's Pricing tab for current prices.

## Discovery files

- `server.json`: Official MCP Registry metadata for the hosted endpoint.
- `.well-known/agent.json` and `.well-known/agent-card.json`: discovery cards. They are discovery documents, not a native A2A protocol endpoint.
- `llms.txt`: short summary for language models.

## License

MIT. See `LICENSE`.


## Glama

[![jmeitz-claw/voi-experiment-planner-mcp MCP server](https://glama.ai/mcp/servers/jmeitz-claw/voi-experiment-planner-mcp/badges/score.svg)](https://glama.ai/mcp/servers/jmeitz-claw/voi-experiment-planner-mcp)

On [Glama](https://glama.ai/mcp/servers/jmeitz-claw/voi-experiment-planner-mcp), you can browse this server's tools and check its quality score, or test an MCP server online with the [Glama MCP Inspector](https://glama.ai/mcp/inspector).



