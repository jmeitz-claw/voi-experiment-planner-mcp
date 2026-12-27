#!/usr/bin/env python3
"""VOI MCP stdio server with bundled deterministic experiment-plan engine.

Standalone single-file Python 3.12 stdlib JSON-RPC 2.0 server.
Usage: python3 voi_mcp_stdio.py
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import sys
from typing import Any

ENGINE_VERSION = "0.1.0"

ALL_OPERATIONS = (
    "submit_hypotheses_and_experiments",
    "compute_evpi",
    "score_experiment_evsi",
    "score_information_gain",
    "rank_next_experiments",
    "select_experiment_batch",
    "select_optimal_design",
    "allocate_experiments_to_agents",
    "explain_recommendation",
)

DEFAULT_OPTIONS = {
    "eig_log_base": "e",
    "tol": 1e-9,
    "exact_design_cap": 200000,
    "float_digits": 12,
}

ALLOWED_OPTION_KEYS = frozenset(DEFAULT_OPTIONS)
ALLOWED_TOP_LEVEL = frozenset(
    {
        "mode",
        "hypotheses",
        "actions",
        "experiments",
        "design",
        "agents",
        "budget",
        "operations",
        "options",
    }
)
ALLOWED_BUDGET_KEYS = frozenset(
    {"max_cost", "max_latency", "max_concurrency", "max_batch", "cost_weight"}
)
ALLOWED_DESIGN_KEYS = frozenset({"candidates", "size", "criterion", "allow_replicates"})
ALLOWED_HYPOTHESIS_KEYS = frozenset({"id", "prior"})
ALLOWED_ACTION_KEYS = frozenset({"id", "utility"})
ALLOWED_EXPERIMENT_KEYS = frozenset({"id", "agent", "cost", "latency", "outcomes"})
ALLOWED_OUTCOME_KEYS = frozenset({"id", "likelihood"})
ALLOWED_CANDIDATE_KEYS = frozenset({"id", "row"})
ALLOWED_AGENT_KEYS = frozenset({"id", "max_parallel"})
ALLOWED_LOG_BASES = frozenset({"e", "2", "10"})

MAX_HYPOTHESES = 64
MAX_ACTIONS = 64
MAX_EXPERIMENTS = 256
MAX_OUTCOMES = 32
MAX_CANDIDATES = 128
MAX_DESIGN_DIM = 12
MAX_JOINT_OUTCOMES = 2_000_000
FEDOROV_MAX_PASSES = 256


class InvalidInput(Exception):
    def __init__(self, errors: list[str]) -> None:
        self.errors = errors
        super().__init__("; ".join(errors))


def canonical_dumps(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _as_float(value: Any) -> float:
    return float(value)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def round_float(value: float, digits: int) -> float:
    if not math.isfinite(value):
        return value
    rounded = round(value, digits)
    if rounded == 0.0:
        return 0.0
    return rounded


def round_tree(obj: Any, digits: int) -> Any:
    if isinstance(obj, float):
        return round_float(obj, digits)
    if isinstance(obj, dict):
        return {k: round_tree(v, digits) for k, v in obj.items()}
    if isinstance(obj, list):
        return [round_tree(v, digits) for v in obj]
    if isinstance(obj, tuple):
        return [round_tree(v, digits) for v in obj]
    return obj


def attach_hash(result: dict[str, Any], digits: int) -> dict[str, Any]:
    rounded = round_tree(result, digits)
    payload = {k: v for k, v in rounded.items() if k != "result_sha256"}
    rounded["result_sha256"] = sha256_hex(canonical_dumps(payload))
    return rounded


def invalid_result(errors: list[str], digits: int = 12) -> dict[str, Any]:
    result = {
        "status": "invalid_input",
        "engine_version": ENGINE_VERSION,
        "errors": sorted(set(errors)),
        "warnings": [],
    }
    return attach_hash(result, digits)


def _require_dict(value: Any, path: str, errors: list[str]) -> dict[str, Any] | None:
    if not isinstance(value, dict):
        errors.append(f"{path} must be an object")
        return None
    return value


def _require_list(value: Any, path: str, errors: list[str]) -> list[Any] | None:
    if not isinstance(value, list):
        errors.append(f"{path} must be an array")
        return None
    return value


def _require_str(value: Any, path: str, errors: list[str]) -> str | None:
    if not isinstance(value, str) or value == "":
        errors.append(f"{path} must be a non-empty string")
        return None
    return value


def _unknown_keys(obj: dict[str, Any], allowed: frozenset[str], path: str, errors: list[str]) -> None:
    for key in obj:
        if key not in allowed:
            errors.append(f"unknown field: {path}.{key}" if path else f"unknown field: {key}")


def parse_options(raw: Any, errors: list[str]) -> dict[str, Any]:
    options = dict(DEFAULT_OPTIONS)
    if raw is None:
        return options
    obj = _require_dict(raw, "options", errors)
    if obj is None:
        return options
    for key in obj:
        if key not in ALLOWED_OPTION_KEYS:
            errors.append(f"unknown option: {key}")
    if "eig_log_base" in obj:
        base = obj["eig_log_base"]
        if base in (2, 10):
            base = str(base)
        if base not in ALLOWED_LOG_BASES:
            errors.append('options.eig_log_base must be "e", "2", or "10"')
        else:
            options["eig_log_base"] = base
    if "tol" in obj:
        tol = obj["tol"]
        if not _is_number(tol) or not math.isfinite(float(tol)) or float(tol) <= 0.0:
            errors.append("options.tol must be a finite number > 0")
        else:
            options["tol"] = float(tol)
    if "exact_design_cap" in obj:
        cap = obj["exact_design_cap"]
        if not _is_int(cap) or cap < 1:
            errors.append("options.exact_design_cap must be an integer >= 1")
        else:
            options["exact_design_cap"] = cap
    if "float_digits" in obj:
        digits = obj["float_digits"]
        if not _is_int(digits) or digits < 0 or digits > 15:
            errors.append("options.float_digits must be an integer in [0, 15]")
        else:
            options["float_digits"] = digits
    return options


def _parse_id_list(
    raw: Any,
    path: str,
    allowed_keys: frozenset[str],
    cap: int,
    errors: list[str],
    required: bool,
) -> list[dict[str, Any]]:
    if raw is None:
        if required:
            errors.append(f"{path} is required")
        return []
    items = _require_list(raw, path, errors)
    if items is None:
        return []
    if required and len(items) == 0:
        errors.append(f"{path} must be a non-empty array")
    if len(items) > cap:
        errors.append(f"{path} exceeds cap of {cap}")
    parsed: list[dict[str, Any]] = []
    seen: set[str] = set()
    for i, item in enumerate(items):
        obj = _require_dict(item, f"{path}[{i}]", errors)
        if obj is None:
            continue
        _unknown_keys(obj, allowed_keys, f"{path}[{i}]", errors)
        ident = _require_str(obj.get("id"), f"{path}[{i}].id", errors)
        if ident is None:
            continue
        if ident in seen:
            errors.append(f"duplicate {path} id: {ident}")
        seen.add(ident)
        parsed.append(obj)
    return parsed


def validate_and_normalize(payload: Any) -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []
    if not isinstance(payload, dict):
        raise InvalidInput(["input must be a JSON object"])

    _unknown_keys(payload, ALLOWED_TOP_LEVEL, "", errors)

    mode = payload.get("mode")
    if mode != "experiment-plan":
        errors.append('mode must be "experiment-plan"')

    options = parse_options(payload.get("options"), errors)
    tol = options["tol"]

    hyp_raw = _parse_id_list(
        payload.get("hypotheses"),
        "hypotheses",
        ALLOWED_HYPOTHESIS_KEYS,
        MAX_HYPOTHESES,
        errors,
        required=True,
    )
    hypotheses: list[dict[str, Any]] = []
    prior_sum = 0.0
    for i, obj in enumerate(hyp_raw):
        prior = obj.get("prior")
        if not _is_number(prior) or not math.isfinite(float(prior)):
            errors.append(f"hypotheses[{i}].prior must be a finite number")
            continue
        prior_f = float(prior)
        if prior_f < 0.0:
            errors.append(f"hypotheses[{i}].prior must be >= 0")
            continue
        prior_sum += prior_f
        hypotheses.append({"id": obj["id"], "prior": prior_f})

    if hypotheses and prior_sum == 0.0:
        errors.append("sum of priors is 0")
    elif hypotheses and prior_sum > 0.0 and abs(prior_sum - 1.0) > tol:
        warnings.append(
            f"priors normalized: sum was {prior_sum:.12g}, scaled to 1"
        )
        for hyp in hypotheses:
            hyp["prior"] = hyp["prior"] / prior_sum

    hyp_ids = [h["id"] for h in hypotheses]
    hyp_id_set = set(hyp_ids)

    act_raw = _parse_id_list(
        payload.get("actions"),
        "actions",
        ALLOWED_ACTION_KEYS,
        MAX_ACTIONS,
        errors,
        required=True,
    )
    actions: list[dict[str, Any]] = []
    for i, obj in enumerate(act_raw):
        util_raw = obj.get("utility")
        util_obj = _require_dict(util_raw, f"actions[{i}].utility", errors)
        utility: dict[str, float] = {}
        if util_obj is not None:
            for key in util_obj:
                if key not in hyp_id_set:
                    errors.append(f"actions[{i}].utility has unknown hypothesis id: {key}")
            for hid in hyp_ids:
                if hid not in util_obj:
                    errors.append(f"actions[{i}].utility missing hypothesis id: {hid}")
                    continue
                val = util_obj[hid]
                if not _is_number(val) or not math.isfinite(float(val)):
                    errors.append(f"actions[{i}].utility[{hid}] must be a finite number")
                else:
                    utility[hid] = float(val)
        actions.append({"id": obj["id"], "utility": utility})

    exp_raw = _parse_id_list(
        payload.get("experiments"),
        "experiments",
        ALLOWED_EXPERIMENT_KEYS,
        MAX_EXPERIMENTS,
        errors,
        required=False,
    )
    experiments: list[dict[str, Any]] = []
    for i, obj in enumerate(exp_raw):
        cost = obj.get("cost", 0.0)
        latency = obj.get("latency", 0.0)
        if not _is_number(cost) or not math.isfinite(float(cost)) or float(cost) < 0.0:
            errors.append(f"experiments[{i}].cost must be a finite number >= 0")
            cost_f = 0.0
        else:
            cost_f = float(cost)
        if not _is_number(latency) or not math.isfinite(float(latency)) or float(latency) < 0.0:
            errors.append(f"experiments[{i}].latency must be a finite number >= 0")
            lat_f = 0.0
        else:
            lat_f = float(latency)
        agent = obj.get("agent")
        if agent is not None:
            if not isinstance(agent, str) or agent == "":
                errors.append(f"experiments[{i}].agent must be a non-empty string")
                agent = None
        outcomes_raw = obj.get("outcomes")
        outcomes_list = _require_list(outcomes_raw, f"experiments[{i}].outcomes", errors)
        outcomes: list[dict[str, Any]] = []
        if outcomes_list is not None:
            if len(outcomes_list) == 0:
                errors.append(f"experiments[{i}].outcomes must be a non-empty array")
            if len(outcomes_list) > MAX_OUTCOMES:
                errors.append(f"experiments[{i}].outcomes exceeds cap of {MAX_OUTCOMES}")
            seen_out: set[str] = set()
            for j, outcome in enumerate(outcomes_list):
                oobj = _require_dict(outcome, f"experiments[{i}].outcomes[{j}]", errors)
                if oobj is None:
                    continue
                _unknown_keys(oobj, ALLOWED_OUTCOME_KEYS, f"experiments[{i}].outcomes[{j}]", errors)
                oid = _require_str(oobj.get("id"), f"experiments[{i}].outcomes[{j}].id", errors)
                if oid is None:
                    continue
                if oid in seen_out:
                    errors.append(f"duplicate outcome id in experiments[{i}]: {oid}")
                seen_out.add(oid)
                like_obj = _require_dict(
                    oobj.get("likelihood"),
                    f"experiments[{i}].outcomes[{j}].likelihood",
                    errors,
                )
                likelihood: dict[str, float] = {}
                if like_obj is not None:
                    for key in like_obj:
                        if key not in hyp_id_set:
                            errors.append(
                                f"experiments[{i}].outcomes[{j}].likelihood has unknown hypothesis id: {key}"
                            )
                    for hid in hyp_ids:
                        if hid not in like_obj:
                            errors.append(
                                f"experiments[{i}].outcomes[{j}].likelihood missing hypothesis id: {hid}"
                            )
                            continue
                        val = like_obj[hid]
                        if not _is_number(val) or not math.isfinite(float(val)):
                            errors.append(
                                f"experiments[{i}].outcomes[{j}].likelihood[{hid}] must be a finite number"
                            )
                            continue
                        lf = float(val)
                        if lf < 0.0 or lf > 1.0:
                            errors.append(
                                f"experiments[{i}].outcomes[{j}].likelihood[{hid}] must be in [0, 1]"
                            )
                        likelihood[hid] = lf
                outcomes.append({"id": oid, "likelihood": likelihood})
            if hyp_ids and outcomes:
                for hid in hyp_ids:
                    total = 0.0
                    complete = True
                    for outcome in outcomes:
                        if hid not in outcome["likelihood"]:
                            complete = False
                            break
                        total += outcome["likelihood"][hid]
                    if complete and abs(total - 1.0) > tol:
                        errors.append(
                            f"experiments[{i}] likelihoods for {hid} sum to {total:.12g}, expected 1"
                        )
        experiments.append(
            {
                "id": obj["id"],
                "agent": agent,
                "cost": cost_f,
                "latency": lat_f,
                "outcomes": outcomes,
            }
        )

    agents_raw = _parse_id_list(
        payload.get("agents"),
        "agents",
        ALLOWED_AGENT_KEYS,
        256,
        errors,
        required=False,
    )
    agents: list[dict[str, Any]] = []
    for i, obj in enumerate(agents_raw):
        mp = obj.get("max_parallel", 1)
        if not _is_int(mp) or mp < 1:
            errors.append(f"agents[{i}].max_parallel must be an integer >= 1")
            mp = 1
        agents.append({"id": obj["id"], "max_parallel": mp})

    budget = {
        "max_cost": None,
        "max_latency": None,
        "max_concurrency": None,
        "max_batch": None,
        "cost_weight": 0.0,
    }
    if "budget" in payload and payload.get("budget") is not None:
        bobj = _require_dict(payload.get("budget"), "budget", errors)
        if bobj is not None:
            _unknown_keys(bobj, ALLOWED_BUDGET_KEYS, "budget", errors)
            if "max_cost" in bobj and bobj["max_cost"] is not None:
                val = bobj["max_cost"]
                if not _is_number(val) or not math.isfinite(float(val)) or float(val) < 0.0:
                    errors.append("budget.max_cost must be a finite number >= 0")
                else:
                    budget["max_cost"] = float(val)
            if "max_latency" in bobj and bobj["max_latency"] is not None:
                val = bobj["max_latency"]
                if not _is_number(val) or not math.isfinite(float(val)) or float(val) < 0.0:
                    errors.append("budget.max_latency must be a finite number >= 0")
                else:
                    budget["max_latency"] = float(val)
            if "max_concurrency" in bobj and bobj["max_concurrency"] is not None:
                val = bobj["max_concurrency"]
                if not _is_int(val) or val < 1:
                    errors.append("budget.max_concurrency must be an integer >= 1")
                else:
                    budget["max_concurrency"] = val
            if "max_batch" in bobj and bobj["max_batch"] is not None:
                val = bobj["max_batch"]
                if not _is_int(val) or val < 0:
                    errors.append("budget.max_batch must be an integer >= 0")
                else:
                    budget["max_batch"] = val
            if "cost_weight" in bobj and bobj["cost_weight"] is not None:
                val = bobj["cost_weight"]
                if not _is_number(val) or not math.isfinite(float(val)):
                    errors.append("budget.cost_weight must be a finite number")
                else:
                    budget["cost_weight"] = float(val)

    design = None
    if "design" in payload and payload.get("design") is not None:
        dobj = _require_dict(payload.get("design"), "design", errors)
        if dobj is not None:
            _unknown_keys(dobj, ALLOWED_DESIGN_KEYS, "design", errors)
            cand_raw = _parse_id_list(
                dobj.get("candidates"),
                "design.candidates",
                ALLOWED_CANDIDATE_KEYS,
                MAX_CANDIDATES,
                errors,
                required=True,
            )
            candidates: list[dict[str, Any]] = []
            dim: int | None = None
            for i, obj in enumerate(cand_raw):
                row_raw = obj.get("row")
                row_list = _require_list(row_raw, f"design.candidates[{i}].row", errors)
                row: list[float] = []
                if row_list is not None:
                    if len(row_list) == 0:
                        errors.append(f"design.candidates[{i}].row must be non-empty")
                    if len(row_list) > MAX_DESIGN_DIM:
                        errors.append(
                            f"design.candidates[{i}].row dimension exceeds cap of {MAX_DESIGN_DIM}"
                        )
                    if dim is None:
                        dim = len(row_list)
                    elif len(row_list) != dim:
                        errors.append("design candidate rows must share the same dimension")
                    for j, val in enumerate(row_list):
                        if not _is_number(val) or not math.isfinite(float(val)):
                            errors.append(
                                f"design.candidates[{i}].row[{j}] must be a finite number"
                            )
                        else:
                            row.append(float(val))
                candidates.append({"id": obj["id"], "row": row})
            size = dobj.get("size")
            if not _is_int(size) or size < 1:
                errors.append("design.size must be an integer >= 1")
                size = 1
            criterion = dobj.get("criterion")
            if criterion not in ("D", "A"):
                errors.append('design.criterion must be "D" or "A"')
                criterion = "D"
            allow_replicates = dobj.get("allow_replicates", True)
            if not isinstance(allow_replicates, bool):
                errors.append("design.allow_replicates must be a boolean")
                allow_replicates = True
            if (
                candidates
                and not allow_replicates
                and isinstance(size, int)
                and size > len(candidates)
            ):
                errors.append("design.size exceeds candidate count when allow_replicates is false")
            design = {
                "candidates": candidates,
                "size": size if isinstance(size, int) else 1,
                "criterion": criterion if criterion in ("D", "A") else "D",
                "allow_replicates": bool(allow_replicates),
            }

    operations: list[str] | None
    if "operations" not in payload or payload.get("operations") is None:
        operations = None
    else:
        ops_raw = _require_list(payload.get("operations"), "operations", errors)
        operations = []
        if ops_raw is not None:
            seen_ops: set[str] = set()
            for i, op in enumerate(ops_raw):
                if not isinstance(op, str) or op == "":
                    errors.append(f"operations[{i}] must be a non-empty string")
                    continue
                if op not in ALL_OPERATIONS:
                    errors.append(f"unknown operation: {op}")
                    continue
                if op not in seen_ops:
                    operations.append(op)
                    seen_ops.add(op)

    if errors:
        raise InvalidInput(errors)

    hypotheses.sort(key=lambda h: h["id"])
    actions.sort(key=lambda a: a["id"])
    for exp in experiments:
        exp["outcomes"].sort(key=lambda o: o["id"])
    experiments.sort(key=lambda e: e["id"])
    agents.sort(key=lambda a: a["id"])
    if design is not None:
        design["candidates"].sort(key=lambda c: c["id"])

    return {
        "mode": "experiment-plan",
        "hypotheses": hypotheses,
        "actions": actions,
        "experiments": experiments,
        "design": design,
        "agents": agents,
        "budget": budget,
        "operations": operations,
        "options": options,
        "warnings": warnings,
    }


def _log_fn(base: str):
    if base == "2":
        return math.log2
    if base == "10":
        return math.log10
    return math.log


def entropy(probs: list[float], logf) -> float:
    total = 0.0
    for p in probs:
        if p > 0.0:
            total -= p * logf(p)
    return total


def kl_divergence(posterior: list[float], prior: list[float], logf) -> float:
    total = 0.0
    for q, p in zip(posterior, prior):
        if q > 0.0:
            if p <= 0.0:
                return math.inf
            total += q * logf(q / p)
    return total


def prior_vector(data: dict[str, Any]) -> tuple[list[str], list[float]]:
    ids = [h["id"] for h in data["hypotheses"]]
    priors = [h["prior"] for h in data["hypotheses"]]
    return ids, priors


def action_expected_utility(action: dict[str, Any], ids: list[str], probs: list[float]) -> float:
    total = 0.0
    util = action["utility"]
    for hid, p in zip(ids, probs):
        total += p * util[hid]
    return total


def best_action(data: dict[str, Any], ids: list[str], probs: list[float]) -> tuple[str, float, dict[str, float]]:
    values: dict[str, float] = {}
    best_id = None
    best_val = None
    for action in data["actions"]:
        val = action_expected_utility(action, ids, probs)
        values[action["id"]] = val
        if best_val is None or val > best_val or (val == best_val and action["id"] < best_id):
            best_val = val
            best_id = action["id"]
    assert best_id is not None and best_val is not None
    return best_id, best_val, values


def compute_baseline_and_evpi(data: dict[str, Any]) -> dict[str, Any]:
    ids, priors = prior_vector(data)
    action_id, v0, values = best_action(data, ids, priors)
    with_perfect = 0.0
    per_h: dict[str, Any] = {}
    for i, hid in enumerate(ids):
        best_u = None
        best_a = None
        for action in data["actions"]:
            u = action["utility"][hid]
            if best_u is None or u > best_u or (u == best_u and action["id"] < best_a):
                best_u = u
                best_a = action["id"]
        assert best_u is not None and best_a is not None
        with_perfect += priors[i] * best_u
        per_h[hid] = {"best_action": best_a, "utility": best_u}
    evpi = with_perfect - v0
    tol = data["options"]["tol"]
    if evpi < 0.0 and evpi >= -tol:
        evpi = 0.0
    if evpi < 0.0:
        evpi = 0.0
    return {
        "v0": v0,
        "baseline_action": action_id,
        "action_values": values,
        "perfect_information_value": with_perfect,
        "evpi": evpi,
        "best_action_by_hypothesis": per_h,
    }


def outcome_probability(outcome: dict[str, Any], ids: list[str], probs: list[float]) -> float:
    total = 0.0
    like = outcome["likelihood"]
    for hid, p in zip(ids, probs):
        total += p * like[hid]
    return total


def posterior_after_outcome(
    outcome: dict[str, Any], ids: list[str], probs: list[float], py: float
) -> list[float]:
    like = outcome["likelihood"]
    return [(probs[i] * like[ids[i]]) / py for i in range(len(ids))]


def score_evsi_for_experiment(
    data: dict[str, Any],
    experiment: dict[str, Any],
    baseline: dict[str, Any],
) -> dict[str, Any]:
    ids, priors = prior_vector(data)
    v0 = baseline["v0"]
    evpi = baseline["evpi"]
    tol = data["options"]["tol"]
    expected_post_value = 0.0
    skipped: list[str] = []
    outcome_rows: list[dict[str, Any]] = []
    mass = 0.0
    for outcome in experiment["outcomes"]:
        py = outcome_probability(outcome, ids, priors)
        if py <= 0.0:
            skipped.append(outcome["id"])
            outcome_rows.append(
                {
                    "id": outcome["id"],
                    "probability": 0.0,
                    "skipped": True,
                    "posterior": None,
                    "best_action": None,
                    "value": None,
                }
            )
            continue
        post = posterior_after_outcome(outcome, ids, priors, py)
        act, val, _ = best_action(data, ids, post)
        expected_post_value += py * val
        mass += py
        outcome_rows.append(
            {
                "id": outcome["id"],
                "probability": py,
                "skipped": False,
                "posterior": {hid: post[i] for i, hid in enumerate(ids)},
                "best_action": act,
                "value": val,
            }
        )
    evsi = expected_post_value - v0
    if evsi < 0.0 and evsi >= -tol:
        evsi = 0.0
    if evsi > evpi and evsi <= evpi + tol:
        evsi = evpi
    if evsi < 0.0:
        evsi = 0.0
    cost = experiment["cost"]
    cost_weight = data["budget"]["cost_weight"]
    evsi_per_cost = None if cost == 0.0 else evsi / cost
    evsi_over_evpi = None if evpi <= tol else evsi / evpi
    return {
        "id": experiment["id"],
        "evsi": evsi,
        "evsi_per_cost": evsi_per_cost,
        "net_evsi": evsi - cost_weight * cost,
        "evsi_over_evpi": evsi_over_evpi,
        "cost": cost,
        "latency": experiment["latency"],
        "skipped_outcomes": skipped,
        "outcomes": outcome_rows,
        "probability_mass": mass,
    }


def score_eig_for_experiment(data: dict[str, Any], experiment: dict[str, Any]) -> dict[str, Any]:
    ids, priors = prior_vector(data)
    logf = _log_fn(data["options"]["eig_log_base"])
    h_prior = entropy(priors, logf)
    expected_h = 0.0
    expected_kl = 0.0
    skipped: list[str] = []
    outcome_rows: list[dict[str, Any]] = []
    for outcome in experiment["outcomes"]:
        py = outcome_probability(outcome, ids, priors)
        if py <= 0.0:
            skipped.append(outcome["id"])
            outcome_rows.append(
                {
                    "id": outcome["id"],
                    "probability": 0.0,
                    "skipped": True,
                    "posterior_entropy": None,
                    "kl_to_prior": None,
                }
            )
            continue
        post = posterior_after_outcome(outcome, ids, priors, py)
        h_post = entropy(post, logf)
        kl = kl_divergence(post, priors, logf)
        expected_h += py * h_post
        expected_kl += py * kl
        outcome_rows.append(
            {
                "id": outcome["id"],
                "probability": py,
                "skipped": False,
                "posterior_entropy": h_post,
                "kl_to_prior": kl,
                "posterior": {hid: post[i] for i, hid in enumerate(ids)},
            }
        )
    eig = h_prior - expected_h
    if eig < 0.0 and eig >= -data["options"]["tol"]:
        eig = 0.0
    if expected_kl < 0.0 and expected_kl >= -data["options"]["tol"]:
        expected_kl = 0.0
    return {
        "id": experiment["id"],
        "eig": eig,
        "expected_kl": expected_kl,
        "prior_entropy": h_prior,
        "expected_posterior_entropy": expected_h,
        "log_base": data["options"]["eig_log_base"],
        "skipped_outcomes": skipped,
        "outcomes": outcome_rows,
    }


def experiment_feasible(experiment: dict[str, Any], budget: dict[str, Any]) -> bool:
    max_cost = budget["max_cost"]
    max_latency = budget["max_latency"]
    if max_cost is not None and experiment["cost"] > max_cost:
        return False
    if max_latency is not None and experiment["latency"] > max_latency:
        return False
    return True


def rank_experiments(
    data: dict[str, Any],
    evsi_rows: list[dict[str, Any]],
    eig_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    eig_by_id = {row["id"]: row for row in eig_rows}
    evsi_by_id = {row["id"]: row for row in evsi_rows}
    ranked: list[dict[str, Any]] = []
    for exp in data["experiments"]:
        ev = evsi_by_id[exp["id"]]
        ig = eig_by_id[exp["id"]]
        feasible = experiment_feasible(exp, data["budget"])
        ranked.append(
            {
                "id": exp["id"],
                "net_evsi": ev["net_evsi"],
                "evsi": ev["evsi"],
                "eig": ig["eig"],
                "expected_kl": ig["expected_kl"],
                "cost": exp["cost"],
                "latency": exp["latency"],
                "feasible": feasible,
                "agent": exp["agent"],
            }
        )
    ranked.sort(key=lambda r: (-r["net_evsi"], -r["eig"], r["id"]))
    for i, row in enumerate(ranked):
        row["rank"] = i + 1
    recommended = None
    for row in ranked:
        if row["feasible"]:
            recommended = row["id"]
            break
    return {
        "ranking": ranked,
        "order": [row["id"] for row in ranked],
        "recommended": recommended,
    }


def _joint_outcome_count(experiments: list[dict[str, Any]]) -> int:
    total = 1
    for exp in experiments:
        n = max(1, len(exp["outcomes"]))
        if total > MAX_JOINT_OUTCOMES // n:
            return MAX_JOINT_OUTCOMES + 1
        total *= n
    return total


def joint_information_gain(
    data: dict[str, Any], experiments: list[dict[str, Any]]
) -> float:
    if not experiments:
        return 0.0
    ids, priors = prior_vector(data)
    logf = _log_fn(data["options"]["eig_log_base"])
    h_prior = entropy(priors, logf)
    ordered = sorted(experiments, key=lambda e: e["id"])

    def recurse(idx: int, probs: list[float], path_p: float) -> float:
        if idx == len(ordered):
            return path_p * entropy(probs, logf)
        exp = ordered[idx]
        total = 0.0
        for outcome in exp["outcomes"]:
            py = outcome_probability(outcome, ids, probs)
            if py <= 0.0:
                continue
            post = posterior_after_outcome(outcome, ids, probs, py)
            total += recurse(idx + 1, post, path_p * py)
        return total

    expected_h = recurse(0, priors, 1.0)
    eig = h_prior - expected_h
    if eig < 0.0 and eig >= -data["options"]["tol"]:
        eig = 0.0
    return eig


def _agent_index(data: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {a["id"]: a for a in data["agents"]}


def assign_agents(
    data: dict[str, Any],
    experiments: list[dict[str, Any]],
    warnings: list[str],
) -> list[dict[str, Any]]:
    agents = data["agents"]
    known = _agent_index(data)
    assigned: list[dict[str, Any]] = []
    undeclared = [e for e in experiments if not e.get("agent")]
    undeclared_sorted = sorted(undeclared, key=lambda e: e["id"])
    rr_ids = [a["id"] for a in agents]
    rr_map: dict[str, str] = {}
    if rr_ids:
        for i, exp in enumerate(undeclared_sorted):
            rr_map[exp["id"]] = rr_ids[i % len(rr_ids)]
    implicit_warned: set[str] = set()
    for exp in sorted(experiments, key=lambda e: e["id"]):
        declared = exp.get("agent")
        if declared:
            agent_id = declared
            if declared not in known:
                if declared not in implicit_warned:
                    warnings.append(
                        f"undeclared agent treated as implicit with max_parallel=1: {declared}"
                    )
                    implicit_warned.add(declared)
        elif rr_ids:
            agent_id = rr_map[exp["id"]]
        else:
            agent_id = "unassigned"
        assigned.append(
            {
                "experiment": exp["id"],
                "agent": agent_id,
                "latency": exp["latency"],
                "cost": exp["cost"],
            }
        )
    return assigned


def _max_parallel_for(agent_id: str, data: dict[str, Any], implicit: set[str]) -> int:
    if agent_id == "unassigned":
        conc = data["budget"]["max_concurrency"]
        return conc if conc is not None else 10**9
    known = _agent_index(data)
    if agent_id in known:
        return known[agent_id]["max_parallel"]
    if agent_id in implicit or agent_id not in known:
        return 1
    return 1


def pack_waves(
    data: dict[str, Any], assignments: list[dict[str, Any]]
) -> dict[str, Any]:
    conc = data["budget"]["max_concurrency"]
    max_conc = conc if conc is not None else 10**9
    implicit = {a["agent"] for a in assignments if a["agent"] not in _agent_index(data) and a["agent"] != "unassigned"}
    items = sorted(assignments, key=lambda r: (-r["latency"], r["experiment"]))
    waves: list[list[dict[str, Any]]] = []
    for item in items:
        placed = False
        for wave in waves:
            if len(wave) >= max_conc:
                continue
            agent_count = sum(1 for w in wave if w["agent"] == item["agent"])
            if agent_count >= _max_parallel_for(item["agent"], data, implicit):
                continue
            wave.append(item)
            placed = True
            break
        if not placed:
            waves.append([item])
    packed = []
    batch_latency = 0.0
    for wave in waves:
        wave_sorted = sorted(wave, key=lambda r: r["experiment"])
        wave_lat = max((w["latency"] for w in wave_sorted), default=0.0)
        batch_latency += wave_lat
        packed.append(
            {
                "items": [
                    {
                        "experiment": w["experiment"],
                        "agent": w["agent"],
                        "latency": w["latency"],
                    }
                    for w in wave_sorted
                ],
                "wave_latency": wave_lat,
            }
        )
    return {"waves": packed, "batch_latency": batch_latency, "n_waves": len(packed)}


def _batch_constraints_ok(
    data: dict[str, Any],
    selected: list[dict[str, Any]],
    warnings: list[str],
) -> tuple[bool, dict[str, Any]]:
    budget = data["budget"]
    max_batch = budget["max_batch"]
    if max_batch is not None and len(selected) > max_batch:
        return False, {}
    total_cost = sum(e["cost"] for e in selected)
    if budget["max_cost"] is not None and total_cost > budget["max_cost"] + data["options"]["tol"]:
        return False, {}
    for exp in selected:
        if not experiment_feasible(exp, budget):
            return False, {}
    assignments = assign_agents(data, selected, warnings)
    packing = pack_waves(data, assignments)
    if budget["max_latency"] is not None and packing["batch_latency"] > budget["max_latency"] + data["options"]["tol"]:
        return False, packing
    return True, packing


def _lazy_greedy_batch(data: dict[str, Any], warnings: list[str]) -> dict[str, Any]:
    tol = data["options"]["tol"]
    candidates = [e for e in data["experiments"] if experiment_feasible(e, data["budget"])]
    candidates.sort(key=lambda e: e["id"])
    selected: list[dict[str, Any]] = []
    selected_ids: set[str] = set()
    current_eig = 0.0
    trace: list[dict[str, Any]] = []
    # CELF state: experiment id -> (marginal, stamp)
    bounds: dict[str, tuple[float, int]] = {}
    stamp = 0
    for exp in candidates:
        if _joint_outcome_count([exp]) > MAX_JOINT_OUTCOMES:
            continue
        gain = joint_information_gain(data, [exp])
        bounds[exp["id"]] = (gain, stamp)

    stop_reason = "no_positive_marginal"
    while True:
        max_batch = data["budget"]["max_batch"]
        if max_batch is not None and len(selected) >= max_batch:
            stop_reason = "max_batch"
            break
        remaining = [e for e in candidates if e["id"] not in selected_ids]
        if not remaining:
            stop_reason = "no_remaining_feasible"
            break
        # Lazy greedy / CELF: re-evaluate current best upper bound until stable.
        chosen = None
        chosen_gain = None
        while remaining:
            remaining.sort(key=lambda e: (-bounds[e["id"]][0], e["id"]))
            best = remaining[0]
            gain_b, stamp_b = bounds[best["id"]]
            if stamp_b == stamp:
                chosen = best
                chosen_gain = gain_b
                break
            new_gain = joint_information_gain(data, selected + [best]) - current_eig
            bounds[best["id"]] = (new_gain, stamp)
            remaining = [e for e in candidates if e["id"] not in selected_ids]
        if chosen is None or chosen_gain is None:
            stop_reason = "no_remaining_feasible"
            break
        if chosen_gain <= tol:
            stop_reason = "marginal_eig_le_tol"
            break
        trial = selected + [chosen]
        scratch: list[str] = []
        ok, _packing = _batch_constraints_ok(data, trial, scratch)
        if not ok:
            # Permanently skip this candidate under shrinking residual budget.
            selected_ids.add(chosen["id"])
            bounds.pop(chosen["id"], None)
            candidates = [e for e in candidates if e["id"] != chosen["id"]]
            if not candidates:
                stop_reason = "budget_or_latency"
                break
            continue
        selected.append(chosen)
        selected_ids.add(chosen["id"])
        current_eig = current_eig + chosen_gain
        stamp += 1
        trace.append(
            {
                "step": len(selected),
                "experiment": chosen["id"],
                "marginal_eig": chosen_gain,
                "joint_eig": current_eig,
                "cost": chosen["cost"],
                "latency": chosen["latency"],
            }
        )
    else:
        stop_reason = "completed"

    # Recompute joint EIG from the selected set for numerical stability.
    if selected:
        current_eig = joint_information_gain(data, selected)
    scratch_warn: list[str] = []
    _ok, packing = _batch_constraints_ok(data, selected, scratch_warn)
    total_cost = sum(e["cost"] for e in selected)
    stop = True
    advice = "Stop probing: remaining experiments have marginal EIG <= tol or violate the budget."
    if stop_reason == "marginal_eig_le_tol":
        advice = "Stop probing: best remaining marginal EIG is <= tol."
    elif stop_reason == "max_batch":
        advice = "Stop probing: max_batch reached."
    elif stop_reason == "budget_or_latency":
        advice = "Stop probing: remaining experiments violate cost, latency, or concurrency limits."
    elif stop_reason == "no_remaining_feasible":
        advice = "Stop probing: no remaining feasible experiments."
    elif stop_reason == "no_positive_marginal":
        advice = "Stop probing: no experiment has marginal EIG above tol."
    return {
        "method": "lazy_greedy",
        "selected": [e["id"] for e in selected],
        "selected_sorted": sorted(e["id"] for e in selected),
        "joint_eig": current_eig if selected else 0.0,
        "total_cost": total_cost,
        "batch_latency": packing.get("batch_latency", 0.0) if packing else 0.0,
        "trace": trace,
        "stop": stop,
        "stop_reason": stop_reason,
        "advice": advice,
        "n_selected": len(selected),
    }


def _best_singleton_batch(data: dict[str, Any]) -> dict[str, Any] | None:
    best = None
    best_eig = None
    for exp in data["experiments"]:
        if not experiment_feasible(exp, data["budget"]):
            continue
        scratch: list[str] = []
        ok, packing = _batch_constraints_ok(data, [exp], scratch)
        if not ok:
            continue
        eig = joint_information_gain(data, [exp])
        if (
            best is None
            or eig > best_eig
            or (eig == best_eig and exp["id"] < best["id"])
        ):
            best = exp
            best_eig = eig
            best_packing = packing
    if best is None or best_eig is None:
        return None
    return {
        "method": "best_singleton",
        "selected": [best["id"]],
        "selected_sorted": [best["id"]],
        "joint_eig": best_eig,
        "total_cost": best["cost"],
        "batch_latency": best_packing.get("batch_latency", 0.0),
        "trace": [
            {
                "step": 1,
                "experiment": best["id"],
                "marginal_eig": best_eig,
                "joint_eig": best_eig,
                "cost": best["cost"],
                "latency": best["latency"],
            }
        ]
        if best_eig > data["options"]["tol"]
        else [],
        "stop": True,
        "stop_reason": "best_singleton",
        "advice": "Stop probing: best singleton selected under the cost budget.",
        "n_selected": 1 if best_eig > data["options"]["tol"] else 0,
    }


def select_experiment_batch(data: dict[str, Any], warnings: list[str]) -> dict[str, Any]:
    greedy = _lazy_greedy_batch(data, warnings)
    chosen = greedy
    singleton = None
    if data["budget"]["max_cost"] is not None:
        singleton = _best_singleton_batch(data)
        if singleton is not None and singleton["joint_eig"] > greedy["joint_eig"] + data["options"]["tol"]:
            chosen = singleton
        elif singleton is not None and not greedy["selected"] and singleton["joint_eig"] > data["options"]["tol"]:
            chosen = singleton
    chosen = dict(chosen)
    chosen["greedy_joint_eig"] = greedy["joint_eig"]
    chosen["best_singleton_joint_eig"] = None if singleton is None else singleton["joint_eig"]
    chosen["best_singleton_id"] = None if singleton is None else singleton["selected"][0]
    return chosen


def mat_zeros(n: int) -> list[list[float]]:
    return [[0.0] * n for _ in range(n)]


def mat_copy(a: list[list[float]]) -> list[list[float]]:
    return [row[:] for row in a]


def outer_add(matrix: list[list[float]], row: list[float], weight: float) -> None:
    n = len(row)
    for i in range(n):
        wi = weight * row[i]
        for j in range(n):
            matrix[i][j] += wi * row[j]


def information_matrix(candidates_by_id: dict[str, dict[str, Any]], counts: dict[str, int], dim: int) -> list[list[float]]:
    matrix = mat_zeros(dim)
    for cid, n in counts.items():
        if n <= 0:
            continue
        outer_add(matrix, candidates_by_id[cid]["row"], float(n))
    return matrix


def mat_det(matrix: list[list[float]], tol: float) -> float:
    n = len(matrix)
    if n == 0:
        return 1.0
    m = mat_copy(matrix)
    det = 1.0
    sign = 1.0
    for i in range(n):
        pivot = i
        max_abs = abs(m[i][i])
        for r in range(i + 1, n):
            val = abs(m[r][i])
            if val > max_abs:
                max_abs = val
                pivot = r
        if max_abs <= tol:
            return 0.0
        if pivot != i:
            m[i], m[pivot] = m[pivot], m[i]
            sign = -sign
        piv = m[i][i]
        det *= piv
        for r in range(i + 1, n):
            factor = m[r][i] / piv
            m[r][i] = 0.0
            for c in range(i + 1, n):
                m[r][c] -= factor * m[i][c]
    result = sign * det
    if abs(result) <= tol:
        return 0.0
    return result


def mat_inv(matrix: list[list[float]], tol: float) -> list[list[float]] | None:
    n = len(matrix)
    aug = [matrix[i][:] + [1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for i in range(n):
        pivot = i
        max_abs = abs(aug[i][i])
        for r in range(i + 1, n):
            val = abs(aug[r][i])
            if val > max_abs:
                max_abs = val
                pivot = r
        if max_abs <= tol:
            return None
        if pivot != i:
            aug[i], aug[pivot] = aug[pivot], aug[i]
        piv = aug[i][i]
        for c in range(2 * n):
            aug[i][c] /= piv
        for r in range(n):
            if r == i:
                continue
            factor = aug[r][i]
            if factor == 0.0:
                continue
            for c in range(2 * n):
                aug[r][c] -= factor * aug[i][c]
    return [row[n:] for row in aug]


def mat_trace(matrix: list[list[float]]) -> float:
    return sum(matrix[i][i] for i in range(len(matrix)))


def _positive_eigen_proxy(matrix: list[list[float]], tol: float) -> float:
    """Product of diagonal pivots from Gaussian elimination; 0 if rank-deficient."""
    n = len(matrix)
    m = mat_copy(matrix)
    prod = 1.0
    rank = 0
    for i in range(n):
        pivot = i
        max_abs = abs(m[i][i])
        for r in range(i + 1, n):
            val = abs(m[r][i])
            if val > max_abs:
                max_abs = val
                pivot = r
        # Also search remaining columns for a usable pivot via row swaps only already done;
        # if this column is ~0, try later columns by scanning the submatrix max.
        if max_abs <= tol:
            found = False
            best = (0.0, i, i)
            for r in range(i, n):
                for c in range(i, n):
                    val = abs(m[r][c])
                    if val > best[0]:
                        best = (val, r, c)
            if best[0] <= tol:
                break
            _val, r, c = best
            if r != i:
                m[i], m[r] = m[r], m[i]
            if c != i:
                for rr in range(n):
                    m[rr][i], m[rr][c] = m[rr][c], m[rr][i]
            max_abs = abs(m[i][i])
            if max_abs <= tol:
                break
            found = True
            if not found:
                break
        piv = m[i][i]
        prod *= abs(piv)
        rank += 1
        for r in range(i + 1, n):
            factor = m[r][i] / piv
            for c in range(i, n):
                m[r][c] -= factor * m[i][c]
    if rank == 0:
        return 0.0
    return prod


def design_metrics(matrix: list[list[float]], criterion: str, tol: float) -> dict[str, Any]:
    det = mat_det(matrix, tol)
    inv = mat_inv(matrix, tol)
    singular = inv is None or det == 0.0
    trace_inv = None if inv is None else mat_trace(inv)
    infeasible = False
    if criterion == "A" and singular:
        infeasible = True
    return {
        "det": 0.0 if singular else det,
        "trace_inv": trace_inv,
        "singular": singular,
        "infeasible": infeasible,
        "information_matrix": matrix,
    }


def _better_design(
    criterion: str,
    cand_metrics: dict[str, Any],
    best_metrics: dict[str, Any] | None,
    cand_key: tuple,
    best_key: tuple | None,
    tol: float,
) -> bool:
    if best_metrics is None:
        return True
    if criterion == "D":
        a = cand_metrics["det"]
        b = best_metrics["det"]
        if a > b + tol:
            return True
        if abs(a - b) <= tol and (best_key is None or cand_key < best_key):
            return True
        return False
    # A-optimal: feasible beats infeasible; then smaller trace_inv.
    if cand_metrics["infeasible"] and not best_metrics["infeasible"]:
        return False
    if (not cand_metrics["infeasible"]) and best_metrics["infeasible"]:
        return True
    if cand_metrics["infeasible"] and best_metrics["infeasible"]:
        return best_key is None or cand_key < best_key
    a = cand_metrics["trace_inv"]
    b = best_metrics["trace_inv"]
    if a < b - tol:
        return True
    if abs(a - b) <= tol and (best_key is None or cand_key < best_key):
        return True
    return False


def _counts_from_ids(ids: list[str]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for cid in ids:
        counts[cid] = counts.get(cid, 0) + 1
    return counts


def _multiset_count(n: int, size: int, allow_replicates: bool) -> int:
    if n <= 0 or size < 0:
        return 0
    if allow_replicates:
        return math.comb(n + size - 1, size)
    if size > n:
        return 0
    return math.comb(n, size)


def _iter_designs(candidate_ids: list[str], size: int, allow_replicates: bool):
    if allow_replicates:
        return itertools.combinations_with_replacement(candidate_ids, size)
    return itertools.combinations(candidate_ids, size)


def _greedy_initial_design(
    data_design: dict[str, Any], tol: float
) -> list[str]:
    candidates = data_design["candidates"]
    by_id = {c["id"]: c for c in candidates}
    ids = [c["id"] for c in candidates]
    dim = len(candidates[0]["row"])
    size = data_design["size"]
    allow = data_design["allow_replicates"]
    criterion = data_design["criterion"]
    chosen: list[str] = []
    counts: dict[str, int] = {cid: 0 for cid in ids}
    for _ in range(size):
        best_id = None
        best_metrics = None
        best_key = None
        for cid in ids:
            if not allow and counts[cid] >= 1:
                continue
            trial_counts = dict(counts)
            trial_counts[cid] += 1
            matrix = information_matrix(by_id, trial_counts, dim)
            metrics = design_metrics(matrix, criterion, tol)
            # While rank-deficient, prefer higher pseudo-volume for D and higher rank for A.
            if metrics["singular"]:
                proxy = _positive_eigen_proxy(matrix, tol)
                metrics = dict(metrics)
                if criterion == "D":
                    metrics["det"] = proxy
                else:
                    metrics["infeasible"] = False
                    metrics["trace_inv"] = -proxy
            key = (cid,)
            if _better_design(criterion, metrics, best_metrics, key, best_key, tol):
                best_id = cid
                best_metrics = metrics
                best_key = key
        if best_id is None:
            break
        chosen.append(best_id)
        counts[best_id] += 1
    return chosen


def _fedorov_exchange(
    data_design: dict[str, Any], chosen: list[str], tol: float
) -> list[str]:
    candidates = data_design["candidates"]
    by_id = {c["id"]: c for c in candidates}
    ids = [c["id"] for c in candidates]
    dim = len(candidates[0]["row"])
    allow = data_design["allow_replicates"]
    criterion = data_design["criterion"]
    design = list(chosen)
    for _pass in range(FEDOROV_MAX_PASSES):
        counts = _counts_from_ids(design)
        current_metrics = design_metrics(information_matrix(by_id, counts, dim), criterion, tol)
        best_improve = None
        # Evaluate exchanges in deterministic slot/candidate order.
        slot_order = sorted(range(len(design)), key=lambda i: (design[i], i))
        for slot in slot_order:
            current_id = design[slot]
            for cid in ids:
                if cid == current_id:
                    continue
                if not allow and counts.get(cid, 0) >= 1:
                    continue
                trial = list(design)
                trial[slot] = cid
                trial_counts = _counts_from_ids(trial)
                metrics = design_metrics(information_matrix(by_id, trial_counts, dim), criterion, tol)
                key = (slot, cid, tuple(sorted(trial)))
                improved = False
                if criterion == "D":
                    delta = metrics["det"] - current_metrics["det"]
                    if delta > tol:
                        improved = True
                        score = delta
                    else:
                        score = delta
                else:
                    if current_metrics["infeasible"] and not metrics["infeasible"]:
                        improved = True
                        score = math.inf
                    elif metrics["infeasible"]:
                        score = -math.inf
                    else:
                        delta = current_metrics["trace_inv"] - metrics["trace_inv"]
                        score = delta
                        if delta > tol:
                            improved = True
                if not improved:
                    continue
                if best_improve is None or score > best_improve[0] + tol or (
                    abs(score - best_improve[0]) <= tol and key < best_improve[1]
                ):
                    best_improve = (score, key, trial)
        if best_improve is None:
            break
        design = best_improve[2]
    design.sort()
    return design


def select_optimal_design(data: dict[str, Any]) -> dict[str, Any]:
    design = data["design"]
    if design is None:
        return {
            "criterion": None,
            "method": None,
            "selected": [],
            "counts": {},
            "det": None,
            "trace_inv": None,
            "infeasible": True,
            "singular": True,
            "information_matrix": [],
            "multiset_count": 0,
        }
    tol = data["options"]["tol"]
    candidates = design["candidates"]
    by_id = {c["id"]: c for c in candidates}
    ids = [c["id"] for c in candidates]
    dim = len(candidates[0]["row"]) if candidates else 0
    size = design["size"]
    allow = design["allow_replicates"]
    criterion = design["criterion"]
    n_multi = _multiset_count(len(ids), size, allow)
    cap = data["options"]["exact_design_cap"]
    method = "exact" if n_multi <= cap else "greedy_exchange"
    best_ids: list[str] | None = None
    best_metrics = None
    best_key = None
    if method == "exact":
        for combo in _iter_designs(ids, size, allow):
            combo_ids = list(combo)
            counts = _counts_from_ids(combo_ids)
            matrix = information_matrix(by_id, counts, dim)
            metrics = design_metrics(matrix, criterion, tol)
            key = tuple(combo_ids)
            if _better_design(criterion, metrics, best_metrics, key, best_key, tol):
                best_ids = combo_ids
                best_metrics = metrics
                best_key = key
    else:
        greedy = _greedy_initial_design(design, tol)
        best_ids = _fedorov_exchange(design, greedy, tol)
        counts = _counts_from_ids(best_ids)
        best_metrics = design_metrics(information_matrix(by_id, counts, dim), criterion, tol)
    if best_ids is None or best_metrics is None:
        return {
            "criterion": criterion,
            "method": method,
            "selected": [],
            "counts": {},
            "det": 0.0,
            "trace_inv": None,
            "infeasible": True,
            "singular": True,
            "information_matrix": mat_zeros(dim),
            "multiset_count": n_multi,
        }
    counts = _counts_from_ids(best_ids)
    selected = [{"id": cid, "count": counts[cid]} for cid in sorted(counts) if counts[cid] > 0]
    return {
        "criterion": criterion,
        "method": method,
        "selected": selected,
        "counts": {cid: counts[cid] for cid in sorted(counts) if counts[cid] > 0},
        "points": list(best_ids),
        "det": best_metrics["det"],
        "trace_inv": best_metrics["trace_inv"],
        "infeasible": best_metrics["infeasible"] if criterion == "A" else False,
        "singular": best_metrics["singular"],
        "information_matrix": best_metrics["information_matrix"],
        "multiset_count": n_multi,
        "size": size,
        "allow_replicates": allow,
    }


def submit_hypotheses_and_experiments(data: dict[str, Any]) -> dict[str, Any]:
    return {
        "hypotheses": data["hypotheses"],
        "actions": data["actions"],
        "experiments": data["experiments"],
        "agents": data["agents"],
        "n_hypotheses": len(data["hypotheses"]),
        "n_actions": len(data["actions"]),
        "n_experiments": len(data["experiments"]),
        "n_agents": len(data["agents"]),
        "normalized_priors": {h["id"]: h["prior"] for h in data["hypotheses"]},
    }


def allocate_experiments_to_agents(
    data: dict[str, Any], selected_ids: list[str], warnings: list[str]
) -> dict[str, Any]:
    by_id = {e["id"]: e for e in data["experiments"]}
    selected = [by_id[i] for i in selected_ids if i in by_id]
    assignments = assign_agents(data, selected, warnings)
    packing = pack_waves(data, assignments)
    return {
        "assignments": assignments,
        "waves": packing["waves"],
        "batch_latency": packing["batch_latency"],
        "n_waves": packing["n_waves"],
        "n_assigned": len(assignments),
    }


def explain_recommendation(
    data: dict[str, Any],
    baseline: dict[str, Any] | None,
    ranking: dict[str, Any] | None,
    batch: dict[str, Any] | None,
    design: dict[str, Any] | None,
    allocation: dict[str, Any] | None,
) -> dict[str, Any]:
    lines: list[str] = []
    if baseline is not None:
        lines.append(
            f"Baseline action {baseline['baseline_action']} has value {baseline['v0']:.12g}; EVPI is {baseline['evpi']:.12g}."
        )
        if baseline["evpi"] <= data["options"]["tol"]:
            lines.append("EVPI is within tol of 0, so perfect information would not change the decision value.")
    if ranking is not None:
        rec = ranking["recommended"]
        if rec is None:
            lines.append("No feasible experiment is recommended.")
        else:
            top = next(r for r in ranking["ranking"] if r["id"] == rec)
            lines.append(
                f"Recommended experiment {rec} has net_evsi {top['net_evsi']:.12g} and EIG {top['eig']:.12g}."
            )
        infeasible = [r["id"] for r in ranking["ranking"] if not r["feasible"]]
        if infeasible:
            lines.append("Infeasible experiments were excluded from recommendation: " + ", ".join(infeasible) + ".")
    if batch is not None:
        if batch["selected"]:
            lines.append(
                f"Batch method {batch['method']} selected {', '.join(batch['selected'])} with joint EIG {batch['joint_eig']:.12g}."
            )
        else:
            lines.append("Batch selection returned an empty set.")
        lines.append(batch["advice"])
    if allocation is not None:
        lines.append(
            f"Wave packing produced {allocation['n_waves']} wave(s) with batch latency {allocation['batch_latency']:.12g}."
        )
    if design is not None and design.get("criterion"):
        if design.get("infeasible"):
            lines.append(f"{design['criterion']}-optimal design is infeasible because the information matrix is singular.")
        else:
            lines.append(
                f"{design['criterion']}-optimal design used method {design['method']} with det {design['det']}."
            )
    return {
        "summary": lines,
        "recommended_experiment": None if ranking is None else ranking["recommended"],
        "baseline_action": None if baseline is None else baseline["baseline_action"],
        "evpi": None if baseline is None else baseline["evpi"],
        "batch_method": None if batch is None else batch["method"],
        "stop_reason": None if batch is None else batch["stop_reason"],
    }


def applicable_operations(data: dict[str, Any]) -> list[str]:
    ops = ["submit_hypotheses_and_experiments", "compute_evpi"]
    if data["experiments"]:
        ops.extend(
            [
                "score_experiment_evsi",
                "score_information_gain",
                "rank_next_experiments",
                "select_experiment_batch",
                "allocate_experiments_to_agents",
            ]
        )
    if data["design"] is not None:
        ops.append("select_optimal_design")
    ops.append("explain_recommendation")
    return [op for op in ALL_OPERATIONS if op in ops]


def run_experiment_plan_step(payload: Any) -> dict[str, Any]:
    digits = 12
    try:
        if isinstance(payload, dict) and isinstance(payload.get("options"), dict):
            raw_digits = payload["options"].get("float_digits")
            if _is_int(raw_digits) and 0 <= raw_digits <= 15:
                digits = raw_digits
        data = validate_and_normalize(payload)
    except InvalidInput as exc:
        return invalid_result(exc.errors, digits)

    digits = data["options"]["float_digits"]
    warnings = list(data["warnings"])
    requested = data["operations"]
    if requested is None:
        operations = applicable_operations(data)
    else:
        operations = [op for op in ALL_OPERATIONS if op in requested]

    needed = set(operations)
    if "explain_recommendation" in needed:
        needed.update(
            {
                "compute_evpi",
                "score_experiment_evsi",
                "score_information_gain",
                "rank_next_experiments",
                "select_experiment_batch",
                "allocate_experiments_to_agents",
            }
        )
        if data["design"] is not None:
            needed.add("select_optimal_design")
    if "allocate_experiments_to_agents" in needed:
        needed.add("select_experiment_batch")
    if "rank_next_experiments" in needed:
        needed.add("score_experiment_evsi")
        needed.add("score_information_gain")
    if "score_experiment_evsi" in needed or "select_experiment_batch" in needed:
        needed.add("compute_evpi")
    if "select_optimal_design" in needed and data["design"] is None:
        return invalid_result(["select_optimal_design requires design"], digits)

    modules: dict[str, Any] = {}
    baseline = None
    evsi_rows: list[dict[str, Any]] = []
    eig_rows: list[dict[str, Any]] = []
    ranking = None
    batch = None
    design_result = None
    allocation = None

    if "submit_hypotheses_and_experiments" in needed:
        modules["submit_hypotheses_and_experiments"] = submit_hypotheses_and_experiments(data)
    if "compute_evpi" in needed:
        baseline = compute_baseline_and_evpi(data)
        modules["compute_evpi"] = baseline
    if "score_experiment_evsi" in needed:
        if baseline is None:
            baseline = compute_baseline_and_evpi(data)
        evsi_rows = [score_evsi_for_experiment(data, exp, baseline) for exp in data["experiments"]]
        modules["score_experiment_evsi"] = {"experiments": evsi_rows, "evpi": baseline["evpi"], "v0": baseline["v0"]}
    if "score_information_gain" in needed:
        eig_rows = [score_eig_for_experiment(data, exp) for exp in data["experiments"]]
        modules["score_information_gain"] = {
            "experiments": eig_rows,
            "log_base": data["options"]["eig_log_base"],
        }
    if "rank_next_experiments" in needed:
        if not evsi_rows:
            if baseline is None:
                baseline = compute_baseline_and_evpi(data)
            evsi_rows = [score_evsi_for_experiment(data, exp, baseline) for exp in data["experiments"]]
        if not eig_rows:
            eig_rows = [score_eig_for_experiment(data, exp) for exp in data["experiments"]]
        ranking = rank_experiments(data, evsi_rows, eig_rows)
        modules["rank_next_experiments"] = ranking
    if "select_experiment_batch" in needed:
        batch = select_experiment_batch(data, warnings)
        modules["select_experiment_batch"] = batch
    if "select_optimal_design" in needed:
        design_result = select_optimal_design(data)
        modules["select_optimal_design"] = design_result
    if "allocate_experiments_to_agents" in needed:
        if batch is None:
            batch = select_experiment_batch(data, warnings)
        allocation = allocate_experiments_to_agents(data, batch["selected"], warnings)
        modules["allocate_experiments_to_agents"] = allocation
    if "explain_recommendation" in needed:
        if baseline is None:
            baseline = compute_baseline_and_evpi(data)
        if ranking is None and data["experiments"]:
            if not evsi_rows:
                evsi_rows = [score_evsi_for_experiment(data, exp, baseline) for exp in data["experiments"]]
            if not eig_rows:
                eig_rows = [score_eig_for_experiment(data, exp) for exp in data["experiments"]]
            ranking = rank_experiments(data, evsi_rows, eig_rows)
        if batch is None and data["experiments"]:
            batch = select_experiment_batch(data, warnings)
        if allocation is None and batch is not None:
            allocation = allocate_experiments_to_agents(data, batch["selected"], warnings)
        if design_result is None and data["design"] is not None:
            design_result = select_optimal_design(data)
        modules["explain_recommendation"] = explain_recommendation(
            data, baseline, ranking, batch, design_result, allocation
        )

    uniq_warnings = sorted(set(warnings))
    result: dict[str, Any] = {
        "status": "ok",
        "engine_version": ENGINE_VERSION,
        "mode": "experiment-plan",
        "operations_run": operations,
        "modules": {op: modules[op] for op in operations if op in modules},
        "warnings": uniq_warnings,
        "normalized_priors": {h["id"]: h["prior"] for h in data["hypotheses"]},
    }
    if baseline is not None and "compute_evpi" in operations:
        result["v0"] = baseline["v0"]
        result["baseline_action"] = baseline["baseline_action"]
        result["evpi"] = baseline["evpi"]
    if ranking is not None and "rank_next_experiments" in operations:
        result["recommended"] = ranking["recommended"]
        result["ranking"] = ranking["order"]
    if batch is not None and "select_experiment_batch" in operations:
        result["batch"] = {
            "method": batch["method"],
            "selected": batch["selected"],
            "joint_eig": batch["joint_eig"],
            "stop_reason": batch["stop_reason"],
        }
    if design_result is not None and "select_optimal_design" in operations:
        result["design"] = {
            "criterion": design_result["criterion"],
            "method": design_result["method"],
            "counts": design_result["counts"],
            "det": design_result["det"],
            "trace_inv": design_result["trace_inv"],
            "infeasible": design_result["infeasible"],
        }
    if allocation is not None and "allocate_experiments_to_agents" in operations:
        result["batch_latency"] = allocation["batch_latency"]
    return attach_hash(result, digits)


def load_payload(path: str | None) -> Any:
    if path:
        with open(path, "r", encoding="utf-8") as handle:
            text = handle.read()
    else:
        text = sys.stdin.read()
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise InvalidInput([f"invalid JSON: {exc.msg}"]) from exc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="VOI experimental design runtime")
    parser.add_argument("--input", "-i", help="Path to input JSON (default: stdin)")
    args = parser.parse_args(argv)
    digits = 12
    try:
        payload = load_payload(args.input)
        if isinstance(payload, dict) and isinstance(payload.get("options"), dict):
            raw_digits = payload["options"].get("float_digits")
            if _is_int(raw_digits) and 0 <= raw_digits <= 15:
                digits = raw_digits
        result = run_experiment_plan_step(payload)
    except InvalidInput as exc:
        result = invalid_result(exc.errors, digits)
    sys.stdout.write(canonical_dumps(result) + "\n")
    if result.get("status") == "ok":
        return 0
    return 2

MCP_SERVER_NAME = "voi"
MCP_SERVER_VERSION = "0.1.0"
MCP_PROTOCOL_VERSION = "2024-11-05"

TOOL_DESCRIPTIONS = {
    "submit_hypotheses_and_experiments": "Proposer: validate and echo hypotheses, actions, experiments, and agents.",
    "compute_evpi": "Synthesizer: baseline decision value V0 and expected value of perfect information.",
    "score_experiment_evsi": "Scout: expected value of sample information for each experiment.",
    "score_information_gain": "Scout: expected information gain and expected KL for each experiment.",
    "rank_next_experiments": "Planner: rank experiments by net EVSI, then EIG, then id.",
    "select_experiment_batch": "Planner: lazy-greedy / CELF batch selection under budget and latency.",
    "select_optimal_design": "Designer: D-optimal or A-optimal experimental design.",
    "allocate_experiments_to_agents": "Coordinator: deterministic agent assignment and wave packing.",
    "explain_recommendation": "Critic: deterministic explanation of the recommendation.",
    "experiment_plan_step": "Stateless batch caller: run the requested VOI operations end to end.",
}

TOOL_OPERATIONS = {
    "submit_hypotheses_and_experiments": ["submit_hypotheses_and_experiments"],
    "compute_evpi": ["compute_evpi"],
    "score_experiment_evsi": ["score_experiment_evsi"],
    "score_information_gain": ["score_information_gain"],
    "rank_next_experiments": ["rank_next_experiments"],
    "select_experiment_batch": ["select_experiment_batch"],
    "select_optimal_design": ["select_optimal_design"],
    "allocate_experiments_to_agents": ["allocate_experiments_to_agents"],
    "explain_recommendation": ["explain_recommendation"],
    "experiment_plan_step": None,
}

INPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "mode": {"type": "string"},
        "hypotheses": {"type": "array"},
        "actions": {"type": "array"},
        "experiments": {"type": "array"},
        "design": {"type": "object"},
        "agents": {"type": "array"},
        "budget": {"type": "object"},
        "operations": {"type": "array"},
        "options": {"type": "object"},
        "input": {"type": "object"},
    },
}


def _tool_list() -> list[dict[str, Any]]:
    tools = []
    for name in (
        "submit_hypotheses_and_experiments",
        "compute_evpi",
        "score_experiment_evsi",
        "score_information_gain",
        "rank_next_experiments",
        "select_experiment_batch",
        "select_optimal_design",
        "allocate_experiments_to_agents",
        "explain_recommendation",
        "experiment_plan_step",
    ):
        tools.append(
            {
                "name": name,
                "description": TOOL_DESCRIPTIONS[name],
                "inputSchema": INPUT_SCHEMA,
            }
        )
    return tools


def _extract_payload(arguments: Any) -> Any:
    if isinstance(arguments, dict) and "input" in arguments and isinstance(arguments["input"], dict):
        payload = dict(arguments["input"])
        for key, value in arguments.items():
            if key != "input" and key not in payload:
                payload[key] = value
        return payload
    return arguments


def _call_tool(name: str, arguments: Any) -> dict[str, Any]:
    if name not in TOOL_OPERATIONS:
        return invalid_result([f"unknown tool: {name}"])
    payload = _extract_payload(arguments if arguments is not None else {})
    if not isinstance(payload, dict):
        return invalid_result(["tool arguments must be an object"])
    payload = dict(payload)
    forced = TOOL_OPERATIONS[name]
    if forced is not None:
        payload["operations"] = list(forced)
    return run_experiment_plan_step(payload)


def _rpc_result(req_id: Any, result: Any) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _rpc_error(req_id: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}


def handle_rpc(message: dict[str, Any]) -> dict[str, Any] | None:
    if not isinstance(message, dict):
        return _rpc_error(None, -32600, "invalid request")
    method = message.get("method")
    req_id = message.get("id", None)
    is_notification = "id" not in message
    params = message.get("params") or {}

    if method == "initialize":
        return _rpc_result(
            req_id,
            {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": MCP_SERVER_NAME, "version": MCP_SERVER_VERSION},
            },
        )
    if method == "notifications/initialized":
        return None
    if method == "ping":
        if is_notification:
            return None
        return _rpc_result(req_id, {})
    if method == "tools/list":
        return _rpc_result(req_id, {"tools": _tool_list()})
    if method == "tools/call":
        if not isinstance(params, dict):
            return _rpc_error(req_id, -32602, "params must be an object")
        name = params.get("name")
        arguments = params.get("arguments") or {}
        if not isinstance(name, str):
            return _rpc_error(req_id, -32602, "tool name must be a string")
        result = _call_tool(name, arguments)
        text = canonical_dumps(result)
        is_error = result.get("status") != "ok"
        return _rpc_result(
            req_id,
            {
                "content": [{"type": "text", "text": text}],
                "isError": is_error,
                "structuredContent": result,
            },
        )
    if is_notification:
        return None
    return _rpc_error(req_id, -32601, f"method not found: {method}")


def _read_message(stdin: Any) -> dict[str, Any] | None:
    header_line = stdin.readline()
    if header_line == b"" or header_line == "":
        return None
    if isinstance(header_line, bytes):
        header_text = header_line.decode("utf-8")
    else:
        header_text = header_line
    if header_text.lower().startswith("content-length:"):
        length = int(header_text.split(":", 1)[1].strip())
        while True:
            line = stdin.readline()
            if line in (b"\r\n", b"\n", b"", "\r\n", "\n", ""):
                break
        body = stdin.read(length)
        if body == b"" or body == "":
            return None
        if isinstance(body, bytes):
            body = body.decode("utf-8")
        return json.loads(body)
    stripped = header_text.strip()
    if not stripped:
        return _read_message(stdin)
    return json.loads(stripped)


def _write_message(stdout: Any, message: dict[str, Any]) -> None:
    body = canonical_dumps(message).encode("utf-8")
    header = f"Content-Length: {len(body)}\r\n\r\n".encode("ascii")
    stdout.write(header + body)
    stdout.flush()


def mcp_main() -> int:
    stdin = sys.stdin.buffer
    stdout = sys.stdout.buffer
    while True:
        try:
            message = _read_message(stdin)
        except json.JSONDecodeError:
            _write_message(stdout, _rpc_error(None, -32700, "parse error"))
            continue
        if message is None:
            return 0
        response = handle_rpc(message)
        if response is not None:
            _write_message(stdout, response)


if __name__ == "__main__":
    raise SystemExit(mcp_main())
