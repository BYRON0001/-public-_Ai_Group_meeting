from __future__ import annotations

from typing import Any

AGENT_STATUSES = {"IDLE", "RUNNING", "WAITING", "BLOCKED", "DONE", "FAILED"}
ACTION_TYPES = {
    "SPAWN_AGENT",
    "SEND_MESSAGE",
    "BLOCK_AGENT",
    "RESOURCE_SYNC",
    "RECALL_AGENT",
    "MERGE_RESULTS",
    "TERMINATE_AGENT",
    "NO_OP",
}
DEPENDENCY_STATUSES = {"WAITING_FOR", "RESOLVED", "BLOCKED", "CANCELLED"}


def _is_int(x: Any) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def _validate_step_mode_output_schema(obj: dict[str, Any]) -> tuple[bool, list[str]]:
    errors: list[str] = []
    required_top = ["total_steps", "step_outputs"]
    for k in required_top:
        if k not in obj:
            errors.append(f"missing top-level field: {k}")

    if errors:
        return False, errors

    if not _is_int(obj["total_steps"]):
        errors.append("total_steps must be int")
    elif obj["total_steps"] < 0:
        errors.append("total_steps must be >= 0")

    step_outputs = obj.get("step_outputs")
    if not isinstance(step_outputs, list):
        errors.append("step_outputs must be list")
        return False, errors

    total_steps = obj.get("total_steps")
    if _is_int(total_steps) and len(step_outputs) != total_steps:
        errors.append("len(step_outputs) must equal total_steps")

    for i, step_out in enumerate(step_outputs):
        prefix = f"step_outputs[{i}]"
        if not isinstance(step_out, dict):
            errors.append(f"{prefix} must be object")
            continue
        if not _is_int(step_out.get("step")):
            errors.append(f"{prefix}.step must be int")
        if not isinstance(step_out.get("need_interaction"), bool):
            errors.append(f"{prefix}.need_interaction must be boolean")
        if not isinstance(step_out.get("why"), str):
            errors.append(f"{prefix}.why must be string")

        pairs = step_out.get("interaction_pairs")
        if not isinstance(pairs, list):
            errors.append(f"{prefix}.interaction_pairs must be list")
            continue
        for j, pair in enumerate(pairs):
            pair_prefix = f"{prefix}.interaction_pairs[{j}]"
            if not isinstance(pair, dict):
                errors.append(f"{pair_prefix} must be object")
                continue
            if not isinstance(pair.get("from_agent"), str):
                errors.append(f"{pair_prefix}.from_agent must be string")
            if not isinstance(pair.get("to_agent"), str):
                errors.append(f"{pair_prefix}.to_agent must be string")
            if not isinstance(pair.get("why"), str):
                errors.append(f"{pair_prefix}.why must be string")

    return len(errors) == 0, errors


def _validate_legacy_output_schema(obj: dict[str, Any]) -> tuple[bool, list[str]]:
    errors: list[str] = []
    required_top = [
        "snapshot_seq",
        "reasoning",
        "agent_states",
        "intervention",
        "directives",
        "dependency_graph_update",
    ]
    for k in required_top:
        if k not in obj:
            errors.append(f"missing top-level field: {k}")

    if errors:
        return False, errors

    if not _is_int(obj["snapshot_seq"]):
        errors.append("snapshot_seq must be int")
    if not isinstance(obj["reasoning"], str):
        errors.append("reasoning must be string")
    if not isinstance(obj["agent_states"], list):
        errors.append("agent_states must be list")
    if not isinstance(obj["directives"], list):
        errors.append("directives must be list")
    if not isinstance(obj["dependency_graph_update"], list):
        errors.append("dependency_graph_update must be list")

    intervention = obj.get("intervention")
    if not isinstance(intervention, dict):
        errors.append("intervention must be object")
    else:
        if not isinstance(intervention.get("decision"), bool):
            errors.append("intervention.decision must be boolean")
        action_type = intervention.get("action_type")
        if action_type is not None and action_type not in ACTION_TYPES:
            errors.append(
                "intervention.action_type must be null or one of enum ACTION_TYPES"
            )
        rationale = intervention.get("rationale")
        if rationale is not None and not isinstance(rationale, str):
            errors.append("intervention.rationale must be string or null")

    for i, st in enumerate(obj.get("agent_states", [])):
        prefix = f"agent_states[{i}]"
        if not isinstance(st, dict):
            errors.append(f"{prefix} must be object")
            continue
        if not isinstance(st.get("agent_name"), str):
            errors.append(f"{prefix}.agent_name must be string")
        if st.get("status") not in AGENT_STATUSES:
            errors.append(f"{prefix}.status must be one of {sorted(AGENT_STATUSES)}")
        current_task = st.get("current_task")
        if current_task is not None and not isinstance(current_task, str):
            errors.append(f"{prefix}.current_task must be string or null")
        pending_dependency = st.get("pending_dependency")
        if pending_dependency is not None and not isinstance(pending_dependency, str):
            errors.append(f"{prefix}.pending_dependency must be string or null")

    for i, d in enumerate(obj.get("directives", [])):
        prefix = f"directives[{i}]"
        if not isinstance(d, dict):
            errors.append(f"{prefix} must be object")
            continue
        if not isinstance(d.get("target_agent"), str):
            errors.append(f"{prefix}.target_agent must be string")
        if not isinstance(d.get("instruction"), str):
            errors.append(f"{prefix}.instruction must be string")
        expected_output = d.get("expected_output")
        if expected_output is not None and not isinstance(expected_output, str):
            errors.append(f"{prefix}.expected_output must be string or null")
        deadline = d.get("deadline_seq")
        if deadline is not None and not _is_int(deadline):
            errors.append(f"{prefix}.deadline_seq must be int or null")

    for i, dep in enumerate(obj.get("dependency_graph_update", [])):
        prefix = f"dependency_graph_update[{i}]"
        if not isinstance(dep, dict):
            errors.append(f"{prefix} must be object")
            continue
        if not isinstance(dep.get("from_agent"), str):
            errors.append(f"{prefix}.from_agent must be string")
        if not isinstance(dep.get("to_agent"), str):
            errors.append(f"{prefix}.to_agent must be string")
        if dep.get("status") not in DEPENDENCY_STATUSES:
            errors.append(
                f"{prefix}.status must be one of {sorted(DEPENDENCY_STATUSES)}"
            )
        if not isinstance(dep.get("reason"), str):
            errors.append(f"{prefix}.reason must be string")

    return len(errors) == 0, errors


def validate_output_schema(obj: dict[str, Any]) -> tuple[bool, list[str]]:
    if "step_outputs" in obj or "total_steps" in obj:
        return _validate_step_mode_output_schema(obj)
    return _validate_legacy_output_schema(obj)


def check_consistency(obj: dict[str, Any]) -> list[str]:
    if "step_outputs" in obj or "total_steps" in obj:
        warnings: list[str] = []
        step_outputs = obj.get("step_outputs")
        if not isinstance(step_outputs, list):
            return warnings

        seen_steps: set[int] = set()
        for i, step_out in enumerate(step_outputs):
            if not isinstance(step_out, dict):
                continue
            step_no = step_out.get("step")
            if _is_int(step_no):
                if step_no in seen_steps:
                    warnings.append(f"duplicate step number in step_outputs: {step_no}")
                seen_steps.add(step_no)
            need_interaction = step_out.get("need_interaction")
            pairs = step_out.get("interaction_pairs")
            if need_interaction is True and (not isinstance(pairs, list) or len(pairs) == 0):
                warnings.append(
                    f"step_outputs[{i}] need_interaction=true but interaction_pairs is empty"
                )
            if not isinstance(pairs, list):
                continue
            for j, pair in enumerate(pairs):
                if not isinstance(pair, dict):
                    continue
                from_agent = pair.get("from_agent")
                to_agent = pair.get("to_agent")
                if isinstance(from_agent, str) and isinstance(to_agent, str) and from_agent == to_agent:
                    warnings.append(
                        f"step_outputs[{i}].interaction_pairs[{j}] from_agent equals to_agent"
                    )
        return warnings

    warnings: list[str] = []
    intervention = obj.get("intervention", {})
    decision = intervention.get("decision")
    action_type = intervention.get("action_type")

    if decision is False and action_type not in (None, "NO_OP"):
        warnings.append("decision=false but action_type is active")
    if decision is True and action_type in (None, "NO_OP"):
        warnings.append("decision=true but action_type is null/NO_OP")

    known_agents = {
        st.get("agent_name")
        for st in obj.get("agent_states", [])
        if isinstance(st, dict) and isinstance(st.get("agent_name"), str)
    }

    for st in obj.get("agent_states", []):
        if not isinstance(st, dict):
            continue
        if st.get("status") == "WAITING" and not st.get("pending_dependency"):
            warnings.append(
                f"agent {st.get('agent_name', '<unknown>')} is WAITING without pending_dependency"
            )

    for dep in obj.get("dependency_graph_update", []):
        if not isinstance(dep, dict):
            continue
        from_a = dep.get("from_agent")
        to_a = dep.get("to_agent")
        if isinstance(from_a, str) and from_a not in known_agents:
            warnings.append(f"dependency from_agent not in agent_states: {from_a}")
        if isinstance(to_a, str) and to_a not in known_agents:
            warnings.append(f"dependency to_agent not in agent_states: {to_a}")

    return warnings
