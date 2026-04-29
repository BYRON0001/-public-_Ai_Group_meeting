from __future__ import annotations

import argparse
import difflib
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from orchestrator_fit.edge_policy import run_minimal_pipeline
from orchestrator_fit.inference import InferenceConfig
from orchestrator_fit.jsonc import dump_json, load_json_or_jsonc
from orchestrator_fit.validator import check_consistency, validate_output_schema

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET_ROOT = BASE_DIR / "datasets" / "io_datasets" / "0409-IO-samples"
DEFAULT_GOLD_IO_DIR = DEFAULT_DATASET_ROOT / "IO instances"
DEFAULT_INPUT_DATA_DIR = (
    DEFAULT_DATASET_ROOT / "input_data" / "input_data" / "orchestrator_inputs"
)
DEFAULT_CALIBRATION_REPORT_OUTPUT = BASE_DIR / "out" / "0409_calibration_report.json"
DEFAULT_SUMMARY_OUTPUT = BASE_DIR / "out" / "0409_run_summary.json"
DEFAULT_SINGLE_INPUT = (
    BASE_DIR / "datasets" / "io_datasets" / "0411-typical-multi-turn-commu" / "input.json"
)
DEFAULT_HYPERPARAMS_PATH = BASE_DIR / "config" / "hyperparams.jsonc"
DEFAULT_MODEL_BY_BACKEND: dict[str, str] = {
    "ollama": "qwen2.5:7b-instruct",
    "openai_compatible": "Qwen/Qwen2.5-7B-Instruct",
    "doubao": "doubao-1-5-lite-32k-250115",
}
DEFAULT_API_BASE_BY_BACKEND: dict[str, str] = {
    "ollama": "http://127.0.0.1:11434",
    "openai_compatible": "http://127.0.0.1:8000/v1",
    "doubao": "https://ark.cn-beijing.volces.com/api/v3",
}
BUILTIN_HYPERPARAMS_DEFAULTS: dict[str, Any] = {
    "mode": "single",
    "input": str(DEFAULT_SINGLE_INPUT),
    "output": "out/prediction.json",
    "report_output": "out/report.json",
    "strict": False,
    "backend": "doubao",
    "model": "doubao",
    "api_base": None,
    "api_key": None,
    "temperature": 0.1,
    "max_tokens": 4000,
    "timeout_sec": 180,
    "edge_topk": 8,
    "comm_threshold": 0,
    "state_cache_path": "out/agent_state_cache.json",
    "gold_io_dir": str(DEFAULT_GOLD_IO_DIR),
    "gold_count": 3,
    "input_data_dir": str(DEFAULT_INPUT_DATA_DIR),
    "batch_output_dir": None,
    "calibration_report_output": str(DEFAULT_CALIBRATION_REPORT_OUTPUT),
    "summary_output": str(DEFAULT_SUMMARY_OUTPUT),
    "trace_log_output": None,
    "keyword_log_output": None,
    "max_instances": 0,
    "overwrite": True,
    "max_snapshots": 8,
    "max_agent_events": 40,
    "step_concurrency": 1,
    "stop_on_error": False,
}


def _to_default_int(value: Any, fallback: int) -> int:
    if isinstance(value, bool):
        return fallback
    try:
        return int(value)
    except Exception:  # noqa: BLE001
        return fallback


def _to_default_float(value: Any, fallback: float) -> float:
    if isinstance(value, bool):
        return fallback
    try:
        return float(value)
    except Exception:  # noqa: BLE001
        return fallback


def _to_default_bool(value: Any, fallback: bool) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"1", "true", "yes", "y", "on"}:
            return True
        if normalized in {"0", "false", "no", "n", "off"}:
            return False
    return fallback


def _to_default_str_or_none(value: Any, fallback: str | None) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        return value
    return fallback


def _strip_env_value(value: str) -> str:
    text = value.strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in {'"', "'"}:
        return text[1:-1]
    return text


def _load_dotenv_file(path: Path) -> None:
    if not path.exists() or not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.lower().startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if not key:
            continue
        os.environ.setdefault(key, _strip_env_value(value))


def _load_hyperparams_defaults(path: Path) -> dict[str, Any]:
    defaults = dict(BUILTIN_HYPERPARAMS_DEFAULTS)
    if not path.exists():
        return defaults

    raw = load_json_or_jsonc(path)
    if not isinstance(raw, dict):
        raise ValueError(f"Hyperparams config must be a JSON object: {path}")
    defaults.update(raw)
    return defaults


def _as_pretty_json(obj: Any) -> str:
    try:
        return json.dumps(obj, ensure_ascii=False, indent=2)
    except TypeError:
        return repr(obj)


def _preview_list(items: list[Any], limit: int = 12) -> list[Any]:
    if len(items) <= limit:
        return items
    return [*items[:limit], f"...(+{len(items) - limit} more)"]


def _snapshot_metrics(input_obj: dict[str, Any]) -> dict[str, Any]:
    snapshots = input_obj.get("snapshots")
    if not isinstance(snapshots, list):
        return {
            "snapshot_count": 0,
            "first_step": None,
            "last_step": None,
            "last_phase": None,
            "latest_snapshot_agent_count": 0,
            "latest_snapshot_agent_names": [],
            "total_agent_event_count": 0,
            "top_agents_by_event_count": [],
        }

    first_step: int | None = None
    last_step: int | None = None
    last_phase: str | None = None
    latest_agent_names: list[str] = []
    total_event_count = 0
    per_agent_events: dict[str, int] = {}

    for snap in snapshots:
        if not isinstance(snap, dict):
            continue
        step = snap.get("step")
        if isinstance(step, int):
            if first_step is None or step < first_step:
                first_step = step
            if last_step is None or step > last_step:
                last_step = step
        phase = snap.get("phase")
        if isinstance(phase, str):
            last_phase = phase

        agents = snap.get("agents")
        if not isinstance(agents, dict):
            continue
        latest_agent_names = [k for k in agents.keys() if isinstance(k, str) and k]
        for agent_name, events in agents.items():
            if not isinstance(agent_name, str) or not agent_name:
                continue
            event_count = len(events) if isinstance(events, list) else 1
            total_event_count += event_count
            per_agent_events[agent_name] = per_agent_events.get(agent_name, 0) + event_count

    top_agents = sorted(per_agent_events.items(), key=lambda kv: kv[1], reverse=True)
    return {
        "snapshot_count": len(snapshots),
        "first_step": first_step,
        "last_step": last_step,
        "last_phase": last_phase,
        "latest_snapshot_agent_count": len(latest_agent_names),
        "latest_snapshot_agent_names": _preview_list(latest_agent_names, limit=20),
        "total_agent_event_count": total_event_count,
        "top_agents_by_event_count": [
            {"agent_name": name, "event_count": cnt} for name, cnt in top_agents[:10]
        ],
    }


def _summarize_input_for_trace(input_obj: dict[str, Any]) -> dict[str, Any]:
    raw_agent_states = input_obj.get("agent_states")
    normalized_agent_states = _extract_agent_states_for_trace(input_obj)

    return {
        "top_level_keys": sorted(input_obj.keys()),
        "total_steps": input_obj.get("total_steps"),
        "snapshot_metrics": _snapshot_metrics(input_obj),
        "agent_states_present": isinstance(raw_agent_states, list),
        "agent_states_count_raw": len(raw_agent_states) if isinstance(raw_agent_states, list) else 0,
        "agent_states_count_normalized": len(normalized_agent_states),
        "agent_state_names_normalized": _preview_list(
            [s["agent_name"] for s in normalized_agent_states], limit=20
        ),
    }


def _summarize_compaction_for_trace(
    before_input: dict[str, Any], after_input: dict[str, Any]
) -> dict[str, Any]:
    before = _snapshot_metrics(before_input)
    after = _snapshot_metrics(after_input)
    return {
        "snapshots_before": before["snapshot_count"],
        "snapshots_after": after["snapshot_count"],
        "snapshot_reduction": before["snapshot_count"] - after["snapshot_count"],
        "total_events_before": before["total_agent_event_count"],
        "total_events_after": after["total_agent_event_count"],
        "total_event_reduction": before["total_agent_event_count"] - after["total_agent_event_count"],
        "latest_phase_after": after["last_phase"],
    }


def _summarize_output_for_trace(output_obj: dict[str, Any]) -> dict[str, Any]:
    step_outputs = output_obj.get("step_outputs")
    if isinstance(step_outputs, list):
        steps_need_interaction = 0
        total_pairs = 0
        for step_out in step_outputs:
            if not isinstance(step_out, dict):
                continue
            if step_out.get("need_interaction") is True:
                steps_need_interaction += 1
            pairs = step_out.get("interaction_pairs")
            if isinstance(pairs, list):
                total_pairs += len(pairs)
        return {
            "top_level_keys": sorted(output_obj.keys()),
            "total_steps": output_obj.get("total_steps"),
            "step_outputs_count": len(step_outputs),
            "steps_need_interaction": steps_need_interaction,
            "total_interaction_pairs": total_pairs,
        }

    agent_states = output_obj.get("agent_states")
    directives = output_obj.get("directives")
    deps = output_obj.get("dependency_graph_update")
    intervention = output_obj.get("intervention")

    status_counts: dict[str, int] = {}
    if isinstance(agent_states, list):
        for st in agent_states:
            if not isinstance(st, dict):
                continue
            status = st.get("status")
            if isinstance(status, str) and status:
                status_counts[status] = status_counts.get(status, 0) + 1

    intervention_summary = {"decision": None, "action_type": None}
    if isinstance(intervention, dict):
        intervention_summary = {
            "decision": intervention.get("decision"),
            "action_type": intervention.get("action_type"),
        }

    reasoning = output_obj.get("reasoning")
    return {
        "top_level_keys": sorted(output_obj.keys()),
        "reasoning_length": len(reasoning) if isinstance(reasoning, str) else 0,
        "agent_states_count": len(agent_states) if isinstance(agent_states, list) else 0,
        "agent_status_distribution": status_counts,
        "directives_count": len(directives) if isinstance(directives, list) else 0,
        "dependency_graph_update_count": len(deps) if isinstance(deps, list) else 0,
        "intervention_summary": intervention_summary,
    }


def _summarize_report_for_trace(report: dict[str, Any]) -> dict[str, Any]:
    errors = report.get("prediction_schema_errors")
    warnings = report.get("prediction_consistency_warnings")
    return {
        "prediction_schema_valid": report.get("prediction_schema_valid"),
        "schema_error_count": len(errors) if isinstance(errors, list) else 0,
        "schema_errors_preview": _preview_list(errors, limit=8) if isinstance(errors, list) else [],
        "consistency_warning_count": len(warnings) if isinstance(warnings, list) else 0,
        "consistency_warnings_preview": _preview_list(warnings, limit=8)
        if isinstance(warnings, list)
        else [],
    }


class TxtTraceLogger:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._lines: list[str] = []

    def add_line(self, message: str) -> None:
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self._lines.append(f"[{ts}] {message}")

    def add_section(self, title: str) -> None:
        self._lines.append("")
        self.add_line(f"===== {title} =====")

    def add_json(self, label: str, obj: Any) -> None:
        self.add_line(f"{label}:")
        self._lines.append(_as_pretty_json(obj))

    def flush(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text("\n".join(self._lines).rstrip() + "\n", encoding="utf-8")


def _resolve_trace_log_path(explicit_path: str | None) -> Path:
    if explicit_path:
        return Path(explicit_path)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return Path.cwd() / f"fit_runner_trace_{stamp}.txt"


class KeywordLogger:
    def __init__(self, path: Path | None = None) -> None:
        self.path = path
        self._lines: list[str] = []

    def log(self, step: str, message: str) -> None:
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{ts}] 【{step}】：{message}"
        self._lines.append(line)
        print(line)

    def flush(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text("\n".join(self._lines).rstrip() + "\n", encoding="utf-8")


def _emit_keyword(cfg: InferenceConfig, step: str, message: str) -> None:
    logger = getattr(cfg, "step_logger", None)
    if callable(logger):
        try:
            logger(step, message)
        except Exception:  # noqa: BLE001
            pass


def _build_report(pred: dict[str, Any], inference_meta: dict[str, Any]) -> dict[str, Any]:
    ok, errors = validate_output_schema(pred)
    warnings = check_consistency(pred)
    return {
        "inference": inference_meta,
        "prediction_schema_valid": ok,
        "prediction_schema_errors": errors,
        "prediction_consistency_warnings": warnings,
    }


def _trim_snapshot_input(
    input_obj: dict[str, Any], max_snapshots: int, max_agent_events: int
) -> dict[str, Any]:
    if max_snapshots <= 0 and max_agent_events <= 0:
        return input_obj
    if "snapshots" not in input_obj or not isinstance(input_obj.get("snapshots"), list):
        return input_obj

    snapshots = input_obj["snapshots"]

    compacted_snapshots: list[dict[str, Any]] = []
    for snap in snapshots:
        if not isinstance(snap, dict):
            continue
        agents = snap.get("agents")
        if not isinstance(agents, dict):
            compacted_snapshots.append(snap)
            continue
        compacted_agents: dict[str, Any] = {}
        for agent_name, events in agents.items():
            if not isinstance(events, list):
                compacted_agents[agent_name] = events
                continue
            if max_agent_events > 0 and len(events) > max_agent_events:
                compacted_agents[agent_name] = events[-max_agent_events:]
            else:
                compacted_agents[agent_name] = events
        copied = dict(snap)
        copied["agents"] = compacted_agents
        compacted_snapshots.append(copied)

    output = dict(input_obj)
    output["snapshots"] = compacted_snapshots
    return output


def _load_few_shot_examples(gold_io_dir: Path, limit: int) -> list[dict[str, Any]]:
    if not gold_io_dir.exists() or not gold_io_dir.is_dir():
        raise FileNotFoundError(f"Gold IO directory not found: {gold_io_dir}")

    examples: list[dict[str, Any]] = []
    for inst_dir in sorted(gold_io_dir.iterdir()):
        if not inst_dir.is_dir():
            continue
        inp = inst_dir / "input.json"
        out = inst_dir / "output.json"
        if not inp.exists() or not out.exists():
            continue
        input_obj = load_json_or_jsonc(inp)
        output_obj = load_json_or_jsonc(out)
        if not isinstance(input_obj, dict) or not isinstance(output_obj, dict):
            continue
        examples.append(
            {
                "instance": inst_dir.name,
                "input": input_obj,
                "output": output_obj,
            }
        )
        if limit > 0 and len(examples) >= limit:
            break

    if not examples:
        raise RuntimeError(
            f"No usable calibration pairs found under: {gold_io_dir} (need input.json + output.json)"
        )
    return examples


def _compare_json_similarity(pred: dict[str, Any], gold: dict[str, Any]) -> dict[str, Any]:
    pred_keys = set(pred.keys())
    gold_keys = set(gold.keys())
    inter = pred_keys & gold_keys
    precision = (len(inter) / len(pred_keys)) if pred_keys else 0.0
    recall = (len(inter) / len(gold_keys)) if gold_keys else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    pred_text = json.dumps(pred, ensure_ascii=False, sort_keys=True)
    gold_text = json.dumps(gold, ensure_ascii=False, sort_keys=True)
    similarity = difflib.SequenceMatcher(a=pred_text, b=gold_text).ratio()
    return {
        "top_level_key_precision": round(precision, 4),
        "top_level_key_recall": round(recall, 4),
        "top_level_key_f1": round(f1, 4),
        "json_text_similarity": round(similarity, 4),
        "missing_top_keys": sorted(gold_keys - pred_keys),
        "extra_top_keys": sorted(pred_keys - gold_keys),
    }


def _extract_agent_states_for_trace(input_obj: dict[str, Any]) -> list[dict[str, Any]]:
    states = input_obj.get("agent_states", [])
    if not isinstance(states, list):
        return []
    out: list[dict[str, Any]] = []
    for st in states:
        if not isinstance(st, dict):
            continue
        name = st.get("agent_name")
        if not isinstance(name, str) or not name:
            continue
        out.append(
            {
                "agent_name": name,
                "status": st.get("status"),
                "current_task": st.get("current_task"),
                "pending_dependency": st.get("pending_dependency"),
            }
        )
    return out


def _latest_snapshot_agent_names(input_obj: dict[str, Any]) -> list[str]:
    snapshots = input_obj.get("snapshots")
    if not isinstance(snapshots, list) or not snapshots:
        return []
    for snap in reversed(snapshots):
        if not isinstance(snap, dict):
            continue
        agents = snap.get("agents")
        if isinstance(agents, dict):
            return [k for k in agents.keys() if isinstance(k, str) and k]
    return []


def _build_agent_extraction_trace(compacted_input: dict[str, Any]) -> dict[str, Any]:
    raw_agent_states = compacted_input.get("agent_states", [])
    normalized = _extract_agent_states_for_trace(compacted_input)
    normalized_names = [x["agent_name"] for x in normalized]
    latest_snapshot_names = _latest_snapshot_agent_names(compacted_input)
    status_by_agent = {
        x["agent_name"]: x.get("status") for x in normalized if isinstance(x.get("agent_name"), str)
    }

    return {
        "state_extraction_strategy": (
            "prefer LLM from snapshots.agents; "
            "fallback to input.agent_states or snapshot-name defaults"
        ),
        "raw_agent_states_type": type(raw_agent_states).__name__,
        "raw_agent_states_count": len(raw_agent_states) if isinstance(raw_agent_states, list) else 0,
        "normalized_agent_states_count": len(normalized),
        "normalized_agent_names": _preview_list(normalized_names, limit=20),
        "normalized_agent_status_by_agent": status_by_agent,
        "latest_snapshot_agent_names_observed": _preview_list(latest_snapshot_names, limit=20),
        "note": "This step shows available inputs before LLM state extraction runs.",
    }


def _build_per_agent_edge_trace(inference_meta: dict[str, Any]) -> list[dict[str, Any]]:
    trace = inference_meta.get("edge_decision_trace", [])
    if not isinstance(trace, list):
        return []
    out: list[dict[str, Any]] = []
    for item in trace:
        if not isinstance(item, dict):
            continue
        source = item.get("source_agent")
        selected = item.get("selected_targets")
        rationale = item.get("rationale")
        if not isinstance(rationale, str):
            raw_resp = item.get("raw_response")
            if isinstance(raw_resp, dict):
                rationale = raw_resp.get("rationale")
            else:
                rationale = None
        rationale_preview = rationale.strip() if isinstance(rationale, str) else None
        if isinstance(rationale_preview, str) and len(rationale_preview) > 200:
            rationale_preview = rationale_preview[:200] + "..."
        out.append(
            {
                "source_agent": source,
                "selected_targets": selected if isinstance(selected, list) else [],
                "selected_target_count": len(selected) if isinstance(selected, list) else 0,
                "rationale_preview": rationale_preview,
            }
        )
    return out


def _build_edge_selection_summary(inference_meta: dict[str, Any]) -> dict[str, Any]:
    mode = inference_meta.get("analysis_mode")
    if mode == "per_step_direct_interaction":
        step_outputs = inference_meta.get("step_outputs", [])
        if not isinstance(step_outputs, list):
            step_outputs = []
        steps_need_interaction = 0
        pair_count = 0
        for step_out in step_outputs:
            if not isinstance(step_out, dict):
                continue
            if step_out.get("need_interaction") is True:
                steps_need_interaction += 1
            pairs = step_out.get("interaction_pairs")
            if isinstance(pairs, list):
                pair_count += len(pairs)
        return {
            "analysis_mode": mode,
            "api_calls_total": inference_meta.get("api_calls"),
            "total_steps": inference_meta.get("total_steps"),
            "step_concurrency": inference_meta.get("step_concurrency"),
            "step_outputs_count": len(step_outputs),
            "steps_need_interaction": steps_need_interaction,
            "interaction_pairs_count": pair_count,
            "step_outputs_preview": _preview_list(step_outputs, limit=8),
        }

    selected_edges = inference_meta.get("selected_edges", [])
    if not isinstance(selected_edges, list):
        selected_edges = []
    per_source = _build_per_agent_edge_trace(inference_meta)
    state_extract = inference_meta.get("agent_state_extraction", {})
    if not isinstance(state_extract, dict):
        state_extract = {}
    states_used = inference_meta.get("agent_states_used", [])
    if not isinstance(states_used, list):
        states_used = []
    pair_scores = inference_meta.get("pair_score_trace", [])
    if not isinstance(pair_scores, list):
        pair_scores = []
    high_pairs = inference_meta.get("high_score_pairs", [])
    if not isinstance(high_pairs, list):
        high_pairs = []
    pair_decisions = inference_meta.get("pair_decision_trace", [])
    if not isinstance(pair_decisions, list):
        pair_decisions = []
    return {
        "api_calls_total": inference_meta.get("api_calls"),
        "edge_topk": inference_meta.get("edge_topk"),
        "communication_threshold": inference_meta.get("communication_threshold"),
        "state_cache_path": inference_meta.get("state_cache_path"),
        "agent_state_extraction": {
            "source": state_extract.get("source"),
            "llm_calls": state_extract.get("llm_calls"),
            "fallback_reason": state_extract.get("fallback_reason"),
            "observed_agent_names": _preview_list(
                state_extract.get("observed_agent_names", [])
                if isinstance(state_extract.get("observed_agent_names"), list)
                else [],
                limit=20,
            ),
            "extracted_agent_names": _preview_list(
                state_extract.get("extracted_agent_names", [])
                if isinstance(state_extract.get("extracted_agent_names"), list)
                else [],
                limit=20,
            ),
            "agent_states_used_count": len(states_used),
            "agent_states_used_preview": _preview_list(states_used, limit=12),
        },
        "selected_edges_count": len(selected_edges),
        "selected_edges_preview": _preview_list(selected_edges, limit=30),
        "pair_score_count": len(pair_scores),
        "pair_score_preview": _preview_list(pair_scores, limit=20),
        "high_score_pair_count": len(high_pairs),
        "high_score_pair_preview": _preview_list(high_pairs, limit=20),
        "pair_decision_count": len(pair_decisions),
        "pair_decision_preview": _preview_list(pair_decisions, limit=20),
        "per_source_decisions_count": len(per_source),
        "per_source_decisions": per_source,
    }


def _predict_dataset_output(
    input_obj: dict[str, Any],
    cfg: InferenceConfig,
    max_snapshots: int,
    max_agent_events: int,
    edge_topk: int,
    comm_threshold: int,
    state_cache_path: str,
    step_concurrency: int,
    trace_logger: TxtTraceLogger | None = None,
    trace_label: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    label = trace_label or "unnamed_instance"
    _emit_keyword(cfg, "pipeline", f"start {label}")
    if trace_logger:
        trace_logger.add_section(f"Pipeline Start: {label}")
        trace_logger.add_json("step_1_input_summary", _summarize_input_for_trace(input_obj))
        trace_logger.add_json(
            "step_2_trim_policy",
            {
                "max_snapshots": max_snapshots,
                "max_agent_events": max_agent_events,
                "edge_topk": edge_topk,
                "comm_threshold": comm_threshold,
                "state_cache_path": state_cache_path,
                "step_concurrency": step_concurrency,
                "backend": cfg.backend,
                "model": cfg.model,
            },
        )

    compacted_input = _trim_snapshot_input(
        input_obj=input_obj,
        max_snapshots=max_snapshots,
        max_agent_events=max_agent_events,
    )
    _emit_keyword(cfg, "trim input", f"{label} snapshots/events compacted")
    if trace_logger:
        trace_logger.add_json(
            "step_3_compaction_summary",
            _summarize_compaction_for_trace(input_obj, compacted_input),
        )
        trace_logger.add_json(
            "step_4_agent_extraction",
            _build_agent_extraction_trace(compacted_input),
        )

    pred, inference_meta = run_minimal_pipeline(
        input_obj=compacted_input,
        cfg=cfg,
        edge_topk=edge_topk,
        comm_threshold=comm_threshold,
        state_cache_path=state_cache_path,
        step_concurrency=step_concurrency,
    )
    done_steps = (
        len(inference_meta.get("step_outputs", []))
        if isinstance(inference_meta.get("step_outputs"), list)
        else 0
    )
    _emit_keyword(
        cfg,
        "pipeline",
        f"done {label}, step_outputs={done_steps}",
    )
    if trace_logger:
        trace_logger.add_json(
            "step_5_edge_selection_summary",
            _build_edge_selection_summary(inference_meta),
        )
        trace_logger.add_json("step_6_output_summary", _summarize_output_for_trace(pred))
        trace_logger.add_section(f"Pipeline End: {label}")
    return pred, inference_meta


def _run_dataset_mode(
    args: argparse.Namespace, cfg: InferenceConfig, trace_logger: TxtTraceLogger | None = None
) -> int:
    gold_dir = Path(args.gold_io_dir)
    input_data_dir = Path(args.input_data_dir)
    batch_output_dir = Path(args.batch_output_dir) if args.batch_output_dir else None
    calibration_report_output = Path(args.calibration_report_output)
    summary_output = Path(args.summary_output)

    if trace_logger:
        trace_logger.add_section("Dataset Mode Start")
        trace_logger.add_json(
            "dataset_mode_args",
            {
                "gold_io_dir": str(gold_dir),
                "input_data_dir": str(input_data_dir),
                "batch_output_dir": str(batch_output_dir) if batch_output_dir else None,
                "calibration_report_output": str(calibration_report_output),
                "summary_output": str(summary_output),
                "gold_count": args.gold_count,
                "max_instances": args.max_instances,
                "overwrite": args.overwrite,
                "edge_topk": args.edge_topk,
                "comm_threshold": args.comm_threshold,
                "state_cache_path": args.state_cache_path,
                "max_snapshots": args.max_snapshots,
                "max_agent_events": args.max_agent_events,
                "step_concurrency": args.step_concurrency,
            },
        )

    few_shot_examples = _load_few_shot_examples(
        gold_io_dir=gold_dir,
        limit=args.gold_count,
    )
    few_shot_names = [ex["instance"] for ex in few_shot_examples]

    calibration_items: list[dict[str, Any]] = []
    calibration_dir = calibration_report_output.parent / "_calibration"
    calibration_dir.mkdir(parents=True, exist_ok=True)

    for ex in few_shot_examples:
        record: dict[str, Any] = {"instance": ex["instance"]}
        try:
            pred, inference_meta = _predict_dataset_output(
                input_obj=ex["input"],
                cfg=cfg,
                max_snapshots=args.max_snapshots,
                max_agent_events=args.max_agent_events,
                edge_topk=args.edge_topk,
                comm_threshold=args.comm_threshold,
                state_cache_path=args.state_cache_path,
                step_concurrency=args.step_concurrency,
                trace_logger=trace_logger,
                trace_label=f"calibration::{ex['instance']}",
            )
            out_path = calibration_dir / ex["instance"] / "output.json"
            dump_json(out_path, pred)
            record["prediction_path"] = str(out_path)
            record["similarity"] = _compare_json_similarity(pred=pred, gold=ex["output"])
            record["inference"] = {
                "backend": inference_meta.get("backend"),
                "model": inference_meta.get("model"),
                "api_calls": inference_meta.get("api_calls"),
            }
            record["status"] = "ok"
            if trace_logger:
                trace_logger.add_line(
                    f"Calibration instance `{ex['instance']}` finished: status=ok, output={out_path}"
                )
        except Exception as exc:  # noqa: BLE001
            record["status"] = "error"
            record["error"] = str(exc)
            if trace_logger:
                trace_logger.add_line(
                    f"Calibration instance `{ex['instance']}` failed: {exc}"
                )
            if args.stop_on_error:
                calibration_items.append(record)
                break
        calibration_items.append(record)

    calibration_report = {
        "mode": "gold_calibration",
        "gold_io_dir": str(gold_dir),
        "few_shot_count": len(few_shot_examples),
        "few_shot_instances": few_shot_names,
        "items": calibration_items,
    }
    dump_json(calibration_report_output, calibration_report)

    if not input_data_dir.exists() or not input_data_dir.is_dir():
        print(f"Input data directory not found: {input_data_dir}", file=sys.stderr)
        return 2

    instance_dirs = sorted(d for d in input_data_dir.iterdir() if d.is_dir())
    if args.max_instances > 0:
        instance_dirs = instance_dirs[: args.max_instances]

    processed = 0
    skipped = 0
    failed = 0
    failures: list[dict[str, Any]] = []

    for inst in instance_dirs:
        in_path = inst / "input.json"
        out_path = (
            batch_output_dir / inst.name / "output.json"
            if batch_output_dir is not None
            else inst / "output.json"
        )

        if not in_path.exists():
            failed += 1
            failures.append({"instance": inst.name, "error": "missing input.json"})
            if args.stop_on_error:
                break
            continue

        if out_path.exists() and not args.overwrite:
            skipped += 1
            continue

        try:
            input_obj = load_json_or_jsonc(in_path)
            if not isinstance(input_obj, dict):
                raise ValueError("input.json root must be object")
            pred, _ = _predict_dataset_output(
                input_obj=input_obj,
                cfg=cfg,
                max_snapshots=args.max_snapshots,
                max_agent_events=args.max_agent_events,
                edge_topk=args.edge_topk,
                comm_threshold=args.comm_threshold,
                state_cache_path=args.state_cache_path,
                step_concurrency=args.step_concurrency,
                trace_logger=trace_logger,
                trace_label=f"batch::{inst.name}",
            )
            dump_json(out_path, pred)
            processed += 1
            if trace_logger:
                trace_logger.add_line(
                    f"Batch instance `{inst.name}` finished: status=ok, output={out_path}"
                )
        except Exception as exc:  # noqa: BLE001
            failed += 1
            failures.append({"instance": inst.name, "error": str(exc)})
            if trace_logger:
                trace_logger.add_line(f"Batch instance `{inst.name}` failed: {exc}")
            if args.stop_on_error:
                break

    summary = {
        "mode": "dataset",
        "backend": cfg.backend,
        "model": cfg.model,
        "gold_io_dir": str(gold_dir),
        "input_data_dir": str(input_data_dir),
        "batch_output_dir": str(batch_output_dir) if batch_output_dir else None,
        "output_mode": "mirrored_output_dir" if batch_output_dir else "in_place_per_instance",
        "calibration_report_output": str(calibration_report_output),
        "few_shot_count": len(few_shot_examples),
        "edge_topk": args.edge_topk,
        "comm_threshold": args.comm_threshold,
        "state_cache_path": args.state_cache_path,
        "max_snapshots": args.max_snapshots,
        "max_agent_events": args.max_agent_events,
        "step_concurrency": args.step_concurrency,
        "total_instances": len(instance_dirs),
        "processed": processed,
        "skipped": skipped,
        "failed": failed,
        "failures": failures,
    }
    dump_json(summary_output, summary)
    if trace_logger:
        trace_logger.add_json("dataset_summary", summary)
        trace_logger.add_section("Dataset Mode End")

    print(f"[OK] Calibration report written to: {calibration_report_output}")
    print(f"[OK] Batch summary written to: {summary_output}")
    if batch_output_dir:
        print(f"[OK] Batch outputs directory: {batch_output_dir}")
    else:
        print(f"[OK] Batch outputs written in-place under: {input_data_dir}")
    print(f"[INFO] total={len(instance_dirs)} processed={processed} skipped={skipped} failed={failed}")
    if args.strict and failed > 0:
        return 1
    return 0


def parse_args() -> argparse.Namespace:
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument(
        "--config",
        default=str(DEFAULT_HYPERPARAMS_PATH),
        help=(
            "Path to hyperparameters JSON/JSONC. "
            "CLI arguments override values from this file."
        ),
    )
    pre_args, _ = pre_parser.parse_known_args()
    config_path = Path(pre_args.config)
    try:
        defaults = _load_hyperparams_defaults(config_path)
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(f"Failed to load hyperparams config `{config_path}`: {exc}") from exc

    mode_default = _to_default_str_or_none(defaults.get("mode"), "single") or "single"
    if mode_default not in {"dataset", "single"}:
        mode_default = "single"
    input_default = _to_default_str_or_none(defaults.get("input"), str(DEFAULT_SINGLE_INPUT))
    output_default = _to_default_str_or_none(defaults.get("output"), "out/prediction.json")
    report_output_default = _to_default_str_or_none(defaults.get("report_output"), "out/report.json")
    strict_default = _to_default_bool(defaults.get("strict"), False)
    backend_default = _to_default_str_or_none(defaults.get("backend"), "doubao") or "doubao"
    if backend_default not in {"openai_compatible", "ollama", "doubao"}:
        backend_default = "doubao"
    model_default = _to_default_str_or_none(defaults.get("model"), "doubao")
    api_base_default = _to_default_str_or_none(defaults.get("api_base"), None)
    api_key_default = _to_default_str_or_none(defaults.get("api_key"), None)
    temperature_default = _to_default_float(defaults.get("temperature"), 0.1)
    max_tokens_default = _to_default_int(defaults.get("max_tokens"), 4000)
    timeout_sec_default = _to_default_int(defaults.get("timeout_sec"), 180)
    edge_topk_default = _to_default_int(defaults.get("edge_topk"), 8)
    comm_threshold_default = _to_default_int(defaults.get("comm_threshold"), 0)
    state_cache_path_default = _to_default_str_or_none(
        defaults.get("state_cache_path"), "out/agent_state_cache.json"
    )
    gold_io_dir_default = _to_default_str_or_none(defaults.get("gold_io_dir"), str(DEFAULT_GOLD_IO_DIR))
    gold_count_default = _to_default_int(defaults.get("gold_count"), 3)
    input_data_dir_default = _to_default_str_or_none(
        defaults.get("input_data_dir"), str(DEFAULT_INPUT_DATA_DIR)
    )
    batch_output_dir_default = _to_default_str_or_none(defaults.get("batch_output_dir"), None)
    calibration_report_output_default = _to_default_str_or_none(
        defaults.get("calibration_report_output"), str(DEFAULT_CALIBRATION_REPORT_OUTPUT)
    )
    summary_output_default = _to_default_str_or_none(
        defaults.get("summary_output"), str(DEFAULT_SUMMARY_OUTPUT)
    )
    trace_log_output_default = _to_default_str_or_none(defaults.get("trace_log_output"), None)
    keyword_log_output_default = _to_default_str_or_none(defaults.get("keyword_log_output"), None)
    max_instances_default = _to_default_int(defaults.get("max_instances"), 0)
    overwrite_default = _to_default_bool(defaults.get("overwrite"), True)
    max_snapshots_default = _to_default_int(defaults.get("max_snapshots"), 8)
    max_agent_events_default = _to_default_int(defaults.get("max_agent_events"), 40)
    step_concurrency_default = _to_default_int(defaults.get("step_concurrency"), 10)
    stop_on_error_default = _to_default_bool(defaults.get("stop_on_error"), False)

    p = argparse.ArgumentParser(
        parents=[pre_parser],
        description=(
            "Runtime pipeline with two modes: "
            "single (legacy 0408 schema) and dataset (0409 batch inference)."
        )
    )
    p.add_argument(
        "--mode",
        default=mode_default,
        choices=["dataset", "single"],
        help=(
            "Run mode. Default 'single' runs one input file. "
            "'dataset' runs calibration on gold samples and batch inference on 0409 data."
        ),
    )
    p.add_argument(
        "--input",
        default=input_default,
        help="Path to input JSON/JSONC (used in single mode).",
    )
    p.add_argument(
        "--output",
        default=output_default,
        help="Where to write prediction JSON (single mode).",
    )
    p.add_argument(
        "--report-output",
        default=report_output_default,
        help="Where to write report JSON (single mode).",
    )
    p.add_argument(
        "--strict",
        action="store_true",
        help="Exit non-zero on validation/prediction failures.",
    )
    p.add_argument(
        "--no-strict",
        dest="strict",
        action="store_false",
        help="Disable strict mode.",
    )
    p.add_argument(
        "--backend",
        default=backend_default,
        choices=["openai_compatible", "ollama", "doubao"],
        help="Inference backend.",
    )
    p.add_argument(
        "--model",
        default=model_default,
        help=(
            "Model name/id. If omitted, defaults by backend: "
            "ollama=qwen2.5:7b-instruct, "
            "openai_compatible=Qwen/Qwen2.5-7B-Instruct, "
            "doubao=doubao-1-5-lite-32k-250115. "
            "doubao-seed-2-0-lite-260215 = doubao-seed-2-0-lite-260215"
            "Supports Doubao Responses models, e.g. doubao-seed-2-0-lite-260215."
        ),
    )
    p.add_argument(
        "--api-base",
        default=api_base_default,
        help=(
            "Backend base URL. If omitted, defaults by backend: "
            "ollama=http://127.0.0.1:11434, "
            "openai_compatible=http://127.0.0.1:8000/v1, "
            "doubao=https://ark.cn-beijing.volces.com/api/v3."
        ),
    )
    p.add_argument(
        "--api-key",
        default=api_key_default,
        help=(
            "API key for openai-compatible/doubao backend "
            "(fallbacks: OPENAI_API_KEY for openai_compatible, ARK_API_KEY for doubao)."
        ),
    )
    p.add_argument(
        "--temperature",
        type=float,
        default=temperature_default,
        help="Sampling temperature.",
    )
    p.add_argument(
        "--max-tokens",
        type=int,
        default=max_tokens_default,
        help="Maximum generated tokens.",
    )
    p.add_argument(
        "--timeout-sec",
        type=int,
        default=timeout_sec_default,
        help="HTTP timeout in seconds for remote backends.",
    )
    p.add_argument(
        "--edge-topk",
        type=int,
        default=edge_topk_default,
        help="Global upper bound of selected communication edges. 0 means unlimited.",
    )
    p.add_argument(
        "--comm-threshold",
        type=int,
        default=comm_threshold_default,
        help=(
            "Communication recommendation threshold (0-100). "
            "Only pairs scored >= threshold enter final communication review."
        ),
    )
    p.add_argument(
        "--state-cache-path",
        default=state_cache_path_default,
        help=(
            "Local JSON cache file for per-agent extracted states. "
            "Used to reuse agent state extraction in future runs."
        ),
    )
    p.add_argument(
        "--gold-io-dir",
        default=gold_io_dir_default,
        help="Directory containing gold input/output pairs for calibration.",
    )
    p.add_argument(
        "--gold-count",
        type=int,
        default=gold_count_default,
        help="How many gold IO instances to use for calibration.",
    )
    p.add_argument(
        "--input-data-dir",
        default=input_data_dir_default,
        help="Directory containing batch inputs (instance_*/input.json).",
    )
    p.add_argument(
        "--batch-output-dir",
        default=batch_output_dir_default,
        help=(
            "Optional directory to write batch outputs as <dir>/<instance>/output.json. "
            "If omitted, write output.json into each input instance directory."
        ),
    )
    p.add_argument(
        "--calibration-report-output",
        default=calibration_report_output_default,
        help="Where to write calibration report JSON.",
    )
    p.add_argument(
        "--summary-output",
        default=summary_output_default,
        help="Where to write dataset run summary JSON.",
    )
    p.add_argument(
        "--trace-log-output",
        default=trace_log_output_default,
        help=(
            "Where to write detailed TXT trace log. "
            "Default: ./fit_runner_trace_<timestamp>.txt"
        ),
    )
    p.add_argument(
        "--keyword-log-output",
        default=keyword_log_output_default,
        help=(
            "Optional path to save concise keyword step logs, "
            "formatted like 【step】：message."
        ),
    )
    p.add_argument(
        "--max-instances",
        type=int,
        default=max_instances_default,
        help="Limit batch input instances. 0 means all.",
    )
    p.add_argument(
        "--overwrite",
        dest="overwrite",
        action="store_true",
        help="Overwrite existing batch outputs.",
    )
    p.add_argument(
        "--no-overwrite",
        dest="overwrite",
        action="store_false",
        help="Skip instances whose output.json already exists.",
    )
    p.add_argument(
        "--max-snapshots",
        type=int,
        default=max_snapshots_default,
        help="Max snapshots kept per input in prompt context. 0 means keep all.",
    )
    p.add_argument(
        "--max-agent-events",
        type=int,
        default=max_agent_events_default,
        help="Max summary events kept per agent in each snapshot. 0 means keep all.",
    )
    p.add_argument(
        "--step-concurrency",
        type=int,
        default=step_concurrency_default,
        help=(
            "Max concurrent LLM calls for step-level analysis within one input. "
            "1 means sequential processing."
        ),
    )
    p.add_argument(
        "--stop-on-error",
        action="store_true",
        help="Stop immediately when a single prediction fails.",
    )
    p.add_argument(
        "--no-stop-on-error",
        dest="stop_on_error",
        action="store_false",
        help="Continue even when one instance fails.",
    )
    p.set_defaults(
        config=str(config_path),
        strict=strict_default,
        overwrite=overwrite_default,
        stop_on_error=stop_on_error_default,
    )
    return p.parse_args()


def main() -> int:
    _load_dotenv_file(BASE_DIR / ".env")
    args = parse_args()
    trace_log_path = _resolve_trace_log_path(args.trace_log_output)
    trace_logger = TxtTraceLogger(trace_log_path)
    keyword_log_path = Path(args.keyword_log_output) if args.keyword_log_output else None
    keyword_logger = KeywordLogger(keyword_log_path)
    trace_logger.add_section("Run Start")
    trace_logger.add_json("cli_args", vars(args))
    keyword_logger.log("run start", "fit_runner started")

    normalized_model = args.model.strip() if isinstance(args.model, str) else args.model
    if args.backend == "doubao" and isinstance(normalized_model, str) and normalized_model.lower() == "doubao":
        print(
            "[WARN] --model doubao is not a valid Ark endpoint/model id. "
            f"Fallback to default model: {DEFAULT_MODEL_BY_BACKEND['doubao']}"
        )
        resolved_model = DEFAULT_MODEL_BY_BACKEND["doubao"]
        trace_logger.add_line(
            "Model value `doubao` is invalid for backend `doubao`; fallback model applied."
        )
    else:
        resolved_model = normalized_model or DEFAULT_MODEL_BY_BACKEND[args.backend]
    resolved_api_base = args.api_base or DEFAULT_API_BASE_BY_BACKEND[args.backend]

    cfg = InferenceConfig(
        backend=args.backend,
        model=resolved_model,
        api_base=resolved_api_base,
        api_key=args.api_key,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        timeout_sec=args.timeout_sec,
        step_logger=keyword_logger.log,
    )
    trace_logger.add_json(
        "resolved_inference_config",
        {
            "backend": cfg.backend,
            "model": cfg.model,
            "api_base": cfg.api_base,
            "temperature": cfg.temperature,
            "max_tokens": cfg.max_tokens,
            "timeout_sec": cfg.timeout_sec,
        },
    )

    try:
        if args.mode == "dataset":
            keyword_logger.log("mode", "dataset")
            code = _run_dataset_mode(args=args, cfg=cfg, trace_logger=trace_logger)
            trace_logger.add_section("Run End")
            trace_logger.add_line(f"Exit code: {code}")
            keyword_logger.log("run end", f"exit_code={code}")
            return code

        keyword_logger.log("mode", "single")
        keyword_logger.log("loading input", str(Path(args.input)))
        input_obj = load_json_or_jsonc(args.input)
        trace_logger.add_line(f"Single mode input loaded from: {Path(args.input)}")
        if not isinstance(input_obj, dict):
            print("Input root must be a JSON object.", file=sys.stderr)
            trace_logger.add_line("Single mode failed: input root is not a JSON object.")
            trace_logger.add_section("Run End")
            trace_logger.add_line("Exit code: 2")
            return 2
        trace_logger.add_json("single_mode_input_summary", _summarize_input_for_trace(input_obj))

        pred, inference_meta = _predict_dataset_output(
            input_obj=input_obj,
            cfg=cfg,
            max_snapshots=args.max_snapshots,
            max_agent_events=args.max_agent_events,
            edge_topk=args.edge_topk,
            comm_threshold=args.comm_threshold,
            state_cache_path=args.state_cache_path,
            step_concurrency=args.step_concurrency,
            trace_logger=trace_logger,
            trace_label="single_mode",
        )
        report = _build_report(pred, inference_meta)
        trace_logger.add_json("single_mode_validation_summary", _summarize_report_for_trace(report))
        dump_json(args.output, pred)
        dump_json(args.report_output, report)
        keyword_logger.log("writing output", str(Path(args.output)))
        keyword_logger.log("writing report", str(Path(args.report_output)))

        print(f"[OK] Prediction written to: {Path(args.output)}")
        print(f"[OK] Report written to: {Path(args.report_output)}")

        if args.strict and not report["prediction_schema_valid"]:
            trace_logger.add_section("Run End")
            trace_logger.add_line("Exit code: 1 (strict mode + invalid schema)")
            keyword_logger.log("run end", "exit_code=1")
            return 1
        trace_logger.add_section("Run End")
        trace_logger.add_line("Exit code: 0")
        keyword_logger.log("run end", "exit_code=0")
        return 0
    except Exception as exc:  # noqa: BLE001
        if args.mode == "dataset":
            print(f"Dataset mode failed: {exc}", file=sys.stderr)
        else:
            print(f"Pipeline failed: {exc}", file=sys.stderr)
        trace_logger.add_line(f"Run failed with exception: {exc}")
        trace_logger.add_section("Run End")
        trace_logger.add_line("Exit code: 2")
        keyword_logger.log("run failed", str(exc))
        keyword_logger.log("run end", "exit_code=2")
        return 2
    finally:
        trace_logger.flush()
        keyword_logger.flush()
        print(f"[OK] Trace log written to: {trace_log_path}")
        if keyword_log_path is not None:
            print(f"[OK] Keyword log written to: {keyword_log_path}")


if __name__ == "__main__":
    raise SystemExit(main())
