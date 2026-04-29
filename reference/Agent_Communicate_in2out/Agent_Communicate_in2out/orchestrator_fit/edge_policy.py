from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any

from orchestrator_fit.inference import InferenceConfig, chat_json
from orchestrator_fit.validator import validate_output_schema

ALLOWED_STATUSES = {"IDLE", "RUNNING", "WAITING", "BLOCKED", "DONE", "FAILED"}


def _step_log(cfg: InferenceConfig, step: str, message: str) -> None:
    logger = getattr(cfg, "step_logger", None)
    if callable(logger):
        try:
            logger(step, message)
        except Exception:  # noqa: BLE001
            pass


def _to_json_text(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, default=str)


def _input_fingerprint(input_obj: dict[str, Any]) -> str:
    return hashlib.sha256(_to_json_text(input_obj).encode("utf-8")).hexdigest()


def _load_state_cache(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}
    return obj if isinstance(obj, dict) else {}


def _save_state_cache(path: Path, cache_obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cache_obj, ensure_ascii=False, indent=2), encoding="utf-8")


def _discover_agent_names(input_obj: dict[str, Any]) -> list[str]:
    snapshots = input_obj.get("snapshots")
    if not isinstance(snapshots, list):
        return []
    names: set[str] = set()
    for snap in snapshots:
        if not isinstance(snap, dict):
            continue
        agents = snap.get("agents")
        if not isinstance(agents, dict):
            continue
        for name in agents.keys():
            if isinstance(name, str) and name:
                names.add(name)
    return sorted(names)


def _collect_agent_related_context(
    input_obj: dict[str, Any],
    agent_name: str,
    max_snapshots: int = 20,
    max_own_events_per_snapshot: int = 12,
    max_mentions: int = 40,
) -> dict[str, Any]:
    snapshots = input_obj.get("snapshots")
    own_timeline: list[dict[str, Any]] = []
    mentions_by_others: list[dict[str, Any]] = []

    if not isinstance(snapshots, list):
        return {
            "agent_name": agent_name,
            "own_timeline": own_timeline,
            "mentions_by_others": mentions_by_others,
        }

    needle = agent_name.lower()
    for snap in snapshots:
        if not isinstance(snap, dict):
            continue
        step = snap.get("step")
        phase = snap.get("phase")
        agents = snap.get("agents")
        if not isinstance(agents, dict):
            continue

        if agent_name in agents:
            raw_events = agents.get(agent_name)
            if isinstance(raw_events, list):
                own_events = [
                    str(x) for x in raw_events if isinstance(x, (str, int, float, bool))
                ]
            else:
                own_events = [str(raw_events)] if raw_events is not None else []
            own_timeline.append(
                {
                    "step": step,
                    "phase": phase,
                    "events": own_events[-max_own_events_per_snapshot:],
                }
            )

        for other_agent, other_events in agents.items():
            if not isinstance(other_agent, str) or other_agent == agent_name:
                continue
            seq = other_events if isinstance(other_events, list) else [other_events]
            for ev in seq:
                ev_text = str(ev)
                if needle in ev_text.lower():
                    mentions_by_others.append(
                        {
                            "step": step,
                            "phase": phase,
                            "from_agent": other_agent,
                            "event": ev_text,
                        }
                    )
                    break

    return {
        "agent_name": agent_name,
        "own_timeline": own_timeline[-max_snapshots:],
        "mentions_by_others": mentions_by_others[-max_mentions:],
    }


def _coerce_status(value: Any) -> str:
    if not isinstance(value, str):
        return "WAITING"
    s = value.strip().upper()
    if s in ALLOWED_STATUSES:
        return s
    return "WAITING"


def _coerce_nullable_text(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        t = value.strip()
        return t or None
    return str(value)


def _coerce_agent_state(agent_name: str, raw_state: Any) -> dict[str, Any]:
    state = raw_state if isinstance(raw_state, dict) else {}
    return {
        "agent_name": agent_name,
        "status": _coerce_status(state.get("status")),
        "current_task": _coerce_nullable_text(state.get("current_task")),
        "pending_dependency": _coerce_nullable_text(state.get("pending_dependency")),
        "related_input": _coerce_nullable_text(state.get("related_input")),
        "rationale": _coerce_nullable_text(state.get("rationale")),
    }


def _extract_single_agent_state_with_llm(
    input_obj: dict[str, Any],
    agent_name: str,
    cfg: InferenceConfig,
) -> tuple[dict[str, Any], dict[str, Any]]:
    _step_log(cfg, "extracting agent state", f"target={agent_name}")
    context = _collect_agent_related_context(input_obj=input_obj, agent_name=agent_name)

    system = (
        "You are an agent-state extractor. "
        "Extract the state for exactly one target agent from multi-agent interaction logs. "
        "Return strict JSON only with keys: "
        "agent_name, status, current_task, pending_dependency, related_input, rationale. "
        "status must be one of IDLE|RUNNING|WAITING|BLOCKED|DONE|FAILED."
    )
    user = (
        "Task: extract state for one agent.\n"
        "Rules:\n"
        "- agent_name must equal target_agent.\n"
        "- related_input should summarize only the parts relevant to target_agent.\n"
        "- If unknown, use null for current_task/pending_dependency.\n\n"
        f"target_agent={json.dumps(agent_name, ensure_ascii=False)}\n"
        f"agent_related_context={json.dumps(context, ensure_ascii=False)}"
    )
    raw = chat_json(
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        cfg,
    )
    _step_log(cfg, "agent state extracted", f"target={agent_name}")
    state = _coerce_agent_state(agent_name=agent_name, raw_state=raw)
    return state, raw


def _extract_agent_states_with_cache(
    input_obj: dict[str, Any],
    cfg: InferenceConfig,
    state_cache_path: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    _step_log(cfg, "loading state cache", f"path={state_cache_path}")
    agent_names = _discover_agent_names(input_obj)
    cache_path = Path(state_cache_path)
    cache = _load_state_cache(cache_path)
    fingerprint = _input_fingerprint(input_obj)

    if not agent_names:
        return [], {
            "source": "llm_with_cache",
            "input_fingerprint": fingerprint,
            "cache_path": str(cache_path),
            "agent_count": 0,
            "agent_names": [],
            "cache_hits": 0,
            "cache_misses": 0,
            "llm_calls": 0,
        }

    bucket = cache.get(fingerprint)
    if not isinstance(bucket, dict):
        bucket = {}
    bucket_states = bucket.get("agent_states")
    if not isinstance(bucket_states, dict):
        bucket_states = {}

    extracted_states: list[dict[str, Any]] = []
    cache_hits = 0
    cache_misses = 0
    llm_calls = 0

    for name in agent_names:
        cached = bucket_states.get(name)
        if isinstance(cached, dict):
            st = _coerce_agent_state(agent_name=name, raw_state=cached)
            st["state_source"] = "cache"
            extracted_states.append(st)
            cache_hits += 1
            _step_log(cfg, "state cache hit", f"agent={name}")
            continue

        _step_log(cfg, "state cache miss", f"agent={name}")
        state, raw = _extract_single_agent_state_with_llm(
            input_obj=input_obj,
            agent_name=name,
            cfg=cfg,
        )
        state["state_source"] = "llm"
        extracted_states.append(state)
        bucket_states[name] = {
            "agent_name": state["agent_name"],
            "status": state["status"],
            "current_task": state["current_task"],
            "pending_dependency": state["pending_dependency"],
            "related_input": state.get("related_input"),
            "rationale": state.get("rationale"),
            "raw_response": raw,
            "cached_at": datetime.now().isoformat(timespec="seconds"),
        }
        cache_misses += 1
        llm_calls += 1

    bucket["agent_states"] = bucket_states
    bucket["updated_at"] = datetime.now().isoformat(timespec="seconds")
    bucket["agent_count"] = len(agent_names)
    cache[fingerprint] = bucket
    _save_state_cache(cache_path, cache)

    return extracted_states, {
        "source": "llm_with_cache",
        "input_fingerprint": fingerprint,
        "cache_path": str(cache_path),
        "agent_count": len(agent_names),
        "agent_names": agent_names,
        "cache_hits": cache_hits,
        "cache_misses": cache_misses,
        "llm_calls": llm_calls,
    }


def _build_pair_candidates(agent_names: list[str]) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    for i in range(len(agent_names)):
        for j in range(i + 1, len(agent_names)):
            out.append({"agent_a": agent_names[i], "agent_b": agent_names[j]})
    return out


def _truncate_text(value: Any, max_chars: int) -> str | None:
    if not isinstance(value, str):
        return None
    txt = value.strip()
    if not txt:
        return None
    if len(txt) <= max_chars:
        return txt
    return txt[: max_chars - 3] + "..."


def _compact_state_for_pair_scoring(state: dict[str, Any]) -> dict[str, Any]:
    return {
        "agent_name": state.get("agent_name"),
        "status": state.get("status"),
        "current_task": state.get("current_task"),
        "pending_dependency": state.get("pending_dependency"),
        "related_input_brief": _truncate_text(state.get("related_input"), 320),
        "rationale_brief": _truncate_text(state.get("rationale"), 220),
    }


def _normalize_scored_items(
    raw_scores: Any, candidate_pairs: list[dict[str, str]]
) -> list[dict[str, Any]]:
    scored_list = raw_scores if isinstance(raw_scores, list) else []
    index: dict[tuple[str, str], dict[str, Any]] = {}
    for item in scored_list:
        if not isinstance(item, dict):
            continue
        a = item.get("agent_a")
        b = item.get("agent_b")
        if not isinstance(a, str) or not isinstance(b, str) or not a or not b or a == b:
            continue
        key = tuple(sorted((a, b)))
        score_raw = item.get("communication_score_pct")
        try:
            score = int(round(float(score_raw)))
        except Exception:  # noqa: BLE001
            score = 0
        score = max(0, min(100, score))
        reason = item.get("reason") if isinstance(item.get("reason"), str) else ""
        index[key] = {
            "agent_a": key[0],
            "agent_b": key[1],
            "communication_score_pct": score,
            "reason": reason,
        }

    out: list[dict[str, Any]] = []
    for pair in candidate_pairs:
        key = tuple(sorted((pair["agent_a"], pair["agent_b"])))
        if key in index:
            out.append(index[key])
            continue
        out.append(
            {
                "agent_a": key[0],
                "agent_b": key[1],
                "communication_score_pct": 0,
                "reason": "No score provided by LLM.",
            }
        )
    return out


def _score_pair_batch_with_llm(
    candidate_pairs: list[dict[str, str]],
    state_index: dict[str, dict[str, Any]],
    cfg: InferenceConfig,
) -> list[dict[str, Any]]:
    involved_agents = sorted(
        {
            name
            for p in candidate_pairs
            for name in (p.get("agent_a"), p.get("agent_b"))
            if isinstance(name, str) and name
        }
    )
    compact_states = [
        _compact_state_for_pair_scoring(state_index[name])
        for name in involved_agents
        if name in state_index
    ]

    system = (
        "You are a communication scoring model for multi-agent coordination. "
        "Score each unordered agent pair with communication recommendation percentage. "
        "Return strict JSON only with keys: pair_scores, rationale. "
        "pair_scores must be an array of "
        "{agent_a, agent_b, communication_score_pct, reason}. "
        "communication_score_pct must be integer in [0,100]. "
        "Do not include any explanation outside JSON."
    )
    user = (
        "Task: score communication recommendation percentages for candidate pairs.\n"
        "Rules:\n"
        "- Use candidate_pairs exactly; no extra agents.\n"
        "- Higher score means stronger recommendation to communicate now.\n"
        "- Keep each reason concise (<= 40 words).\n"
        "- Return one item for each pair.\n\n"
        f"candidate_pairs={json.dumps(candidate_pairs, ensure_ascii=False)}\n"
        f"agent_states={json.dumps(compact_states, ensure_ascii=False)}"
    )
    raw = chat_json(
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        cfg,
    )
    return _normalize_scored_items(raw.get("pair_scores"), candidate_pairs)


def _score_agent_pair_communication_with_llm(
    agent_states: list[dict[str, Any]], cfg: InferenceConfig
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    state_index = _build_state_index(agent_states)
    pairs = _build_pair_candidates(sorted(state_index.keys()))
    if not pairs:
        return [], {"llm_calls": 0, "pair_count": 0}
    pair_batch_size = 5
    total_batches = (len(pairs) + pair_batch_size - 1) // pair_batch_size
    llm_calls = 0
    all_scored: list[dict[str, Any]] = []

    for i in range(0, len(pairs), pair_batch_size):
        batch = pairs[i : i + pair_batch_size]
        batch_no = (i // pair_batch_size) + 1
        _step_log(
            cfg,
            "generating prompt",
            f"pair scoring batch {batch_no}/{total_batches}, size={len(batch)}",
        )
        try:
            all_scored.extend(_score_pair_batch_with_llm(batch, state_index, cfg))
            llm_calls += 1
            continue
        except Exception as exc:  # noqa: BLE001
            _step_log(
                cfg,
                "pair scoring batch failed",
                f"batch={batch_no}, fallback_to_single_pair=true, error={exc}",
            )

        for pair in batch:
            pair_key = f"{pair.get('agent_a')}<->{pair.get('agent_b')}"
            try:
                all_scored.extend(_score_pair_batch_with_llm([pair], state_index, cfg))
                llm_calls += 1
            except Exception as exc:  # noqa: BLE001
                _step_log(
                    cfg,
                    "pair scoring fallback failed",
                    f"pair={pair_key}, score=0, error={exc}",
                )
                a = pair["agent_a"]
                b = pair["agent_b"]
                all_scored.append(
                    {
                        "agent_a": a,
                        "agent_b": b,
                        "communication_score_pct": 0,
                        "reason": f"Pair scoring failed: {exc}",
                    }
                )

    _step_log(cfg, "pair scoring done", f"pairs={len(pairs)}, llm_calls={llm_calls}")
    return _normalize_scored_items(all_scored, pairs), {
        "llm_calls": llm_calls,
        "pair_count": len(pairs),
        "batch_size": pair_batch_size,
        "batch_count": total_batches,
    }


def _build_state_index(agent_states: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for st in agent_states:
        if not isinstance(st, dict):
            continue
        name = st.get("agent_name")
        if isinstance(name, str) and name:
            out[name] = st
    return out


def _judge_single_pair_with_llm(
    pair: dict[str, Any],
    state_a: dict[str, Any],
    state_b: dict[str, Any],
    threshold: int,
    cfg: InferenceConfig,
) -> dict[str, Any]:
    _step_log(
        cfg,
        "generating prompt",
        f"pair review {pair.get('agent_a')}<->{pair.get('agent_b')}",
    )
    system = (
        "You are a communication decision model. "
        "Given two agents and their communication score, decide whether they should communicate now. "
        "Return strict JSON only with keys: "
        "should_communicate, direction, from_agent, to_agent, rationale, confidence_pct. "
        "direction must be one of A_TO_B|B_TO_A|BIDIRECTIONAL|NONE. "
        "confidence_pct must be integer in [0,100]."
    )
    user = (
        "Task: make final communication decision for one pair.\n"
        "Rules:\n"
        "- threshold means suggested minimum score for likely communication.\n"
        "- If should_communicate is false, set direction to NONE.\n"
        "- If direction is A_TO_B or B_TO_A, set from_agent/to_agent consistently.\n\n"
        f"threshold={threshold}\n"
        f"pair_score={json.dumps(pair, ensure_ascii=False)}\n"
        f"state_a={json.dumps(state_a, ensure_ascii=False)}\n"
        f"state_b={json.dumps(state_b, ensure_ascii=False)}"
    )
    return chat_json(
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        cfg,
    )


def _normalize_pair_decision(
    agent_a: str,
    agent_b: str,
    pair_score_pct: int,
    raw: dict[str, Any],
) -> dict[str, Any]:
    should = raw.get("should_communicate")
    should_communicate = bool(should) if isinstance(should, bool) else False

    direction = raw.get("direction") if isinstance(raw.get("direction"), str) else "NONE"
    direction = direction.strip().upper()
    if direction not in {"A_TO_B", "B_TO_A", "BIDIRECTIONAL", "NONE"}:
        direction = "NONE"

    confidence_raw = raw.get("confidence_pct")
    try:
        confidence = int(round(float(confidence_raw)))
    except Exception:  # noqa: BLE001
        confidence = 0
    confidence = max(0, min(100, confidence))

    rationale = raw.get("rationale") if isinstance(raw.get("rationale"), str) else ""

    from_agent = raw.get("from_agent") if isinstance(raw.get("from_agent"), str) else None
    to_agent = raw.get("to_agent") if isinstance(raw.get("to_agent"), str) else None

    return {
        "agent_a": agent_a,
        "agent_b": agent_b,
        "pair_score_pct": pair_score_pct,
        "should_communicate": should_communicate,
        "direction": direction,
        "from_agent": from_agent,
        "to_agent": to_agent,
        "confidence_pct": confidence,
        "rationale": rationale,
    }


def _expand_decision_to_edges(decision: dict[str, Any]) -> list[dict[str, Any]]:
    if not decision.get("should_communicate"):
        return []

    a = decision["agent_a"]
    b = decision["agent_b"]
    direction = decision.get("direction")
    score = decision.get("pair_score_pct", 0)
    rationale = decision.get("rationale")

    out: list[dict[str, Any]] = []
    if direction == "A_TO_B":
        out.append({"from_agent": a, "to_agent": b, "pair_score_pct": score, "rationale": rationale})
    elif direction == "B_TO_A":
        out.append({"from_agent": b, "to_agent": a, "pair_score_pct": score, "rationale": rationale})
    elif direction == "BIDIRECTIONAL":
        out.append({"from_agent": a, "to_agent": b, "pair_score_pct": score, "rationale": rationale})
        out.append({"from_agent": b, "to_agent": a, "pair_score_pct": score, "rationale": rationale})
    else:
        # Fallback when LLM says communicate but direction is not usable.
        out.append({"from_agent": a, "to_agent": b, "pair_score_pct": score, "rationale": rationale})
    return out


def _finalize_edges(
    edge_candidates: list[dict[str, Any]],
    edge_topk: int,
) -> tuple[list[dict[str, str]], dict[tuple[str, str], str]]:
    ordered = sorted(
        edge_candidates,
        key=lambda x: (x.get("pair_score_pct", 0), x.get("from_agent", ""), x.get("to_agent", "")),
        reverse=True,
    )
    selected: list[dict[str, str]] = []
    rationale_by_edge: dict[tuple[str, str], str] = {}
    seen: set[tuple[str, str]] = set()

    for e in ordered:
        src = e.get("from_agent")
        dst = e.get("to_agent")
        if not isinstance(src, str) or not isinstance(dst, str) or not src or not dst or src == dst:
            continue
        key = (src, dst)
        if key in seen:
            continue
        seen.add(key)
        selected.append({"from_agent": src, "to_agent": dst})
        rationale = e.get("rationale")
        if isinstance(rationale, str) and rationale.strip():
            rationale_by_edge[key] = rationale.strip()
        else:
            rationale_by_edge[key] = f"{src} should communicate with {dst} based on pair scoring."
        if edge_topk > 0 and len(selected) >= edge_topk:
            break

    return selected, rationale_by_edge


def _build_source_decision_trace(
    agent_names: list[str],
    selected_edges: list[dict[str, str]],
    rationale_by_edge: dict[tuple[str, str], str],
) -> list[dict[str, Any]]:
    targets_by_source: dict[str, list[str]] = {name: [] for name in agent_names}
    for edge in selected_edges:
        src = edge["from_agent"]
        dst = edge["to_agent"]
        if src in targets_by_source and dst not in targets_by_source[src]:
            targets_by_source[src].append(dst)

    trace: list[dict[str, Any]] = []
    for src in agent_names:
        targets = targets_by_source.get(src, [])
        if targets:
            reasons = [rationale_by_edge.get((src, t), "") for t in targets]
            rationale = " | ".join([r for r in reasons if isinstance(r, str) and r.strip()])
        else:
            rationale = "No pair passed threshold + final review for this source agent."
        trace.append(
            {
                "source_agent": src,
                "selected_targets": targets,
                "rationale": rationale,
            }
        )
    return trace


def _build_edge_signals(
    selected_edges: list[dict[str, str]],
    rationale_by_edge: dict[tuple[str, str], str],
) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    for edge in selected_edges:
        src = edge["from_agent"]
        dst = edge["to_agent"]
        rationale = rationale_by_edge.get((src, dst))
        if not isinstance(rationale, str) or not rationale.strip():
            rationale = f"{src} should communicate with {dst}."
        out.append({"from_agent": src, "to_agent": dst, "rationale": rationale.strip()})
    return out


def _sync_dependency_reasons(
    output_obj: dict[str, Any], edge_signals: list[dict[str, str]]
) -> None:
    deps = output_obj.get("dependency_graph_update")
    if not isinstance(deps, list):
        return

    index: dict[tuple[str, str], dict[str, Any]] = {}
    for dep in deps:
        if not isinstance(dep, dict):
            continue
        src = dep.get("from_agent")
        dst = dep.get("to_agent")
        if isinstance(src, str) and isinstance(dst, str):
            index[(src, dst)] = dep

    for sig in edge_signals:
        src = sig["from_agent"]
        dst = sig["to_agent"]
        rationale = sig["rationale"]
        dep = index.get((src, dst))
        if dep is None:
            deps.append(
                {
                    "from_agent": src,
                    "to_agent": dst,
                    "status": "WAITING_FOR",
                    "reason": rationale,
                }
            )
            continue

        existing = dep.get("reason")
        if isinstance(existing, str) and existing.strip():
            if rationale not in existing:
                dep["reason"] = f"{existing} | edge_rationale: {rationale}"
        else:
            dep["reason"] = rationale


def select_edges_with_llm(
    input_obj: dict[str, Any],
    cfg: InferenceConfig,
    edge_topk: int,
    comm_threshold: int,
    state_cache_path: str,
) -> tuple[
    list[dict[str, str]],
    list[dict[str, str]],
    list[dict[str, Any]],
    dict[str, Any],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    int,
]:
    _step_log(cfg, "select edges start", "starting multi-stage edge selection")
    agent_states, state_extract_meta = _extract_agent_states_with_cache(
        input_obj=input_obj,
        cfg=cfg,
        state_cache_path=state_cache_path,
    )
    agent_names = [st["agent_name"] for st in agent_states if isinstance(st.get("agent_name"), str)]

    pair_scores, pair_score_meta = _score_agent_pair_communication_with_llm(agent_states, cfg)
    high_score_pairs = [
        p for p in pair_scores if isinstance(p.get("communication_score_pct"), int) and p["communication_score_pct"] >= comm_threshold
    ]

    state_index = _build_state_index(agent_states)
    pair_decision_trace: list[dict[str, Any]] = []
    edge_candidates: list[dict[str, Any]] = []
    pair_judge_llm_calls = 0

    for pair in high_score_pairs:
        a = pair.get("agent_a")
        b = pair.get("agent_b")
        if not isinstance(a, str) or not isinstance(b, str):
            continue
        if a not in state_index or b not in state_index:
            continue
        raw_decision = _judge_single_pair_with_llm(
            pair=pair,
            state_a=state_index[a],
            state_b=state_index[b],
            threshold=comm_threshold,
            cfg=cfg,
        )
        pair_judge_llm_calls += 1
        decision = _normalize_pair_decision(
            agent_a=a,
            agent_b=b,
            pair_score_pct=pair.get("communication_score_pct", 0),
            raw=raw_decision,
        )
        pair_decision_trace.append(decision)
        edge_candidates.extend(_expand_decision_to_edges(decision))

    selected_edges, rationale_by_edge = _finalize_edges(
        edge_candidates=edge_candidates,
        edge_topk=edge_topk,
    )
    edge_signals = _build_edge_signals(selected_edges, rationale_by_edge)
    edge_decision_trace = _build_source_decision_trace(agent_names, selected_edges, rationale_by_edge)

    pair_score_calls = pair_score_meta.get("llm_calls", 0)
    if not isinstance(pair_score_calls, int):
        pair_score_calls = 0
    total_selection_llm_calls = pair_score_calls + pair_judge_llm_calls
    _step_log(
        cfg,
        "select edges done",
        f"selected_edges={len(selected_edges)}, reviewed_pairs={len(high_score_pairs)}",
    )

    return (
        selected_edges,
        edge_signals,
        edge_decision_trace,
        state_extract_meta,
        agent_states,
        pair_scores,
        high_score_pairs,
        pair_decision_trace,
        total_selection_llm_calls,
    )


def _status_counts(agent_states: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for st in agent_states:
        if not isinstance(st, dict):
            continue
        status = st.get("status")
        if isinstance(status, str) and status:
            counts[status] = counts.get(status, 0) + 1
    return counts


def _sorted_pair_scores(pair_scores: list[dict[str, Any]]) -> list[dict[str, Any]]:
    def _score(item: dict[str, Any]) -> int:
        raw = item.get("communication_score_pct")
        return raw if isinstance(raw, int) else 0

    return sorted(pair_scores, key=_score, reverse=True)


def _accepted_pair_decision_count(pair_decisions: list[dict[str, Any]]) -> int:
    n = 0
    for item in pair_decisions:
        if not isinstance(item, dict):
            continue
        if item.get("should_communicate") is True:
            n += 1
    return n


def _build_reasoning_context(
    comm_threshold: int,
    edge_topk: int,
    agent_states_used: list[dict[str, Any]],
    pair_scores: list[dict[str, Any]],
    high_score_pairs: list[dict[str, Any]],
    pair_decision_trace: list[dict[str, Any]],
    selected_edges: list[dict[str, str]],
) -> dict[str, Any]:
    ranked_pairs = _sorted_pair_scores(pair_scores)
    top_pairs = ranked_pairs[:5]
    return {
        "communication_threshold": comm_threshold,
        "edge_topk": edge_topk,
        "agent_count": len(agent_states_used),
        "status_counts": _status_counts(agent_states_used),
        "pair_score_count": len(pair_scores),
        "high_score_pair_count": len(high_score_pairs),
        "pair_decision_count": len(pair_decision_trace),
        "accepted_pair_decision_count": _accepted_pair_decision_count(pair_decision_trace),
        "selected_edges_count": len(selected_edges),
        "selected_edges": selected_edges,
        "top_pair_scores": top_pairs,
    }


def _reasoning_needs_fallback(reasoning: str, reasoning_context: dict[str, Any]) -> bool:
    text = reasoning.lower()
    required_markers = ["[state]", "[pair]", "[edge]"]
    if any(marker not in text for marker in required_markers):
        return True

    selected_edges_count = reasoning_context.get("selected_edges_count", 0)
    if isinstance(selected_edges_count, int) and selected_edges_count > 0 and "selected_edges_count=" not in text:
        return True

    if "threshold=" not in text:
        return True
    if "pair_score_count=" not in text:
        return True
    return False


def _build_fallback_reasoning(reasoning_context: dict[str, Any]) -> str:
    status_counts = reasoning_context.get("status_counts", {})
    if not isinstance(status_counts, dict):
        status_counts = {}
    status_parts = [f"{k}:{v}" for k, v in sorted(status_counts.items())]
    status_text = ", ".join(status_parts) if status_parts else "unknown"

    top_pairs = reasoning_context.get("top_pair_scores", [])
    if not isinstance(top_pairs, list):
        top_pairs = []
    top_pair_parts: list[str] = []
    for item in top_pairs[:3]:
        if not isinstance(item, dict):
            continue
        a = item.get("agent_a")
        b = item.get("agent_b")
        s = item.get("communication_score_pct")
        if isinstance(a, str) and isinstance(b, str):
            score = s if isinstance(s, int) else 0
            top_pair_parts.append(f"{a}<->{b}:{score}")
    top_pair_text = ", ".join(top_pair_parts) if top_pair_parts else "none"

    selected_edges = reasoning_context.get("selected_edges", [])
    if not isinstance(selected_edges, list):
        selected_edges = []
    edge_parts: list[str] = []
    for edge in selected_edges[:5]:
        if not isinstance(edge, dict):
            continue
        src = edge.get("from_agent")
        dst = edge.get("to_agent")
        if isinstance(src, str) and isinstance(dst, str):
            edge_parts.append(f"{src}->{dst}")
    edge_text = ", ".join(edge_parts) if edge_parts else "none"

    threshold = reasoning_context.get("communication_threshold")
    pair_score_count = reasoning_context.get("pair_score_count")
    high_score_pair_count = reasoning_context.get("high_score_pair_count")
    pair_decision_count = reasoning_context.get("pair_decision_count")
    accepted_pair_decision_count = reasoning_context.get("accepted_pair_decision_count")
    selected_edges_count = reasoning_context.get("selected_edges_count")

    return (
        f"[STATE] agent_count={reasoning_context.get('agent_count')}; status_counts={status_text}. "
        f"[PAIR] threshold={threshold}; pair_score_count={pair_score_count}; "
        f"high_score_pair_count={high_score_pair_count}; pair_decision_count={pair_decision_count}; "
        f"accepted_pair_decision_count={accepted_pair_decision_count}; top_pair_scores={top_pair_text}. "
        f"[EDGE] selected_edges_count={selected_edges_count}; selected_edges={edge_text}."
    )


def _derive_snapshot_seq(input_obj: dict[str, Any]) -> int:
    seq = input_obj.get("snapshot_seq")
    if isinstance(seq, int) and not isinstance(seq, bool):
        return seq
    steps = input_obj.get("total_steps")
    if isinstance(steps, int) and not isinstance(steps, bool):
        return steps
    snapshots = input_obj.get("snapshots")
    if isinstance(snapshots, list):
        best: int | None = None
        for snap in snapshots:
            if not isinstance(snap, dict):
                continue
            step = snap.get("step")
            if isinstance(step, int) and not isinstance(step, bool):
                if best is None or step > best:
                    best = step
        if isinstance(best, int):
            return best
    return 0


def _normalize_agent_states_for_output(agent_states_used: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for st in agent_states_used:
        if not isinstance(st, dict):
            continue
        name = st.get("agent_name")
        if not isinstance(name, str) or not name:
            continue
        status = st.get("status")
        status_txt = status if isinstance(status, str) else "WAITING"
        if status_txt not in ALLOWED_STATUSES:
            status_txt = "WAITING"
        out.append(
            {
                "agent_name": name,
                "status": status_txt,
                "current_task": st.get("current_task") if isinstance(st.get("current_task"), str) else None,
                "pending_dependency": st.get("pending_dependency")
                if isinstance(st.get("pending_dependency"), str)
                else None,
            }
        )
    return out


def _build_deterministic_output_fallback(
    input_obj: dict[str, Any],
    selected_edges: list[dict[str, str]],
    edge_signals: list[dict[str, str]],
    agent_states_used: list[dict[str, Any]],
    reasoning_context: dict[str, Any],
) -> dict[str, Any]:
    normalized_states = _normalize_agent_states_for_output(agent_states_used)
    dep_updates: list[dict[str, Any]] = []
    for sig in edge_signals:
        src = sig.get("from_agent")
        dst = sig.get("to_agent")
        reason = sig.get("rationale")
        if not isinstance(src, str) or not isinstance(dst, str):
            continue
        dep_updates.append(
            {
                "from_agent": src,
                "to_agent": dst,
                "status": "WAITING_FOR",
                "reason": reason if isinstance(reason, str) and reason.strip() else f"{src} waits for {dst}",
            }
        )

    has_edges = len(selected_edges) > 0
    intervention = {
        "decision": has_edges,
        "action_type": "SEND_MESSAGE" if has_edges else None,
        "rationale": (
            f"selected_edges_count={len(selected_edges)} from pair review pipeline."
            if has_edges
            else "No edge passed threshold and final review."
        ),
    }
    return {
        "snapshot_seq": _derive_snapshot_seq(input_obj),
        "reasoning": _build_fallback_reasoning(reasoning_context),
        "agent_states": normalized_states,
        "intervention": intervention,
        "directives": [],
        "dependency_graph_update": dep_updates,
    }


def _repair_output_schema_with_llm(
    invalid_output: dict[str, Any],
    input_obj: dict[str, Any],
    selected_edges: list[dict[str, str]],
    edge_signals: list[dict[str, str]],
    reasoning_context: dict[str, Any],
    cfg: InferenceConfig,
) -> dict[str, Any]:
    _step_log(cfg, "generating prompt", "schema repair prompt")
    system = (
        "You are a strict JSON schema repair model. "
        "Repair invalid orchestrator output into a valid JSON object. "
        "Return strict JSON only with top-level keys exactly: "
        "snapshot_seq, reasoning, agent_states, intervention, directives, dependency_graph_update. "
        "Do not output markdown or extra keys."
    )
    user = (
        "Repair the invalid_output to satisfy schema.\n"
        "Requirements:\n"
        "- Keep semantics consistent with selected_edges and edge_signals.\n"
        "- reasoning must contain [STATE], [PAIR], [EDGE] segments.\n\n"
        f"invalid_output={json.dumps(invalid_output, ensure_ascii=False)}\n"
        f"input={json.dumps(input_obj, ensure_ascii=False)}\n"
        f"selected_edges={json.dumps(selected_edges, ensure_ascii=False)}\n"
        f"edge_signals={json.dumps(edge_signals, ensure_ascii=False)}\n"
        f"reasoning_context={json.dumps(reasoning_context, ensure_ascii=False)}"
    )
    return chat_json(
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        cfg,
    )


def generate_output_with_llm(
    input_obj: dict[str, Any],
    selected_edges: list[dict[str, str]],
    edge_signals: list[dict[str, str]],
    agent_states_used: list[dict[str, Any]],
    reasoning_context: dict[str, Any],
    cfg: InferenceConfig,
) -> dict[str, Any]:
    _step_log(cfg, "generating prompt", "final output generation")
    system = (
        "You are an orchestrator decision model. "
        "Return one strict JSON object only. "
        "Top-level keys must be exactly: snapshot_seq, reasoning, agent_states, intervention, directives, dependency_graph_update. "
        "Types and structure are strict: "
        "snapshot_seq=int; reasoning=string; "
        "agent_states=array of {agent_name:string, status:IDLE|RUNNING|WAITING|BLOCKED|DONE|FAILED, current_task:string|null, pending_dependency:string|null}; "
        "intervention={decision:boolean, action_type:SPAWN_AGENT|SEND_MESSAGE|BLOCK_AGENT|RESOURCE_SYNC|RECALL_AGENT|MERGE_RESULTS|TERMINATE_AGENT|NO_OP|null, rationale:string|null}; "
        "directives=array of {target_agent:string, instruction:string, expected_output:string|null, deadline_seq:int|null}; "
        "dependency_graph_update=array of {from_agent:string, to_agent:string, status:WAITING_FOR|RESOLVED|BLOCKED|CANCELLED, reason:string}. "
        "If intervention.decision is false, action_type must be null. "
        "Do not output markdown, code fences, comments, or extra keys. "
        "Use selected_edges as the primary communication plan. "
        "reasoning must be evidence-grounded and include all 3 labeled segments exactly once: "
        "[STATE], [PAIR], [EDGE]. "
        "reasoning must explicitly include: threshold=<int>, pair_score_count=<int>, selected_edges_count=<int>."
    )
    user = (
        "Generate final output JSON.\n"
        f"input={json.dumps(input_obj, ensure_ascii=False)}\n"
        f"selected_edges={json.dumps(selected_edges, ensure_ascii=False)}\n"
        f"edge_signals={json.dumps(edge_signals, ensure_ascii=False)}\n"
        f"reasoning_context={json.dumps(reasoning_context, ensure_ascii=False)}"
    )
    out = chat_json(
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        cfg,
    )
    reasoning = out.get("reasoning")
    if not isinstance(reasoning, str) or _reasoning_needs_fallback(reasoning, reasoning_context):
        out["reasoning"] = _build_fallback_reasoning(reasoning_context)
    _sync_dependency_reasons(out, edge_signals)
    ok, errors = validate_output_schema(out)
    if ok:
        _step_log(cfg, "output schema valid", "final output passed schema validation")
        return out

    _step_log(cfg, "schema repair", "first output invalid, attempting LLM repair")
    errors2: list[str] = []
    try:
        repaired = _repair_output_schema_with_llm(
            invalid_output=out,
            input_obj=input_obj,
            selected_edges=selected_edges,
            edge_signals=edge_signals,
            reasoning_context=reasoning_context,
            cfg=cfg,
        )
        repaired_reasoning = repaired.get("reasoning")
        if not isinstance(repaired_reasoning, str) or _reasoning_needs_fallback(
            repaired_reasoning, reasoning_context
        ):
            repaired["reasoning"] = _build_fallback_reasoning(reasoning_context)
        _sync_dependency_reasons(repaired, edge_signals)
        ok2, errors2 = validate_output_schema(repaired)
        if ok2:
            _step_log(cfg, "output schema valid", "repaired output passed schema validation")
            return repaired
    except Exception as exc:  # noqa: BLE001
        errors2 = [f"repair_exception: {exc}"]

    _step_log(
        cfg,
        "schema fallback",
        "LLM repair failed, switching to deterministic schema-safe output",
    )
    deterministic = _build_deterministic_output_fallback(
        input_obj=input_obj,
        selected_edges=selected_edges,
        edge_signals=edge_signals,
        agent_states_used=agent_states_used,
        reasoning_context=reasoning_context,
    )
    _sync_dependency_reasons(deterministic, edge_signals)
    ok3, errors3 = validate_output_schema(deterministic)
    if ok3:
        _step_log(cfg, "output schema valid", "deterministic fallback output is valid")
        return deterministic

    raise ValueError(
        "Output schema invalid after repair/fallback: "
        + "; ".join(errors)
        + " | repaired: "
        + "; ".join(errors2)
        + " | deterministic: "
        + "; ".join(errors3)
    )


def _split_input_into_steps(input_obj: dict[str, Any]) -> list[dict[str, Any]]:
    snapshots = input_obj.get("snapshots")
    if isinstance(snapshots, list) and snapshots:
        total_steps = len(snapshots)
        out: list[dict[str, Any]] = []
        for idx, snap in enumerate(snapshots, start=1):
            step_data: Any = snap if isinstance(snap, dict) else {"raw_snapshot": snap}
            out.append(
                {
                    "step": idx,
                    "total_steps": total_steps,
                    "step_data": step_data,
                }
            )
        return out

    # Keep a minimal fallback to avoid hard crash when malformed input is provided.
    return [{"step": 1, "total_steps": 1, "step_data": input_obj}]


def _analyze_step_interaction_with_llm(
    step_payload: dict[str, Any],
    cfg: InferenceConfig,
) -> dict[str, Any]:
    step_no = step_payload.get("step")
    total_steps = step_payload.get("total_steps")
    step_data = step_payload.get("step_data")

    system = (
        "You are a multi-agent orchestration analyzer. "
        "Your goal is to optimize the communication topology for the current task step. "
        "Communication philosophy: hierarchical reporting (sub-agent to coordinator/assistant) ensures oversight, "
        "while horizontal peer-to-peer (P2P) interaction is encouraged when there are overlapping logic, "
        "data dependencies, or resource-conflict risks. "
        "Suggest P2P interaction when it creates clear value: "
        "synergy (A can directly accelerate B), alignment (shared module/interface/naming), "
        "or conflict avoidance (related file changes may collide). "
        "Do not force P2P when tasks are truly isolated. "
        "Return strict JSON only with keys: need_interaction, interaction_pairs, why. "
        "need_interaction must be boolean. "
        "interaction_pairs must be an array of {from_agent, to_agent, why}. "
        "If no interaction is needed, interaction_pairs must be []. "
        "Do not output markdown or extra keys."
    )
    user = (
        "Task: Analyze the step and identify necessary or high-value cross-agent interactions.\n"
        "Evaluation Rules:\n"
        "- Assess hierarchy: Is reporting to coordinator/assistant enough, or does direct sub-agent conversation improve clarity?\n"
        "- Identify benefits: For each P2P pair, why must explicitly state the value (e.g., fast-tracking API alignment, preventing redundant reconnaissance).\n"
        "- Keep it lean: Include only interactions essential for progress or meaningfully improving efficiency.\n"
        "- If agents are working independently, do not add unnecessary pairs.\n\n"
        "Step Context:\n"
        f"step={json.dumps(step_no, ensure_ascii=False)}\n"
        f"total_steps={json.dumps(total_steps, ensure_ascii=False)}\n"
        f"step_input={json.dumps(step_data, ensure_ascii=False)}"
    )
    return chat_json(
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        cfg,
    )


def _normalize_step_interaction_output(
    raw: dict[str, Any],
    step_no: int,
) -> dict[str, Any]:
    need_raw = raw.get("need_interaction")
    need_interaction = need_raw if isinstance(need_raw, bool) else False

    pairs_raw = raw.get("interaction_pairs")
    pairs_src = pairs_raw if isinstance(pairs_raw, list) else []
    normalized_pairs: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for item in pairs_src:
        if not isinstance(item, dict):
            continue
        from_agent_raw = item.get("from_agent")
        to_agent_raw = item.get("to_agent")
        why_raw = item.get("why")
        from_agent = from_agent_raw.strip() if isinstance(from_agent_raw, str) else ""
        to_agent = to_agent_raw.strip() if isinstance(to_agent_raw, str) else ""
        why = why_raw.strip() if isinstance(why_raw, str) else ""
        if not from_agent or not to_agent or from_agent == to_agent:
            continue
        key = (from_agent, to_agent)
        if key in seen:
            continue
        seen.add(key)
        normalized_pairs.append(
            {
                "from_agent": from_agent,
                "to_agent": to_agent,
                "why": why or f"{from_agent} should coordinate with {to_agent} for this step.",
            }
        )

    if normalized_pairs:
        need_interaction = True
    why_raw = raw.get("why")
    if isinstance(why_raw, str) and why_raw.strip():
        why = why_raw.strip()
    elif normalized_pairs:
        why = "Current step needs targeted cross-agent coordination."
    else:
        why = "Current step can proceed without cross-agent interaction."

    return {
        "step": step_no,
        "need_interaction": need_interaction,
        "interaction_pairs": normalized_pairs if need_interaction else [],
        "why": why,
    }


def run_minimal_pipeline(
    input_obj: dict[str, Any],
    cfg: InferenceConfig,
    edge_topk: int,
    comm_threshold: int,
    state_cache_path: str,
    step_concurrency: int = 1,
) -> tuple[dict[str, Any], dict[str, Any]]:
    _step_log(
        cfg,
        "step interaction pipeline",
        "starting per-step direct interaction analysis",
    )
    step_payloads = _split_input_into_steps(input_obj)
    step_outputs: list[dict[str, Any]] = []
    llm_calls = 0
    requested_workers = step_concurrency if isinstance(step_concurrency, int) else 1
    if requested_workers <= 0:
        requested_workers = 1
    worker_count = min(requested_workers, max(1, len(step_payloads)))

    def _run_one(payload: dict[str, Any], fallback_idx: int) -> tuple[dict[str, Any], bool]:
        step_no = payload.get("step")
        safe_step_no = step_no if isinstance(step_no, int) else fallback_idx
        _step_log(cfg, "generating prompt", f"step interaction analysis step={safe_step_no}")
        try:
            raw = _analyze_step_interaction_with_llm(payload, cfg)
            return _normalize_step_interaction_output(raw=raw, step_no=safe_step_no), True
        except Exception as exc:  # noqa: BLE001
            _step_log(
                cfg,
                "step interaction fallback",
                f"step={safe_step_no}, error={exc}",
            )
            return (
                {
                    "step": safe_step_no,
                    "need_interaction": False,
                    "interaction_pairs": [],
                    "why": f"step analysis failed: {exc}",
                },
                False,
            )

    indexed_payloads = list(enumerate(step_payloads, start=1))
    if worker_count == 1:
        for idx, payload in indexed_payloads:
            step_out, ok = _run_one(payload, idx)
            if ok:
                llm_calls += 1
            step_outputs.append(step_out)
    else:
        results_by_idx: dict[int, tuple[dict[str, Any], bool]] = {}
        with ThreadPoolExecutor(max_workers=worker_count) as pool:
            future_map = {
                pool.submit(_run_one, payload, idx): idx for idx, payload in indexed_payloads
            }
            for future in as_completed(future_map):
                idx = future_map[future]
                try:
                    results_by_idx[idx] = future.result()
                except Exception as exc:  # noqa: BLE001
                    step_no = idx
                    _step_log(
                        cfg,
                        "step interaction fallback",
                        f"step={step_no}, error={exc}",
                    )
                    results_by_idx[idx] = (
                        {
                            "step": step_no,
                            "need_interaction": False,
                            "interaction_pairs": [],
                            "why": f"step analysis failed: {exc}",
                        },
                        False,
                    )
        for idx, _ in indexed_payloads:
            step_out, ok = results_by_idx.get(
                idx,
                (
                    {
                        "step": idx,
                        "need_interaction": False,
                        "interaction_pairs": [],
                        "why": "step analysis failed: missing future result.",
                    },
                    False,
                ),
            )
            if ok:
                llm_calls += 1
            step_outputs.append(step_out)

    output_obj = {
        "total_steps": len(step_payloads),
        "step_outputs": step_outputs,
    }
    meta = {
        "backend": cfg.backend,
        "model": cfg.model,
        "analysis_mode": "per_step_direct_interaction",
        "api_calls": llm_calls,
        "total_steps": len(step_payloads),
        "step_outputs": step_outputs,
        "step_concurrency": worker_count,
        "edge_topk": edge_topk,
        "communication_threshold": comm_threshold,
        "state_cache_path": state_cache_path,
        "legacy_edge_pipeline_enabled": False,
    }
    _step_log(
        cfg,
        "step interaction pipeline",
        f"done total_steps={len(step_payloads)}, api_calls={llm_calls}, workers={worker_count}",
    )
    return output_obj, meta
