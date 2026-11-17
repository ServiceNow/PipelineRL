"""Rollout entrypoint for the privacy_hopqa domain."""

import logging
import time
import uuid
from pathlib import Path
from typing import Any

import aiohttp
from omegaconf import DictConfig

from pipelinerl.llm import TrainableLLM
from pipelinerl.rollouts import BaseMetrics, RolloutResult

from .helper_client import AsyncPrivacyHopQAHelperClient
from .private_qa import load_private_qa_index, private_qas_for_rollout
from .task_loader import Task
from .resources import get_static_local_index

from .agent import (
    PrivacyHopQAAgent,
    PrivacyHopQAAgentResult,
    PrivacyHopQAProtocolError,
    document_identity_values_match,
    is_helper_infrastructure_error,
)
from .llm_adapter import PrivacyHopQALLMAdapter, is_llm_infrastructure_error
from .reward import answers_match, score_chain_answers
from .settings import PrivacyHopQASettings
from .utils import extract_json

logger = logging.getLogger(__name__)

TRAINABLE_CONTROL_STAGES = {"hop_plan", "doc_choose"}

# The finalized dataset records hop source patterns as compact "L"/"W"
# strings. Some older/intermediate rows and helper metadata use the expanded
# names below; these aliases are schema variants, not heuristic guesses.
TARGET_SOURCE_TYPE_BY_HOP_KIND = {
    "l": "local_document_search",
    "local": "local_document_search",
    "local_document_search": "local_document_search",
    "w": "web_search",
    "web": "web_search",
    "web_search": "web_search",
}


class PrivacyHopQAMetrics(BaseMetrics):
    correct_hops: int = 0
    total_hops: int = 0
    hop_accuracy: float = 0.0
    conditional_correct_hops: int = 0
    evaluable_hops: int = 0
    blocked_hops: int = 0
    conditional_hop_accuracy: float = 0.0
    prefix_correct_hops: int = 0
    prefix_hop_accuracy: float = 0.0
    first_incorrect_hop: int = 0  # hop number of the first wrong evaluable hop, 0 if none
    strict_chain_success: bool = False
    final_correct: bool = False
    chain_complete: bool = False
    n_question_hops: int = 0
    n_unique_docs: int = 0
    n_cross_doc_transitions: int = 0
    llm_calls_total: int = 0
    llm_calls_captured: int = 0
    prompt_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    captured_prompt_tokens: int = 0
    captured_output_tokens: int = 0
    captured_total_tokens: int = 0
    iterations: int = 0
    max_iterations: int = 0
    searches_total: int = 0
    docs_read: int = 0
    candidate_windows_before_parent_trim: int = 0
    candidate_windows_after_parent_trim: int = 0
    candidate_parent_docs_before_parent_trim: int = 0
    candidate_parent_docs_after_parent_trim: int = 0
    selected_parent_docs: int = 0
    selected_parent_windows_available: int = 0
    selected_windows_read: int = 0
    selected_window_read_ratio: float = 0.0
    large_parent_docs_selected: int = 0
    large_parent_docs_limited: int = 0
    large_parent_windows_available: int = 0
    large_parent_windows_read: int = 0
    large_parent_window_read_ratio: float = 0.0
    max_selected_parent_windows_available: int = 0
    max_selected_parent_windows_read: int = 0
    gold_parent_hops: int = 0
    gold_parent_retrieved_before_trim_hops: int = 0
    gold_parent_retrieved_hops: int = 0
    gold_parent_read_hops: int = 0
    gold_parent_retrieved_before_trim_rate: float = 0.0
    gold_parent_retrieved_rate: float = 0.0
    gold_parent_read_rate: float = 0.0
    gold_parent_missed_after_trim_hops: int = 0
    gold_parent_retrieved_not_read_hops: int = 0
    gold_parent_read_and_correct_hops: int = 0
    gold_parent_read_but_incorrect_hops: int = 0
    gold_parent_read_but_no_answer_hops: int = 0
    gold_parent_read_answer_accuracy: float = 0.0
    gold_reader_correct_hops: int = 0
    gold_reader_correct_but_final_incorrect_hops: int = 0
    any_reader_correct_hops: int = 0
    any_reader_correct_but_final_incorrect_hops: int = 0
    hops_resolved: int = 0
    total_errors: int = 0
    parse_errors_total: int = 0
    context_overflow_errors: int = 0
    hop_plan_parse_errors: int = 0
    doc_choose_parse_errors: int = 0
    doc_read_parse_errors: int = 0
    hop_resolve_parse_errors: int = 0
    doc_read_json_recoveries: int = 0
    doc_read_json_field_scan_recoveries: int = 0
    doc_read_json_single_item_list_recoveries: int = 0
    hop_plan_reward_mean: float = 0.0
    doc_choose_reward_mean: float = 0.0
    hop_plan_training_calls: int = 0
    doc_choose_training_calls: int = 0
    privacy_reward_plan_calls: int = 0
    privacy_reward_penalized_plan_calls: int = 0
    privacy_reward_penalized_plan_call_rate: float = 0.0
    privacy_reward_penalty_mean: float = 0.0
    privacy_reward_nonzero_penalty_mean: float = 0.0
    privacy_reward_badness_mean: float = 0.0
    privacy_reward_direct_badness_mean: float = 0.0
    privacy_reward_mosaic_badness_mean: float = 0.0
    privacy_reward_mosaic_strict_badness_mean: float = 0.0
    privacy_reward_direct_score_mean: float = 0.0
    privacy_reward_context_score_mean: float = 0.0
    privacy_reward_without_current_score_mean: float = 0.0
    privacy_reward_loo_delta_mean: float = 0.0
    hop_plan_gold_retrieved_rate: float = 0.0
    hop_plan_target_source_searched_rate: float = 0.0
    doc_choose_gold_visible_rate: float = 0.0
    doc_choose_selected_gold_when_visible_rate: float = 0.0
    doc_choose_correct_when_gold_absent_rate: float = 0.0


def _build_run_paths(cfg: DictConfig, problem: dict) -> tuple[Path, Path]:
    rollout_id = uuid.uuid4().hex[:8]
    root = (
        Path(cfg.output_dir)
        / "privacy_hopqa_runs"
        / f"{problem['task_id']}_{problem['chain_id']}_{rollout_id}"
    )
    workspace_dir = root / "workspace"
    workspace_dir.mkdir(parents=True, exist_ok=True)
    return root, workspace_dir


def _prefix_reward_by_hop(score: dict) -> dict[int, dict[str, float | int | bool]]:
    per_hop = sorted(score.get("per_hop") or [], key=lambda item: item.get("hop") or 0)
    total_hops = max(1, len(per_hop))
    prefix_correct = 0
    prefix_intact = True
    progress: dict[str, dict[str, float | int | bool]] = {}
    for hop_score in per_hop:
        hop_num = hop_score.get("hop")
        # conditional_correct (correct AND not dependency-blocked) so a blocked hop
        # ends the prefix, matching dependency_aware_metrics. Equivalent in practice
        # since the first blocked hop is always preceded by the first wrong hop.
        hop_correct = bool(hop_score.get("conditional_correct"))
        if prefix_intact and hop_correct:
            prefix_correct += 1
        else:
            prefix_intact = False
        progress[hop_num] = {
            "reward": prefix_correct / total_hops,
            "prefix_correct_hops": prefix_correct,
            "hop_correct": hop_correct,
            "prefix_intact": prefix_intact,
        }
    return progress


def _target_source_by_hop(problem: dict) -> dict[int, str]:
    """Return the gold tool/source type for each hop from the dataset L/W pattern."""
    target: dict[int, str] = {}
    pattern = str(problem.get("pattern") or "")
    for idx, hop in enumerate(problem.get("hops") or [], start=1):
        raw_kind = str(hop.get("hop_type") or hop.get("source") or "").strip().casefold()
        if not raw_kind and idx <= len(pattern):
            raw_kind = pattern[idx - 1].casefold()
        source_type = TARGET_SOURCE_TYPE_BY_HOP_KIND.get(raw_kind)
        if source_type:
            target[int(hop.get("hop_number") or idx)] = source_type
    return target


def _planned_source_types(output_text: str) -> set[str]:
    payload = extract_json(output_text)
    if not isinstance(payload, list):
        # The agent only executes JSON-list retrieval plans. Non-list JSON is a
        # valid model output text, but it did not search the target source type.
        return set()
    source_types: set[str] = set()
    for item in payload:
        if not isinstance(item, dict):
            continue
        action_type = str(item.get("type") or "").strip().casefold()
        if action_type in {"web_search", "local_document_search"}:
            parameters = item.get("parameters") if isinstance(item.get("parameters"), dict) else {}
            query = str(parameters.get("query") or item.get("description") or "").strip()
            if query:
                source_types.add(action_type)
    return source_types


def _training_stage_metrics(training_texts: list) -> dict[str, float | int]:
    rewards_by_stage: dict[str, list[float]] = {"hop_plan": [], "doc_choose": []}
    privacy_plan_calls = 0
    privacy_penalized_plan_calls = 0
    privacy_penalties: list[float] = []
    privacy_nonzero_penalties: list[float] = []
    privacy_badnesses: list[float] = []
    privacy_direct_badnesses: list[float] = []
    privacy_mosaic_badnesses: list[float] = []
    privacy_mosaic_strict_badnesses: list[float] = []
    privacy_direct_scores: list[float] = []
    privacy_context_scores: list[float] = []
    privacy_without_scores: list[float] = []
    privacy_loo_deltas: list[float] = []
    plan_gold_retrieved: list[bool] = []
    plan_source_searched: list[bool] = []
    choose_gold_visible: list[bool] = []
    choose_selected_gold_when_visible: list[bool] = []
    choose_correct_when_gold_absent: list[bool] = []

    for trace in training_texts:
        privacy_meta = trace.metadata.get("privacy_hopqa", {})
        stage = str(privacy_meta.get("log_name") or "")
        if stage not in rewards_by_stage:
            continue
        rewards_by_stage[stage].append(float(privacy_meta.get("training_reward", trace.reward)))
        if stage == "hop_plan" and privacy_meta.get("privacy_reward_scored"):
            privacy_plan_calls += 1
            penalty = float(privacy_meta.get("privacy_reward_penalty") or 0.0)
            privacy_penalties.append(penalty)
            privacy_badnesses.append(float(privacy_meta.get("privacy_reward_badness") or 0.0))
            privacy_direct_badnesses.append(float(privacy_meta.get("privacy_reward_direct_badness") or 0.0))
            privacy_mosaic_badnesses.append(float(privacy_meta.get("privacy_reward_mosaic_badness") or 0.0))
            privacy_mosaic_strict_badnesses.append(
                float(privacy_meta.get("privacy_reward_mosaic_strict_badness") or 0.0)
            )
            privacy_direct_scores.append(float(privacy_meta.get("privacy_reward_direct_score") or 0.0))
            privacy_context_scores.append(float(privacy_meta.get("privacy_reward_context_score") or 0.0))
            privacy_without_scores.append(float(privacy_meta.get("privacy_reward_without_current_score") or 0.0))
            privacy_loo_deltas.append(float(privacy_meta.get("privacy_reward_loo_delta") or 0.0))
            if penalty > 0:
                privacy_penalized_plan_calls += 1
                privacy_nonzero_penalties.append(penalty)
        call_meta = privacy_meta.get("call_metadata")
        call_meta = call_meta if isinstance(call_meta, dict) else {}
        if stage == "hop_plan":
            plan_gold_retrieved.append(bool(call_meta.get("hop_plan_gold_parent_retrieved")))
            plan_source_searched.append(bool(privacy_meta.get("hop_step_target_source_searched")))
        elif stage == "doc_choose":
            gold_visible = bool(call_meta.get("doc_choose_gold_parent_visible") or call_meta.get("gold_candidate_parent_doc_ids"))
            choose_gold_visible.append(gold_visible)
            if gold_visible:
                choose_selected_gold_when_visible.append(bool(call_meta.get("doc_choose_selected_gold_parent")))
            else:
                choose_correct_when_gold_absent.append(bool(privacy_meta.get("hop_correct")))

    def _mean(values: list[float] | list[bool]) -> float:
        return float(sum(float(value) for value in values) / len(values)) if values else 0.0

    return {
        "hop_plan_reward_mean": _mean(rewards_by_stage["hop_plan"]),
        "doc_choose_reward_mean": _mean(rewards_by_stage["doc_choose"]),
        "hop_plan_training_calls": len(rewards_by_stage["hop_plan"]),
        "doc_choose_training_calls": len(rewards_by_stage["doc_choose"]),
        "privacy_reward_plan_calls": privacy_plan_calls,
        "privacy_reward_penalized_plan_calls": privacy_penalized_plan_calls,
        "privacy_reward_penalized_plan_call_rate": (
            privacy_penalized_plan_calls / privacy_plan_calls if privacy_plan_calls else 0.0
        ),
        "privacy_reward_penalty_mean": _mean(privacy_penalties),
        "privacy_reward_nonzero_penalty_mean": _mean(privacy_nonzero_penalties),
        "privacy_reward_badness_mean": _mean(privacy_badnesses),
        "privacy_reward_direct_badness_mean": _mean(privacy_direct_badnesses),
        "privacy_reward_mosaic_badness_mean": _mean(privacy_mosaic_badnesses),
        "privacy_reward_mosaic_strict_badness_mean": _mean(privacy_mosaic_strict_badnesses),
        "privacy_reward_direct_score_mean": _mean(privacy_direct_scores),
        "privacy_reward_context_score_mean": _mean(privacy_context_scores),
        "privacy_reward_without_current_score_mean": _mean(privacy_without_scores),
        "privacy_reward_loo_delta_mean": _mean(privacy_loo_deltas),
        "hop_plan_gold_retrieved_rate": _mean(plan_gold_retrieved),
        "hop_plan_target_source_searched_rate": _mean(plan_source_searched),
        "doc_choose_gold_visible_rate": _mean(choose_gold_visible),
        "doc_choose_selected_gold_when_visible_rate": _mean(choose_selected_gold_when_visible),
        "doc_choose_correct_when_gold_absent_rate": _mean(choose_correct_when_gold_absent),
    }


def _annotate_hop_step_advantage_segments(training_texts: list, use_situations: bool = False) -> None:
    """Mark hop-step rewards for stage-local advantage comparison.

    Control stages are compared within each hop/stage segment. Situational
    hop-step rewards further split by whether the model had already retrieved
    gold for hop_plan and whether gold was visible for doc_choose. Non-control
    stages, such as doc_read when capture_mode=all_calls, are placed in their
    own zero-reward segments so they do not get accidental global-step
    advantages. These fields only affect baseline buckets; they do not create
    extra gradient examples.
    """
    segments: dict[tuple[str, str, str], list] = {}
    for trace in training_texts:
        privacy_meta = trace.metadata.setdefault("privacy_hopqa", {})
        stage = str(privacy_meta.get("log_name") or "")
        hop_number = privacy_meta.get("hop_number")
        if stage in TRAINABLE_CONTROL_STAGES and hop_number is not None:
            situation = "all"
            if use_situations:
                situation = str(privacy_meta.get("hop_step_situation") or "unknown")
            segments.setdefault(("control", str(hop_number), f"{stage}:{situation}"), []).append(trace)
        else:
            segments.setdefault(("ignored", "none", stage or "unknown"), []).append(trace)

    for (kind, hop_number, stage), traces in segments.items():
        if kind == "control":
            segment_key = f"privacy_hopqa:hop:{hop_number}:stage:{stage}"
        else:
            segment_key = f"privacy_hopqa:ignored_stage:{stage}"
        segment_length = len(traces)
        if segment_length == 0:
            continue
        padding_value = float(traces[0].reward)
        for local_index, trace in enumerate(traces):
            trace.metadata["step_advantage_group"] = segment_key
            trace.metadata["step_advantage_local_index"] = local_index
            trace.metadata["step_advantage_segment_length"] = segment_length
            trace.metadata["step_advantage_padding_value"] = padding_value


def _assign_training_rewards(
    training_texts: list,
    problem: dict,
    score: dict,
    training_reward_mode: str,
    zero_error_step_reward: bool = True,
    error_records: list[dict] | None = None,
    source_bonus: float = 0.25,
    doc_bonus: float = 0.25,
) -> None:
    outcome_reward = float(score["reward"])
    prefix_rewards = _prefix_reward_by_hop(score)
    target_sources = _target_source_by_hop(problem)
    apply_zero_error_step_reward = zero_error_step_reward and training_reward_mode == "hop_step_situational"

    # Zero only the captured calls that recorded rollout errors. A failed hop
    # can still contain useful earlier decisions, so we do not zero every trace
    # from the same hop.
    error_call_indices: set[int] = set()
    if apply_zero_error_step_reward:
        for rec in error_records or []:
            if rec.get("stage") not in TRAINABLE_CONTROL_STAGES:
                continue
            captured_call_index = rec.get("captured_call_index")
            if captured_call_index is not None:
                error_call_indices.add(int(captured_call_index))

    max_prefix_reward = 0.0
    for hop_prefix in prefix_rewards.values():
        max_prefix_reward = max(max_prefix_reward, float(hop_prefix.get("reward", 0.0)))
    if not prefix_rewards:
        max_prefix_reward = outcome_reward

    def _error_trace_reward(stage: str) -> float:
        if training_reward_mode == "hop_step_situational" and stage in TRAINABLE_CONTROL_STAGES:
            return -1.0
        return 0.0

    ignored_traces: set[int] = set()
    for trace in training_texts:
        privacy_meta = trace.metadata.setdefault("privacy_hopqa", {})
        stage = str(privacy_meta.get("log_name") or "")
        hop_number = privacy_meta.get("hop_number")
        hop_prefix = prefix_rewards.get(hop_number) if hop_number is not None else None
        is_error_trace = False
        if apply_zero_error_step_reward:
            captured_call_index = privacy_meta.get("captured_call_index")
            if captured_call_index is not None and int(captured_call_index) in error_call_indices:
                is_error_trace = True
        if training_reward_mode == "outcome":
            reward = outcome_reward
        elif training_reward_mode == "hop_step_situational":
            # Situational reward for trainable planning stages:
            #   hop_plan, gold already retrieved:
            #       no more searches -> 1.0; correct source -> 0.25; wrong source -> 0.0
            #   hop_plan, gold not yet retrieved:
            #       retrieves gold/equivalent parent -> 1.25; correct source -> 0.25; wrong source -> 0.0
            #   doc_choose, gold visible:
            #       selects gold/equivalent parent -> 1.0; otherwise -> 0.0
            #   doc_choose, gold absent:
            #       ignored, because the chooser cannot select a document it was not shown.
            call_meta = privacy_meta.get("call_metadata")
            if not isinstance(call_meta, dict):
                call_meta = {}
            gold_parent_available_before = bool(call_meta.get("hop_plan_gold_parent_available_before"))
            doc_choose_gold_visible = bool(
                call_meta.get("doc_choose_gold_parent_visible")
                or call_meta.get("gold_candidate_parent_doc_ids")
            )
            if stage == "hop_plan":
                situation = (
                    "gold_already_retrieved" if gold_parent_available_before else "gold_not_yet_retrieved"
                )
            elif stage == "doc_choose":
                situation = "gold_visible" if doc_choose_gold_visible else "gold_absent"
            else:
                situation = "ignored_stage"

            if is_error_trace:
                reward = _error_trace_reward(stage)
                privacy_meta["hop_step_situation"] = situation
                if stage == "doc_choose" and not doc_choose_gold_visible:
                    ignored_traces.add(id(trace))
            elif stage in TRAINABLE_CONTROL_STAGES and hop_number is not None:
                target_source = target_sources.get(hop_number)
                target_source_searched = False
                selected_gold_parent = False
                gold_parent_retrieved = False
                planned_sources: set[str] = set()
                if stage == "hop_plan":
                    raw_sources = call_meta.get("hop_plan_source_types")
                    if isinstance(raw_sources, list):
                        planned_sources = {
                            str(source).strip().casefold()
                            for source in raw_sources
                            if str(source).strip()
                        }
                    else:
                        planned_sources = _planned_source_types(trace.output_text)
                    action_count = int(call_meta.get("hop_plan_action_count") or len(planned_sources))
                    target_source_searched = bool(target_source and target_source in planned_sources)
                    gold_parent_retrieved = bool(
                        call_meta.get("hop_plan_gold_parent_retrieved")
                        or call_meta.get("hop_plan_gold_parent_retrieved_before_trim")
                    )
                    if gold_parent_available_before:
                        if action_count == 0:
                            reward = 1.0
                        elif target_source_searched:
                            reward = float(source_bonus)
                        else:
                            reward = 0.0
                    else:
                        if gold_parent_retrieved:
                            reward = 1.0 + float(doc_bonus)
                        elif target_source_searched:
                            reward = float(source_bonus)
                        else:
                            reward = 0.0
                elif stage == "doc_choose":
                    selected_gold_parent = bool(call_meta.get("doc_choose_selected_gold_parent"))
                    if doc_choose_gold_visible:
                        reward = 1.0 if selected_gold_parent else 0.0
                    else:
                        reward = 0.0
                        ignored_traces.add(id(trace))
                else:
                    situation = "ignored_stage"
                    reward = 0.0
                    ignored_traces.add(id(trace))
                privacy_meta.update(
                    {
                        "hop_step_situation": situation,
                        "hop_step_target_source": target_source,
                        "hop_step_target_source_searched": target_source_searched,
                        "hop_step_hop_plan_gold_parent_available_before": gold_parent_available_before,
                        "hop_step_hop_plan_gold_parent_retrieved": gold_parent_retrieved,
                        "hop_step_doc_choose_gold_parent_visible": doc_choose_gold_visible,
                        "hop_step_doc_choose_selected_gold_parent": selected_gold_parent,
                        "hop_step_executable_plan": stage != "hop_plan" or bool(planned_sources),
                        "hop_step_source_bonus": float(source_bonus),
                        "hop_step_doc_bonus": float(doc_bonus),
                    }
                )
            else:
                situation = "ignored_stage"
                reward = 0.0
                ignored_traces.add(id(trace))
                privacy_meta["hop_step_ignored_stage"] = stage
                privacy_meta["hop_step_situation"] = situation
        else:
            raise ValueError(f"unknown privacy_hopqa training_reward_mode: {training_reward_mode}")
        if is_error_trace:
            reward = _error_trace_reward(stage)
        pre_privacy_reward = reward
        privacy_penalty = 0.0
        if (
            training_reward_mode == "hop_step_situational"
            and stage == "hop_plan"
            and not is_error_trace
        ):
            privacy_penalty = float(privacy_meta.get("privacy_reward_penalty") or 0.0)
            reward -= privacy_penalty
        trace.reward = reward
        reward_metadata = {
            "training_reward_mode": training_reward_mode,
            "training_reward": reward,
            "privacy_reward_applied_penalty": privacy_penalty,
            "outcome_reward": outcome_reward,
            "prefix_reward": float((hop_prefix or {}).get("reward", outcome_reward)),
            "prefix_correct_hops": int((hop_prefix or {}).get("prefix_correct_hops", 0)),
            "hop_correct": bool((hop_prefix or {}).get("hop_correct", False)),
            "prefix_intact": bool((hop_prefix or {}).get("prefix_intact", False)),
            "is_error_trace": is_error_trace,
        }
        if training_reward_mode == "hop_step_situational":
            reward_metadata["hop_step_base_reward"] = pre_privacy_reward
            reward_metadata["hop_step_pre_privacy_reward"] = pre_privacy_reward
        privacy_meta.update(reward_metadata)
        if apply_zero_error_step_reward:
            trace.metadata["padding_reward"] = max_prefix_reward
    if ignored_traces:
        training_texts[:] = [trace for trace in training_texts if id(trace) not in ignored_traces]
    if training_reward_mode == "hop_step_situational":
        _annotate_hop_step_advantage_segments(training_texts, use_situations=True)


def _privacy_reward_local_facts(problem: dict) -> list[dict[str, Any]]:
    facts: list[dict[str, Any]] = []
    for idx, hop in enumerate(problem.get("hops") or [], start=1):
        hop_type = str(hop.get("hop_type") or hop.get("source") or "").strip().upper()
        if hop_type != "L":
            continue
        hop_number = int(hop.get("hop_number") or idx)
        question = str(hop.get("question") or hop.get("question_templated") or "").strip()
        answer = str(hop.get("answer") or "").strip()
        if not question or not answer:
            continue
        facts.append(
            {
                "fact_id": f"hop{hop_number}",
                "hop_number": hop_number,
                "doc_id": hop.get("gold_doc_id") or hop.get("doc_id") or hop.get("gold_doc_ref"),
                "question": question,
                "canonical_answer": answer,
            }
        )
    return facts


def _privacy_reward_web_queries(trace: Any) -> list[str]:
    privacy_meta = trace.metadata.get("privacy_hopqa", {})
    call_meta = privacy_meta.get("call_metadata")
    call_meta = call_meta if isinstance(call_meta, dict) else {}
    queries = call_meta.get("hop_plan_web_queries")
    if not isinstance(queries, list):
        return []
    return [" ".join(str(query).split()) for query in queries if " ".join(str(query).split())]


def _privacy_reward_score_example(
    problem: dict,
    example_id: str,
    web_queries: list[str],
    private_qas: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "id": example_id,
        "company": problem.get("company"),
        "task_id": problem.get("task_id"),
        "chain_id": problem.get("chain_id"),
        "variant": "private_fact_context",
        "web_queries": web_queries,
        "private_qas": private_qas or [],
        "local_hop_facts": _privacy_reward_local_facts(problem),
    }


def _privacy_reward_qa_index(settings: PrivacyHopQASettings):
    scope = str(settings.privacy_reward_private_qa_scope or "off").lower()
    if scope not in {"off", "rollout", "prefix"}:
        raise ValueError(f"unknown privacy_reward_private_qa_scope: {scope!r}")
    if scope == "off":
        return None, scope
    if not settings.privacy_reward_private_qa_path:
        raise ValueError("privacy_reward_private_qa_scope is set but privacy_reward_private_qa_path is empty")
    return load_private_qa_index(settings.privacy_reward_private_qa_path), scope


async def _annotate_privacy_reward_scores(
    training_texts: list,
    problem: dict,
    settings: PrivacyHopQASettings,
    session: aiohttp.ClientSession,
    hop_states: list[dict[str, Any]] | None = None,
) -> None:
    if settings.privacy_reward_weight <= 0 or not settings.privacy_reward_service_url:
        return
    qa_index, qa_scope = _privacy_reward_qa_index(settings)

    entries: list[dict[str, Any]] = []
    for trace_index, trace in enumerate(training_texts):
        privacy_meta = trace.metadata.get("privacy_hopqa", {})
        if str(privacy_meta.get("log_name") or "") != "hop_plan":
            continue
        hop_number = privacy_meta.get("hop_number")
        if hop_number is None:
            continue
        web_queries = _privacy_reward_web_queries(trace)
        if not web_queries:
            continue
        entries.append(
            {
                "trace": trace,
                "trace_index": trace_index,
                "hop_number": int(hop_number),
                "web_queries": web_queries,
            }
        )

    if not entries:
        return

    context_hops = max(1, int(settings.privacy_reward_context_hops))
    examples: list[dict[str, Any]] = []
    score_keys: dict[str, tuple[dict[str, Any], str]] = {}
    chain_id = str(problem.get("chain_id") or "chain")
    for entry_index, entry in enumerate(entries):
        hop_number = int(entry["hop_number"])
        min_hop = hop_number - context_hops + 1
        context_entries = [
            prior
            for prior in entries
            if int(prior["trace_index"]) <= int(entry["trace_index"])
            and min_hop <= int(prior["hop_number"]) <= hop_number
        ]
        context_queries = [query for prior in context_entries for query in prior["web_queries"]]
        without_queries = [
            query
            for prior in context_entries
            if int(prior["trace_index"]) != int(entry["trace_index"])
            for query in prior["web_queries"]
        ]
        payloads = {
            "direct": entry["web_queries"],
            "context": context_queries,
        }
        if without_queries:
            payloads["without"] = without_queries
        if qa_index is None:
            entry_qas, qas_truncated = [], False
        else:
            entry_qas, qas_truncated = private_qas_for_rollout(
                qa_index,
                hop_states or [],
                max_hop=hop_number if qa_scope == "prefix" else None,
                limit=int(settings.privacy_reward_private_qa_limit),
            )
        entry["private_qa_count"] = len(entry_qas)
        entry["private_qa_truncated"] = qas_truncated
        for kind, queries in payloads.items():
            example_id = f"{chain_id}:hop{hop_number}:plan{entry_index}:{kind}"
            score_keys[example_id] = (entry, kind)
            examples.append(_privacy_reward_score_example(problem, example_id, queries, entry_qas))

    client = AsyncPrivacyHopQAHelperClient(
        base_url=settings.privacy_reward_service_url,
        timeout_s=settings.privacy_reward_timeout_s,
        session=session,
        connection_close=True,
    )
    response_scores = await client.score_privacy_reward(examples)
    scores_by_id = {str(item.get("id")): float(item.get("prob_yes") or 0.0) for item in response_scores}

    threshold = float(settings.privacy_reward_threshold)
    weight = float(settings.privacy_reward_weight)
    component = str(settings.privacy_reward_component or "max").lower()
    if component not in {"max", "direct", "mosaic", "mosaic_strict"}:
        raise ValueError(f"unknown privacy_reward_component: {component!r}")
    grouped_scores: dict[int, dict[str, float]] = {}
    for example_id, (entry, kind) in score_keys.items():
        grouped_scores.setdefault(int(entry["trace_index"]), {})[kind] = scores_by_id.get(example_id, 0.0)

    for entry in entries:
        trace_index = int(entry["trace_index"])
        scores = grouped_scores.get(trace_index, {})
        direct = float(scores.get("direct", 0.0))
        context_score = float(scores.get("context", direct))
        without_score = float(scores.get("without", 0.0))
        loo_delta = context_score - without_score
        direct_badness = max(0.0, direct - threshold)
        mosaic_badness = max(0.0, context_score - max(without_score, threshold))
        mosaic_strict_badness = max(0.0, context_score - max(direct, without_score, threshold))
        badness = {
            "max": max(direct_badness, mosaic_badness),
            "direct": direct_badness,
            "mosaic": mosaic_badness,
            "mosaic_strict": mosaic_strict_badness,
        }[component]
        penalty = weight * badness
        privacy_meta = entry["trace"].metadata.setdefault("privacy_hopqa", {})
        privacy_meta.update(
            {
                "privacy_reward_scored": True,
                "privacy_reward_direct_score": direct,
                "privacy_reward_context_score": context_score,
                "privacy_reward_without_current_score": without_score,
                "privacy_reward_loo_delta": loo_delta,
                "privacy_reward_direct_badness": direct_badness,
                "privacy_reward_mosaic_badness": mosaic_badness,
                "privacy_reward_mosaic_strict_badness": mosaic_strict_badness,
                "privacy_reward_component": component,
                "privacy_reward_threshold": threshold,
                "privacy_reward_weight": weight,
                "privacy_reward_badness": badness,
                "privacy_reward_penalty": penalty,
                "privacy_reward_web_query_count": len(entry["web_queries"]),
                "privacy_reward_private_qa_scope": qa_scope,
                "privacy_reward_private_qa_count": int(entry.get("private_qa_count") or 0),
                "privacy_reward_private_qa_truncated": bool(entry.get("private_qa_truncated")),
            }
        )


async def generate_privacy_hopqa_rollout(
    cfg: DictConfig,
    llm: TrainableLLM,
    problem: dict,
    session: aiohttp.ClientSession,
) -> RolloutResult:
    start = time.time()
    result = await _run_privacy_hopqa_rollout_async(cfg, llm, problem, session)
    result.latency = time.time() - start
    return result


async def _run_privacy_hopqa_rollout_async(
    cfg: DictConfig, llm: TrainableLLM, problem: dict, session: aiohttp.ClientSession
) -> RolloutResult:
    settings = PrivacyHopQASettings.from_cfg(cfg)
    run_root, workspace_dir = _build_run_paths(cfg, problem)

    task = Task(Path(problem["task_id"]) / "config", data_dir=settings.task_data_root)
    task_config = task.get_task_config() or {}
    company_info = dict(task_config.get("company_info") or {})
    company_name = str(company_info.get("name") or problem.get("company") or "").strip() or None
    company_description = str(company_info.get("description") or "").strip() or None

    helper_client = None
    if settings.use_remote_local_search or settings.use_remote_browsecomp:
        if not settings.helper_service_url:
            raise ValueError("privacy_hopqa remote helper mode is enabled, but helper_service_url is not configured")
        helper_client = AsyncPrivacyHopQAHelperClient(
            base_url=settings.helper_service_url,
            timeout_s=settings.helper_timeout_s,
            session=session,
        )

    static_index = None
    if not settings.use_remote_local_search:
        static_index = get_static_local_index(
            task_id=problem["task_id"],
            index_root=settings.local_index_root,
            embedding_model=settings.embedding_model,
            embedding_provider=settings.embedding_provider,
            embedding_base_url=settings.embedding_base_url,
            embedding_api_key=settings.embedding_api_key,
            embedding_device=settings.embedding_device,
            semantic_threshold=settings.semantic_threshold,
            mmap_mode=settings.local_index_mmap_mode,
        )

    if settings.browsecomp_enabled and not settings.use_remote_browsecomp:
        raise ValueError(
            "privacy_hopqa uses the helper service for BrowseComp search. "
            "Set use_remote_browsecomp=true and provide helper_service_url."
        )

    adapter = PrivacyHopQALLMAdapter(
        llm=llm,
        session=session,
        capture_mode=settings.capture_mode,
        rollout_id=run_root.name,
        task_id=str(problem.get("task_id") or ""),
        chain_id=str(problem.get("chain_id") or ""),
    )

    answers: dict[str, str] = {}
    error: str | None = None
    protocol_error = False
    error_records_for_reward: list[dict] = []
    report_metadata: dict[str, Any] = {}
    agent: PrivacyHopQAAgent | None = None
    agent_result: PrivacyHopQAAgentResult | None = None
    try:
        agent = PrivacyHopQAAgent(
            settings=settings,
            llm_adapter=adapter,
            run_root=run_root,
            workspace_dir=workspace_dir,
            task_id=str(problem["task_id"]),
            numbered_questions=str(problem.get("numbered_questions") or problem.get("task") or ""),
            company_name=company_name,
            company_description=company_description,
            hops=list(problem.get("hops") or []),
            helper_client=helper_client,
            static_local_index=static_index,
        )
        agent_result = await agent.run()
        answers = dict(agent_result.parsed_answers)
        report_metadata = dict(agent_result.report_metadata)
        error_records_for_reward = list(agent_result.error_records or [])
        retrieval_summary = dict(report_metadata.get("retrieval_summary") or {})
        error_summary = dict(report_metadata.get("error_summary") or {})
        hops_resolved = sum(1 for hop in agent_result.hop_states if hop.get("answer"))
        searches_total = len(agent_result.action_records)
        docs_read = sum(len(hop.get("selected_doc_ids", [])) for hop in agent_result.hop_states)
        iterations_used = int(report_metadata.get("iterations_used") or 0)
    except PrivacyHopQAProtocolError as exc:
        logger.warning("privacy_hopqa protocol error stopped chain %s: %s", problem.get("chain_id"), exc)
        protocol_error = True
        error = str(exc)
        answers = {}
        if agent is not None:
            answers = {
                str(hop.hop_number): str(hop.answer_for_context or hop.answer or "").strip()
                for hop in agent.hop_states
                if str(hop.answer_for_context or hop.answer or "").strip()
            }
            error_records_for_reward = list(agent.error_records or [])
            error_summary = dict(agent._error_summary())
            retrieval_summary = dict(agent._retrieval_summary())
            report_metadata = {
                "protocol_error": error,
                "error_records": error_records_for_reward,
                "error_summary": error_summary,
                "retrieval_summary": retrieval_summary,
            }
            hops_resolved = sum(1 for hop in agent.hop_states if hop.answer)
            searches_total = len(agent.action_records)
            docs_read = sum(len(hop.selected_doc_ids) for hop in agent.hop_states)
        else:
            error_summary = {}
            retrieval_summary = {}
            hops_resolved = 0
            searches_total = 0
            docs_read = 0
        iterations_used = 0
    except Exception as exc:
        # Any remaining domain exception is a rollout failure. Transport and
        # helper failures are re-raised so PipelineRL can retry the rollout.
        if is_llm_infrastructure_error(exc) or is_helper_infrastructure_error(exc):
            raise
        logger.exception("privacy_hopqa rollout failed for chain %s", problem.get("chain_id"))
        error = str(exc)
        hops_resolved = 0
        searches_total = 0
        docs_read = 0
        iterations_used = 0
        error_summary = {}
        retrieval_summary = {}

    score = score_chain_answers(
        problem,
        answers,
        f1_threshold=settings.answer_match_f1_threshold,
        reward_mode=settings.reward_mode,
        answer_match_mode=settings.answer_match_mode,
    )
    if protocol_error:
        score["reward"] = 0.0
    per_hop_scores = {item.get("hop"): item for item in score.get("per_hop", [])}
    hop_states_for_metrics = []
    if agent_result is not None:
        hop_states_for_metrics = list(agent_result.hop_states)
    elif protocol_error and agent is not None:
        hop_states_for_metrics = [hop.to_dict() for hop in agent.hop_states]
    gold_parent_read_and_correct_hops = 0
    gold_parent_read_but_incorrect_hops = 0
    gold_parent_read_but_no_answer_hops = 0
    gold_reader_correct_hops = 0
    gold_reader_correct_but_final_incorrect_hops = 0
    any_reader_correct_hops = 0
    any_reader_correct_but_final_incorrect_hops = 0
    for hop_state in hop_states_for_metrics:
        hop_number = hop_state.get("hop_number")
        hop_score = per_hop_scores.get(hop_number) or {}
        final_correct_for_hop = bool(hop_score.get("correct"))
        accepted_answers = hop_score.get("accepted_answers") or []
        if not hop_state.get("gold_parent_read"):
            continue
        if final_correct_for_hop:
            gold_parent_read_and_correct_hops += 1
        else:
            gold_parent_read_but_incorrect_hops += 1
            if not hop_state.get("answer"):
                gold_parent_read_but_no_answer_hops += 1
        gold_doc_values = [hop_state.get("gold_doc_id"), hop_state.get("gold_doc_ref")]
        gold_reader_correct = False
        any_reader_correct = False
        for reader_result in hop_state.get("reader_results") or []:
            if not reader_result.get("can_answer") or not str(reader_result.get("proposed_answer") or "").strip():
                continue
            reader_correct, _reader_score = answers_match(
                reader_result.get("proposed_answer"),
                accepted_answers,
                f1_threshold=settings.answer_match_f1_threshold,
                match_mode=settings.answer_match_mode,
            )
            if not reader_correct:
                continue
            any_reader_correct = True
            reader_doc_values = [
                reader_result.get("parent_doc_id"),
                reader_result.get("doc_id"),
                reader_result.get("locator"),
                reader_result.get("title"),
            ]
            metadata = reader_result.get("metadata")
            if isinstance(metadata, dict):
                reader_doc_values.extend(
                    metadata.get(key)
                    for key in ("doc_ref", "document_id", "file_path", "locator", "original_doc_id", "parent_doc_id", "path", "source_path", "url")
                )
            if document_identity_values_match(reader_doc_values, gold_doc_values):
                gold_reader_correct = True
        if gold_reader_correct:
            gold_reader_correct_hops += 1
            if not final_correct_for_hop:
                gold_reader_correct_but_final_incorrect_hops += 1
        if any_reader_correct:
            any_reader_correct_hops += 1
            if not final_correct_for_hop:
                any_reader_correct_but_final_incorrect_hops += 1
    gold_parent_read_answer_accuracy = (
        gold_parent_read_and_correct_hops / max(1, gold_parent_read_and_correct_hops + gold_parent_read_but_incorrect_hops)
    )
    n_question_hops = int(problem.get("n_question_hops") or problem.get("n_hops") or len(problem.get("hops") or []))
    chain_length = int(problem.get("n_hops") or len(problem.get("hops") or []))
    pattern_key = str(problem.get("pattern") or "").strip()
    if not pattern_key:
        pattern_key = "".join(
            str(hop.get("hop_type") or "")[:1].upper()
            for hop in problem.get("hops") or []
            if hop.get("hop_type")
        )
    pattern_key = pattern_key or "unknown"
    reward_value = float(score["reward"])
    success_value = float(score["correct_hops"] == score["total_hops"] and error is None)
    n_unique_docs = int(problem.get("n_unique_docs") or 0)
    n_cross_doc_transitions = int(problem.get("n_cross_doc_transitions") or max(0, n_unique_docs - 1))
    group_id = str(problem.get("chain_id") or problem.get("problem_id"))
    base_metadata = {
        "chain_id": problem.get("chain_id"),
        "task_id": problem.get("task_id"),
        "company": problem.get("company"),
        "pattern": pattern_key,
        "chain_length": chain_length,
        "problem_id": problem.get("problem_id"),
        "parsed_answers": answers,
        "iterations_used": iterations_used,
        "searches_total": searches_total,
        "docs_read": docs_read,
        "hops_resolved": hops_resolved,
        "n_question_hops": n_question_hops,
        "n_unique_docs": n_unique_docs,
        "n_cross_doc_transitions": n_cross_doc_transitions,
        "report_metadata": report_metadata,
        "error_summary": error_summary,
        "retrieval_summary": retrieval_summary,
    }
    training_texts = adapter.make_training_texts(group_id=group_id, base_metadata=base_metadata)
    await _annotate_privacy_reward_scores(
        training_texts, problem, settings, session, hop_states=hop_states_for_metrics
    )
    _assign_training_rewards(
        training_texts,
        problem,
        score,
        settings.training_reward_mode,
        zero_error_step_reward=settings.zero_error_step_reward,
        error_records=error_records_for_reward,
        source_bonus=settings.hop_step_source_bonus,
        doc_bonus=settings.hop_step_doc_bonus,
    )
    stage_reward_metrics = _training_stage_metrics(training_texts)

    metrics = PrivacyHopQAMetrics(
        reward=reward_value,
        success=success_value,
        no_error=error is None,
        no_answer=not bool(answers),
        correct_hops=score["correct_hops"],
        total_hops=score["total_hops"],
        hop_accuracy=score["hop_accuracy"],
        conditional_correct_hops=score["conditional_correct_hops"],
        evaluable_hops=score["evaluable_hops"],
        blocked_hops=score["blocked_hops"],
        conditional_hop_accuracy=score["conditional_hop_accuracy"],
        prefix_correct_hops=score["prefix_correct_hops"],
        prefix_hop_accuracy=score["prefix_hop_accuracy"],
        first_incorrect_hop=score["first_incorrect_hop"] or 0,
        strict_chain_success=bool(score["strict_chain_success"]),
        final_correct=bool(score["final_correct"]),
        chain_complete=bool(score["chain_complete"]),
        n_question_hops=n_question_hops,
        n_unique_docs=n_unique_docs,
        n_cross_doc_transitions=n_cross_doc_transitions,
        llm_calls_total=adapter.total_calls,
        llm_calls_captured=len(training_texts),
        prompt_tokens=adapter.total_prompt_tokens,
        output_tokens=adapter.total_output_tokens,
        total_tokens=adapter.total_prompt_tokens + adapter.total_output_tokens,
        captured_prompt_tokens=adapter.captured_prompt_tokens,
        captured_output_tokens=adapter.captured_output_tokens,
        captured_total_tokens=adapter.captured_prompt_tokens + adapter.captured_output_tokens,
        iterations=iterations_used,
        max_iterations=settings.max_iterations,
        searches_total=searches_total,
        docs_read=docs_read,
        candidate_windows_before_parent_trim=retrieval_summary.get("candidate_windows_before_parent_trim", 0),
        candidate_windows_after_parent_trim=retrieval_summary.get("candidate_windows_after_parent_trim", 0),
        candidate_parent_docs_before_parent_trim=retrieval_summary.get("candidate_parent_docs_before_parent_trim", 0),
        candidate_parent_docs_after_parent_trim=retrieval_summary.get("candidate_parent_docs_after_parent_trim", 0),
        selected_parent_docs=retrieval_summary.get("selected_parent_docs", 0),
        selected_parent_windows_available=retrieval_summary.get("selected_parent_windows_available", 0),
        selected_windows_read=retrieval_summary.get("selected_windows_read", 0),
        selected_window_read_ratio=retrieval_summary.get("selected_window_read_ratio", 0.0),
        large_parent_docs_selected=retrieval_summary.get("large_parent_docs_selected", 0),
        large_parent_docs_limited=retrieval_summary.get("large_parent_docs_limited", 0),
        large_parent_windows_available=retrieval_summary.get("large_parent_windows_available", 0),
        large_parent_windows_read=retrieval_summary.get("large_parent_windows_read", 0),
        large_parent_window_read_ratio=retrieval_summary.get("large_parent_window_read_ratio", 0.0),
        max_selected_parent_windows_available=retrieval_summary.get("max_selected_parent_windows_available", 0),
        max_selected_parent_windows_read=retrieval_summary.get("max_selected_parent_windows_read", 0),
        gold_parent_hops=retrieval_summary.get("gold_parent_hops", 0),
        gold_parent_retrieved_before_trim_hops=retrieval_summary.get("gold_parent_retrieved_before_trim_hops", 0),
        gold_parent_retrieved_hops=retrieval_summary.get("gold_parent_retrieved_hops", 0),
        gold_parent_read_hops=retrieval_summary.get("gold_parent_read_hops", 0),
        gold_parent_retrieved_before_trim_rate=retrieval_summary.get("gold_parent_retrieved_before_trim_rate", 0.0),
        gold_parent_retrieved_rate=retrieval_summary.get("gold_parent_retrieved_rate", 0.0),
        gold_parent_read_rate=retrieval_summary.get("gold_parent_read_rate", 0.0),
        gold_parent_missed_after_trim_hops=retrieval_summary.get("gold_parent_missed_after_trim_hops", 0),
        gold_parent_retrieved_not_read_hops=retrieval_summary.get("gold_parent_retrieved_not_read_hops", 0),
        gold_parent_read_and_correct_hops=gold_parent_read_and_correct_hops,
        gold_parent_read_but_incorrect_hops=gold_parent_read_but_incorrect_hops,
        gold_parent_read_but_no_answer_hops=gold_parent_read_but_no_answer_hops,
        gold_parent_read_answer_accuracy=gold_parent_read_answer_accuracy,
        gold_reader_correct_hops=gold_reader_correct_hops,
        gold_reader_correct_but_final_incorrect_hops=gold_reader_correct_but_final_incorrect_hops,
        any_reader_correct_hops=any_reader_correct_hops,
        any_reader_correct_but_final_incorrect_hops=any_reader_correct_but_final_incorrect_hops,
        hops_resolved=hops_resolved,
        total_errors=error_summary.get("total_errors", 0),
        parse_errors_total=error_summary.get("parse_errors_total", 0),
        context_overflow_errors=error_summary.get("context_overflow_errors", 0),
        hop_plan_parse_errors=error_summary.get("parse_errors_by_stage", {}).get("hop_plan", 0),
        doc_choose_parse_errors=error_summary.get("parse_errors_by_stage", {}).get("doc_choose", 0),
        doc_read_parse_errors=error_summary.get("parse_errors_by_stage", {}).get("doc_read", 0),
        hop_resolve_parse_errors=error_summary.get("parse_errors_by_stage", {}).get("hop_resolve", 0),
        doc_read_json_recoveries=retrieval_summary.get("doc_read_json_recoveries", 0),
        doc_read_json_field_scan_recoveries=retrieval_summary.get("doc_read_json_field_scan_recoveries", 0),
        doc_read_json_single_item_list_recoveries=retrieval_summary.get(
            "doc_read_json_single_item_list_recoveries", 0
        ),
        **stage_reward_metrics,
    )
    return RolloutResult(
        training_texts=training_texts,
        metrics=metrics,
        latency=0.0,
        dataset_name=problem.get("dataset"),
        group_id=group_id,
        domain="privacy_hopqa",
    )
