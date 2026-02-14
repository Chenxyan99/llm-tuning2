from __future__ import annotations

import json
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple


def read_jsonl(path: str | Path) -> Iterator[Dict[str, Any]]:
    p = Path(path)
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def _json_default_serializer(obj: Any) -> str:
    try:
        return str(obj)
    except Exception:
        return repr(obj)


def normalize_messages_for_render(messages: Any) -> Optional[List[Dict[str, Any]]]:
    """Normalize messages to the subset of roles supported by Qwen chat template.

    Mirrors the training-time normalization logic in finetune_sft_ce_baseline.py.
    """

    if not isinstance(messages, list):
        return None
    normalized: List[Dict[str, Any]] = []
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        if not isinstance(role, str) or role not in ("system", "user", "assistant", "tool"):
            continue
        name = msg.get("name")
        content = msg.get("content")
        if not isinstance(content, str):
            content = None

        if content is None and role == "assistant" and isinstance(msg.get("function_call"), dict):
            content = json.dumps(
                {"function_call": msg.get("function_call")},
                ensure_ascii=False,
                default=_json_default_serializer,
            )
        elif content is None and role == "tool":
            obs = msg.get("observation")
            if isinstance(obs, str):
                content = obs
            else:
                content = (
                    json.dumps(obs, ensure_ascii=False, default=_json_default_serializer)
                    if obs is not None
                    else ""
                )
        elif content is None:
            content = "" if msg.get("content") is None else str(msg.get("content"))

        nm: Dict[str, Any] = {"role": role, "content": content}
        if role == "tool" and isinstance(name, str) and name:
            nm["name"] = name
        normalized.append(nm)
    return normalized


def find_last_assistant_index(messages: List[Dict[str, Any]]) -> Optional[int]:
    for i in range(len(messages) - 1, -1, -1):
        msg = messages[i]
        if msg.get("role") == "assistant" and isinstance(msg.get("content"), str) and msg["content"].strip():
            return i
    return None


def extract_reference_text(example: Dict[str, Any]) -> str:
    messages = example.get("messages")
    if isinstance(messages, list):
        idx = find_last_assistant_index(messages)
        if idx is not None:
            content = messages[idx].get("content")
            if isinstance(content, str):
                return content
    if isinstance(example.get("output"), str):
        return example["output"]
    if isinstance(example.get("text"), str):
        return example["text"]
    return ""


def build_prompt_messages(example: Dict[str, Any]) -> Optional[List[Dict[str, Any]]]:
    messages = example.get("messages")
    if not isinstance(messages, list):
        return None
    idx = find_last_assistant_index(messages)
    if idx is None:
        return None
    return messages[:idx]


def compute_sample_id(example: Dict[str, Any]) -> Optional[str]:
    """Compute a stable id for a sample based on prompt-side messages.

    This avoids relying on model generation or dataset ordering, and lets us
    reuse predictions across different evaluation scripts.
    """

    prompt_msgs = build_prompt_messages(example)
    if not prompt_msgs:
        return None
    norm = normalize_messages_for_render(prompt_msgs)
    if not norm:
        return None
    # Stable canonical JSON representation
    s = json.dumps(norm, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha1(s.encode("utf-8")).hexdigest()


@dataclass
class ValidateEntry:
    satellite: Optional[str]
    target_id: Optional[str]
    start: Optional[str]
    end: Optional[str]
    feasible: Optional[bool]
    violations: List[str]


def _safe_json_loads(s: str) -> Optional[Any]:
    try:
        return json.loads(s)
    except Exception:
        return None


def extract_validate_constraints_map(example: Dict[str, Any]) -> Dict[Tuple[str, str, str, str], ValidateEntry]:
    """Build a map from (satellite,target_id,start,end) -> validate_constraints result.

    This uses the tool-call arguments (assistant.function_call) and the subsequent tool.observation.
    """

    messages = example.get("messages")
    if not isinstance(messages, list):
        return {}

    pending_args: Optional[Dict[str, Any]] = None
    out: Dict[Tuple[str, str, str, str], ValidateEntry] = {}

    for msg in messages:
        role = msg.get("role")
        if role == "assistant" and isinstance(msg.get("function_call"), dict):
            fc = msg.get("function_call")
            if fc.get("name") == "validate_constraints" and isinstance(fc.get("arguments"), dict):
                pending_args = fc["arguments"]
            else:
                pending_args = None
        elif role == "tool" and msg.get("name") == "validate_constraints" and pending_args is not None:
            obs_raw = msg.get("observation")
            obs = obs_raw
            if isinstance(obs_raw, str):
                obs = _safe_json_loads(obs_raw)
            if not isinstance(obs, dict):
                pending_args = None
                continue

            satellite = pending_args.get("satellite")
            target_id = pending_args.get("target_id")
            start = pending_args.get("start")
            end = pending_args.get("end")

            if all(isinstance(x, str) and x for x in [satellite, target_id, start, end]):
                feasible = obs.get("feasible")
                feasible_bool: Optional[bool]
                if isinstance(feasible, bool):
                    feasible_bool = feasible
                elif feasible in (0, 1):
                    feasible_bool = bool(feasible)
                else:
                    feasible_bool = None

                violations = obs.get("violations")
                viol_list: List[str] = []
                if isinstance(violations, list):
                    for v in violations:
                        if isinstance(v, str) and v:
                            viol_list.append(v)

                key = (satellite, target_id, start, end)
                out[key] = ValidateEntry(
                    satellite=satellite,
                    target_id=target_id,
                    start=start,
                    end=end,
                    feasible=feasible_bool,
                    violations=viol_list,
                )
            pending_args = None

    return out
