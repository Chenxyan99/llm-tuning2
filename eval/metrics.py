from __future__ import annotations

import json
import math
import re
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple


def _extract_json_substring(text: str) -> str:
    if not isinstance(text, str):
        return ""
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return ""
    return text[start : end + 1]


def _normalize_time_str(val: Any) -> Optional[str]:
    """Normalize time strings to 'YYYY-MM-DD HH:MM' when possible.

    This helps align model outputs with validate_constraints tool args.
    """

    if not isinstance(val, str):
        return None
    s = val.strip().strip('"')
    if not s:
        return None
    s = s.replace("T", " ")
    # Drop timezone suffixes and fractional seconds
    s = re.sub(r"(Z|[+-]\d{2}:?\d{2})$", "", s).strip()
    s = s.split(".", 1)[0].strip()

    m = re.search(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}", s)
    if m:
        return m.group(0)

    # If already close, keep first 16 chars
    if len(s) >= 16 and re.match(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}", s[:16]):
        return s[:16]
    return None


def _extract_task_window(obj: Dict[str, Any]) -> Tuple[Optional[str], Optional[str]]:
    tw = obj.get("time_window")
    if not isinstance(tw, dict):
        tw = obj.get("window")
    if isinstance(tw, dict):
        start = tw.get("start")
        end = tw.get("end")
        # alternative keys seen in some generations
        if start is None:
            start = tw.get("start_time")
        if end is None:
            end = tw.get("stop_time")
        if end is None:
            end = tw.get("end_time")
        return _normalize_time_str(start), _normalize_time_str(end)
    return _normalize_time_str(obj.get("start")), _normalize_time_str(obj.get("end"))


def extract_task_fields(obj: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Extract core scheduling fields from a (possibly non-canonical) task JSON."""

    if not isinstance(obj, dict):
        return None
    satellite = obj.get("satellite")
    target_id = obj.get("target_id")
    if not isinstance(satellite, str) or not satellite.strip():
        return None
    if not isinstance(target_id, str) or not target_id.strip():
        return None
    start, end = _extract_task_window(obj)
    if not isinstance(start, str) or not start:
        return None
    if not isinstance(end, str) or not end:
        return None
    return {
        "satellite": satellite.strip(),
        "target_id": target_id.strip(),
        "start": start,
        "end": end,
        "feasible": obj.get("feasible"),
        "violations": obj.get("violations"),
    }


def _iter_json_objects_from_text(text: str) -> Iterator[Dict[str, Any]]:
    """Yield JSON dict objects found in text using JSONDecoder.raw_decode.

    Scans from the end first so we tend to pick the final answer object.
    """

    if not isinstance(text, str):
        return
    s = text.strip()
    if not s:
        return
    decoder = json.JSONDecoder()
    # Limit attempts to avoid worst-case quadratic behavior on very long strings
    brace_positions = [i for i, ch in enumerate(s) if ch == "{"]
    max_attempts = 200
    attempts = 0
    for i in reversed(brace_positions):
        if attempts >= max_attempts:
            break
        attempts += 1
        try:
            obj, _end = decoder.raw_decode(s[i:])
        except Exception:
            continue
        if isinstance(obj, dict):
            yield obj


def try_parse_json_object(text: str) -> Optional[Dict[str, Any]]:
    s = text.strip() if isinstance(text, str) else ""
    if not s:
        return None
    # Fast path: the whole string is a JSON object
    try:
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else None
    except Exception:
        pass

    # Prefer a dict that looks like a task spec
    first_any: Optional[Dict[str, Any]] = None
    for obj in _iter_json_objects_from_text(s):
        if first_any is None:
            first_any = obj
        if extract_task_fields(obj) is not None:
            return obj

    # Fallback to the simple substring heuristic (legacy)
    sub = _extract_json_substring(s)
    if sub:
        try:
            obj = json.loads(sub)
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    return first_any


def json_has_required_keys(obj: Dict[str, Any]) -> bool:
    return extract_task_fields(obj) is not None


def tokenize_for_rouge(text: str) -> List[str]:
    if not isinstance(text, str):
        return []
    text = text.strip()
    if not text:
        return []
    return re.findall(r"[\u4e00-\u9fff]|[A-Za-z0-9]+|[^\s]", text)


def lcs_len(a: Sequence[str], b: Sequence[str]) -> int:
    if len(a) < len(b):
        short, long = a, b
    else:
        short, long = b, a
    prev = [0] * (len(short) + 1)
    for tok in long:
        cur = [0]
        diag = 0
        for j, s_tok in enumerate(short, start=1):
            up = prev[j]
            left = cur[j - 1]
            if tok == s_tok:
                val = diag + 1
            else:
                val = up if up >= left else left
            diag = up
            cur.append(val)
        prev = cur
    return prev[-1]


def rouge_l_f1(pred: str, ref: str, beta: float = 1.2) -> float:
    p = tokenize_for_rouge(pred)
    r = tokenize_for_rouge(ref)
    if not p and not r:
        return 1.0
    if not p or not r:
        return 0.0
    lcs = lcs_len(p, r)
    prec = lcs / max(len(p), 1)
    rec = lcs / max(len(r), 1)
    if prec == 0.0 and rec == 0.0:
        return 0.0
    b2 = beta * beta
    return (1 + b2) * prec * rec / (rec + b2 * prec + 1e-12)


def corpus_rouge_l(preds: List[str], refs: List[str]) -> float:
    if not preds:
        return 0.0
    scores = [rouge_l_f1(p, r) for p, r in zip(preds, refs)]
    return float(sum(scores) / max(len(scores), 1))


def _ngram_counts(tokens: List[str], n: int) -> Dict[Tuple[str, ...], int]:
    out: Dict[Tuple[str, ...], int] = {}
    if n <= 0 or len(tokens) < n:
        return out
    for i in range(len(tokens) - n + 1):
        ng = tuple(tokens[i : i + n])
        out[ng] = out.get(ng, 0) + 1
    return out


def corpus_bleu_4(preds: List[str], refs: List[str]) -> float:
    """Lightweight BLEU-4 (single reference), returns BLEU in [0,100]."""

    if not preds:
        return 0.0
    weights = [0.25, 0.25, 0.25, 0.25]
    clipped = [0, 0, 0, 0]
    total = [0, 0, 0, 0]
    pred_len = 0
    ref_len = 0

    for pred, ref in zip(preds, refs):
        pt = tokenize_for_rouge(pred)
        rt = tokenize_for_rouge(ref)
        pred_len += len(pt)
        ref_len += len(rt)
        for n in range(1, 5):
            pc = _ngram_counts(pt, n)
            rc = _ngram_counts(rt, n)
            total[n - 1] += sum(pc.values())
            for ng, c in pc.items():
                clipped[n - 1] += min(c, rc.get(ng, 0))

    precisions = []
    for i in range(4):
        if total[i] == 0:
            precisions.append(0.0)
        else:
            precisions.append((clipped[i] + 1.0) / (total[i] + 1.0))

    if pred_len == 0:
        return 0.0
    bp = 1.0 if pred_len > ref_len else math.exp(1.0 - (ref_len / max(pred_len, 1)))

    log_score = 0.0
    for w, p in zip(weights, precisions):
        if p <= 0.0:
            return 0.0
        log_score += w * math.log(p)
    bleu = bp * math.exp(log_score)
    return float(bleu * 100.0)


def micro_f1_multilabel(y_true: List[List[int]], y_pred: List[List[int]]) -> float:
    tp = fp = fn = 0
    for t, p in zip(y_true, y_pred):
        for tv, pv in zip(t, p):
            if tv == 1 and pv == 1:
                tp += 1
            elif tv == 0 and pv == 1:
                fp += 1
            elif tv == 1 and pv == 0:
                fn += 1
    denom = (2 * tp + fp + fn)
    if denom == 0:
        return 1.0
    return float((2 * tp) / denom)


VIOLATION_LABELS = ["TimeError", "EnergyError", "AngleError", "IDError", "NoError"]


def violation_codes_to_labels(codes: List[str]) -> List[int]:
    codes_l = " ".join([c.lower() for c in codes if isinstance(c, str)])
    labels = {k: 0 for k in VIOLATION_LABELS}
    if not codes_l.strip():
        labels["NoError"] = 1
        return [labels[k] for k in VIOLATION_LABELS]

    if re.search(r"time|window|invalid_time|deadline|start|end", codes_l):
        labels["TimeError"] = 1
    if re.search(r"energy|soc|battery|power|storage", codes_l):
        labels["EnergyError"] = 1
    if re.search(r"slew|attitude|angle", codes_l):
        labels["AngleError"] = 1
    if re.search(r"id|target|param_invalid", codes_l):
        labels["IDError"] = 1
    if sum(labels[k] for k in ["TimeError", "EnergyError", "AngleError", "IDError"]) == 0:
        labels["TimeError"] = 1
    return [labels[k] for k in VIOLATION_LABELS]
