from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any, Dict, List, Tuple

from .generate_and_eval_common import (
    batched_generate,
    evaluate_exec_and_violations,
    load_predictions_map,
    load_model,
    load_samples,
)
from .metrics import extract_task_fields, try_parse_json_object
 


def _infer_feasible_from_text(text: str) -> bool:
    """Infer feasible decision from model output.

    Policy:
    - If JSON has explicit feasible flag, use it.
    - Else, if it looks like a task JSON with required fields, treat as feasible.
    - Else (plain text / no JSON), treat as infeasible.
    """

    obj = try_parse_json_object(text)
    if not isinstance(obj, dict):
        return False

    feasible = obj.get("feasible")
    if isinstance(feasible, (bool, int)):
        return bool(feasible)

    fields = extract_task_fields(obj)
    return fields is not None


def _infer_reference_feasible(s: Any) -> bool:
    ref_text = getattr(s, "reference_text", "")
    obj = try_parse_json_object(ref_text) if isinstance(ref_text, str) else None
    if not isinstance(obj, dict):
        return False

    feasible = obj.get("feasible")
    if isinstance(feasible, (bool, int)):
        return bool(feasible)

    fields = extract_task_fields(obj)
    return fields is not None


def parse_model_specs(items: List[str]) -> List[Tuple[str, str]]:
    out = []
    for it in items:
        if "=" not in it:
            raise ValueError(f"Invalid --model spec: {it}. Use NAME=ADAPTER_PATH")
        name, path = it.split("=", 1)
        name = name.strip()
        path = path.strip().strip('"')
        if not name or not path:
            raise ValueError(f"Invalid --model spec: {it}")
        out.append((name, path))
    return out


def parse_adapter_paths(items: List[str]) -> List[Tuple[str, str]]:
    out: List[Tuple[str, str]] = []
    for it in items:
        path = it.strip().strip('"')
        if not path:
            continue
        p = Path(path)
        name = _canonical_model_name_from_dir(p.name)
        out.append((name, str(p)))
    return out


def dedup_model_specs(specs: List[Tuple[str, str]]) -> List[Tuple[str, str]]:
    seen: Dict[str, int] = {}
    deduped: List[Tuple[str, str]] = []
    for name, path in specs:
        cnt = seen.get(name, 0) + 1
        seen[name] = cnt
        deduped.append((name if cnt == 1 else f"{name}#{cnt}", path))
    return deduped


def _canonical_model_name_from_dir(dirname: str) -> str:
    d = dirname.lower()
    if "linupperreweightedce" in d:
        return "CAW-CE"
    if "iwsft" in d:
        return "IW-SFT"
    if "lilaw" in d:
        return "LiLAW"
    if "focal" in d:
        return "Focal"
    if "pswa" in d:
        return "PSWA"
    if "-ce" in d or d.endswith("ce") or "sft-ce" in d:
        return "CE"
    return dirname


def discover_adapters(models_dir: str, models_glob: str) -> List[Tuple[str, str]]:
    from pathlib import Path

    root = Path(models_dir)
    if not root.exists():
        raise FileNotFoundError(f"--models_dir not found: {models_dir}")

    found: List[Tuple[str, str]] = []
    for p in sorted(root.glob(models_glob)):
        if not p.is_dir():
            continue
        if (p / "adapter_config.json").exists():
            found.append((_canonical_model_name_from_dir(p.name), str(p)))

    return dedup_model_specs(found)


def _load_existing_long_csv(csv_path: Path) -> List[Dict[str, str]]:
    if not csv_path.exists():
        return []
    try:
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            r = csv.DictReader(f)
            if not r.fieldnames:
                return []
            rows: List[Dict[str, str]] = []
            for row in r:
                if not row:
                    continue
                rows.append({k: (v if v is not None else "") for k, v in row.items()})
            return rows
    except Exception:
        return []


def main() -> None:
    ap = argparse.ArgumentParser(
        description="3.4.2 场景分层分析：仅输出 scenario_metrics_342_long.csv（长表指标）"
    )
    ap.add_argument("--base_model", type=str, default="./Qwen3-8B")
    ap.add_argument(
        "--model",
        action="append",
        default=[],
        help="重复使用：--model CE=./output/Qwen3-8B-sft-ce_final",
    )
    ap.add_argument(
        "--adapter",
        action="append",
        default=[],
        help="重复使用：--adapter ./output/Qwen3-8B-sft-ce_final（模型名从目录名自动推断）",
    )
    ap.add_argument(
        "--models_dir",
        type=str,
        default="./output",
        help="自动扫描该目录下的 adapter（默认 ./output）。",
    )
    ap.add_argument(
        "--models_glob",
        type=str,
        default="*_final",
        help="在 --models_dir 下用于匹配模型目录的 glob（默认 *_final）。传 * 可包含非 final 目录。",
    )
    ap.add_argument("--scenes_dir", type=str, default="./dataset/scenes")
    ap.add_argument("--scene_ids", type=str, default="0,1,2,3")
    ap.add_argument("--out_dir", type=str, default="./eval_results/342_scenes")
    ap.add_argument(
        "--overwrite",
        action="store_true",
        help="默认会合并已有 scenario_metrics_342_long.csv（便于分开跑不同 adapter）。传该参数会直接覆盖重写。",
    )
    ap.add_argument(
        "--reuse_pred_dir",
        type=str,
        default="./eval_results/341_main_table",
        help="复用 3.4.1 生成的 predictions（目录内包含 predictions_*.jsonl）。",
    )
    ap.add_argument(
        "--no_reuse",
        action="store_true",
        help="禁用复用（会为每个 scene 重新生成，非常慢）。",
    )
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--max_input_tokens", type=int, default=2048)
    ap.add_argument("--max_new_tokens", type=int, default=512)
    ap.add_argument(
        "--stop_strings",
        type=str,
        default="",
        help="可选：生成遇到这些字符串就停止（逗号分隔）。例如用于 JSON 可填 '}'。",
    )
    ap.add_argument("--load_in_4bit", action="store_true", default=True)
    ap.add_argument("--no_4bit", action="store_true", help="禁用 4bit 加载")
    ap.add_argument(
        "--attn_implementation",
        type=str,
        default="sdpa",
        help="注意力实现：sdpa/eager/flash_attention_2（可用性取决于环境）。默认 sdpa。",
    )
    ap.add_argument(
        "--force_cuda",
        action="store_true",
        help="强制整个模型放到 cuda:0（避免 cpu/disk offload 导致极慢）。",
    )
    ap.add_argument(
        "--torch_dtype",
        type=str,
        default="float16",
        choices=["float16", "bfloat16", "float32"],
    )
    args = ap.parse_args()
    stop_strings = [s for s in (x.strip() for x in args.stop_strings.split(",")) if s]
    stop_strings = stop_strings or None

    if args.no_4bit:
        args.load_in_4bit = False

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    scene_ids = [int(x.strip()) for x in args.scene_ids.split(",") if x.strip() and int(x.strip()) != 4]
    explicit_specs: List[Tuple[str, str]] = []
    if args.model:
        explicit_specs.extend(parse_model_specs(args.model))
    if args.adapter:
        explicit_specs.extend(parse_adapter_paths(args.adapter))
    model_specs = dedup_model_specs(explicit_specs) if explicit_specs else discover_adapters(args.models_dir, args.models_glob)
    if not model_specs:
        raise SystemExit(
            "未发现可评测的模型：请检查 --models_dir/--models_glob，或手动用 --model NAME=PATH 指定。"
        )

    diag_rows: List[Dict[str, Any]] = []

    try:
        from tqdm import tqdm  # type: ignore

        model_iter = tqdm(model_specs, desc="models")
    except Exception:
        model_iter = model_specs

    for model_name, adapter_path in model_iter:
        print(f"\n=== Scenario eval: {model_name} ===")

        pred_cache: Dict[str, str] = {}
        if not args.no_reuse:
            pred_path = Path(args.reuse_pred_dir) / f"predictions_{model_name}.jsonl"
            pred_cache = load_predictions_map(pred_path)
            if pred_cache:
                print(f"Reuse predictions: {pred_path}  (n={len(pred_cache)})")

        # Only load model if we need to generate missing predictions.
        model = None
        tok = None

        for sid in scene_ids:
            scene_path = Path(args.scenes_dir) / f"test_scene{sid}.jsonl"
            if tok is None:
                # Need tokenizer to build prompts; load it from base model via load_model.
                # If we can reuse all preds, we still need tokenization to compute prompts;
                # but that's already done inside load_samples.
                _model, _tok = load_model(
                    base_model_path=args.base_model,
                    adapter_path=adapter_path,
                    load_in_4bit=args.load_in_4bit,
                    torch_dtype=args.torch_dtype,
                    attn_implementation=args.attn_implementation,
                    force_cuda=args.force_cuda,
                )
                model, tok = _model, _tok

            samples = load_samples(tok, str(scene_path))
            # Get preds from cache when available
            preds: List[str] = []
            missing_prompts: List[str] = []
            missing_indices: List[int] = []
            for idx, s in enumerate(samples):
                cached = pred_cache.get(s.sample_id)
                if isinstance(cached, str):
                    preds.append(cached)
                else:
                    preds.append("")
                    missing_indices.append(idx)
                    missing_prompts.append(s.prompt_text)

            if missing_prompts:
                if model is None:
                    model, tok = load_model(
                        base_model_path=args.base_model,
                        adapter_path=adapter_path,
                        load_in_4bit=args.load_in_4bit,
                        torch_dtype=args.torch_dtype,
                        attn_implementation=args.attn_implementation,
                        force_cuda=args.force_cuda,
                    )
                gen, _gen_stats = batched_generate(
                    model=model,
                    tokenizer=tok,
                    prompts=missing_prompts,
                    batch_size=args.batch_size,
                    max_input_tokens=args.max_input_tokens,
                    max_new_tokens=args.max_new_tokens,
                    stop_strings=stop_strings,
                    return_stats=True,
                )
                for mi, text in zip(missing_indices, gen):
                    preds[mi] = text

            n_raw = len(samples)
            denom = max(n_raw, 1)
            exec_true = 0
            covered_cnt = 0
            exec_true_cov = 0
            decision_true = 0
            outcome_true = 0
            vjr_cnt = 0

            for pred_text, s in zip(preds, samples):
                exec_ok, _codes, covered = evaluate_exec_and_violations(pred_text, s.validate_map)
                if exec_ok:
                    exec_true += 1
                if covered:
                    covered_cnt += 1
                    if exec_ok:
                        exec_true_cov += 1

                pred_feasible = _infer_feasible_from_text(pred_text)
                ref_feasible = _infer_reference_feasible(s)

                if pred_feasible == ref_feasible:
                    decision_true += 1

                # Outcome metric: feasible cases require exec_ok; infeasible cases require predicting infeasible.
                if (not ref_feasible and not pred_feasible) or (ref_feasible and exec_ok):
                    outcome_true += 1

                pobj = try_parse_json_object(pred_text)
                if isinstance(pobj, dict) and extract_task_fields(pobj) is not None:
                    vjr_cnt += 1

            exec_acc = exec_true / denom
            coverage = covered_cnt / denom
            exec_acc_cov = (exec_true_cov / covered_cnt) if covered_cnt > 0 else 0.0
            decision_acc = decision_true / denom
            outcome_acc = outcome_true / denom
            vjr = vjr_cnt / denom

            diag_rows.append(
                {
                    "Scene": sid,
                    "Model": model_name,
                    "Adapter": adapter_path,
                    "N": int(n_raw),
                    "Exec-Acc(%)": round(exec_acc * 100.0, 2),
                    "Coverage(%)": round(coverage * 100.0, 2),
                    "Exec-Acc@Covered(%)": round(exec_acc_cov * 100.0, 2),
                    "Decision-Acc(%)": round(decision_acc * 100.0, 2),
                    "Outcome-Acc(%)": round(outcome_acc * 100.0, 2),
                    "VJR(%)": round(vjr * 100.0, 2),
                }
            )

    # Long-form diagnostics (唯一输出)
    diag_csv = out_dir / "scenario_metrics_342_long.csv"

    # Default behavior: merge/append to avoid overwriting previous adapter runs.
    # Dedup key includes Adapter to prevent collisions when model_name is reused.
    merged_rows: List[Dict[str, Any]] = []
    if not args.overwrite:
        existing = _load_existing_long_csv(diag_csv)
        index: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
        for row in existing:
            key = (str(row.get("Scene", "")), str(row.get("Model", "")), str(row.get("Adapter", "")))
            index[key] = dict(row)
        for row in diag_rows:
            key = (str(row.get("Scene", "")), str(row.get("Model", "")), str(row.get("Adapter", "")))
            index[key] = row
        merged_rows = list(index.values())
        try:
            merged_rows.sort(key=lambda r: (str(r.get("Model", "")), str(r.get("Adapter", "")), int(r.get("Scene", 0))))
        except Exception:
            pass
    else:
        merged_rows = diag_rows

    with diag_csv.open("w", encoding="utf-8", newline="") as f:
        fieldnames = [
            "Scene",
            "Model",
            "Adapter",
            "N",
            "Exec-Acc(%)",
            "Coverage(%)",
            "Exec-Acc@Covered(%)",
            "Decision-Acc(%)",
            "Outcome-Acc(%)",
            "VJR(%)",
        ]
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(merged_rows)

    print(f"\nSaved: {diag_csv}")


if __name__ == "__main__":
    main()
