from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

from .generate_and_eval_common import (
    batched_generate,
    evaluate_exec_and_violations,
    load_predictions_map,
    load_model,
    load_samples,
    save_jsonl,
)
from .metrics import (
    corpus_bleu_4,
    corpus_rouge_l,
    json_has_required_keys,
    micro_f1_multilabel,
    try_parse_json_object,
    violation_codes_to_labels,
)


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
    # keep CE as last to avoid accidental matches
    if "-ce" in d or d.endswith("ce") or "sft-ce" in d:
        return "CE"
    return dirname


def discover_adapters(models_dir: str, models_glob: str) -> List[Tuple[str, str]]:
    """Auto-discover adapters under models_dir.

    Default behavior is to pick the final adapters saved at the directory root
    (presence of adapter_config.json).
    """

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


def load_existing_table(out_dir: Path) -> List[Dict[str, Any]]:
    """Load existing main_table_341.json if present."""

    p = out_dir / "main_table_341.json"
    if not p.exists():
        return []
    try:
        with p.open("r", encoding="utf-8") as f:
            rows = json.load(f)
        return rows if isinstance(rows, list) else []
    except Exception:
        return []


def merge_table_rows(existing: List[Dict[str, Any]], new_rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Merge by Model key; new_rows override existing entries of same Model."""

    merged: List[Dict[str, Any]] = []
    index: Dict[str, int] = {}
    for r in existing:
        if not isinstance(r, dict):
            continue
        m = r.get("Model")
        if isinstance(m, str) and m and m not in index:
            index[m] = len(merged)
            merged.append(r)
    for r in new_rows:
        if not isinstance(r, dict):
            continue
        m = r.get("Model")
        if not isinstance(m, str) or not m:
            continue
        if m in index:
            merged[index[m]] = r
        else:
            index[m] = len(merged)
            merged.append(r)
    return merged


def compute_csv_fieldnames(rows: List[Dict[str, Any]]) -> List[str]:
    preferred = [
        "Model",
        "ROUGE-L",
        "BLEU-4",
        "VJR",
        "Exec-Acc",
        "Exec-Coverage",
        "Micro-F1(Violations)",
        "Load-Time(s)",
        "Gen-NSamples",
        "Gen-NewTokens",
        "Gen-Time(s)",
        "Gen-Tok/s",
    ]
    keys = set()
    for r in rows:
        if isinstance(r, dict):
            keys.update(r.keys())
    out: List[str] = [k for k in preferred if k in keys]
    for k in sorted(keys):
        if k not in out:
            out.append(k)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(
        description="3.4.1 主表评测：ROUGE-L / BLEU-4 / VJR / Exec-Acc / Micro-F1(violations)"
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
    ap.add_argument("--dataset", type=str, default="./dataset/auto_balanced_samples.test.jsonl")
    ap.add_argument("--out_dir", type=str, default="./eval_results/341_main_table")
    ap.add_argument(
        "--overwrite_table",
        action="store_true",
        help="默认会把新结果合并追加到已有 main_table_341.*（同名 Model 行会更新覆盖）。传该参数才会全覆盖重写表格。",
    )
    ap.add_argument("--batch_size", type=int, default=24)
    ap.add_argument("--max_input_tokens", type=int, default=2048)
    ap.add_argument("--max_new_tokens", type=int, default=512)
    ap.add_argument(
        "--stop_strings",
        type=str,
        default="",
        help="可选：生成遇到这些字符串就停止（逗号分隔）。例如用于 JSON 可填 '}'。",
    )
    ap.add_argument(
        "--no_resume",
        action="store_true",
        help="禁用复用/断点续跑（若已有 predictions_*.jsonl 也会重新生成）。",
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
        default="bfloat16",
        choices=["float16", "bfloat16", "float32"],
    )
    args = ap.parse_args()
    stop_strings = [s for s in (x.strip() for x in args.stop_strings.split(",")) if s]
    stop_strings = stop_strings or None

    if args.no_4bit:
        args.load_in_4bit = False

    # If user explicitly specifies models/adapters, do not auto-discover.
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
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows_new: List[Dict[str, Any]] = []
    manifest_models_new: List[Dict[str, Any]] = []

    try:
        from tqdm import tqdm  # type: ignore

        model_iter = tqdm(model_specs, desc="models")
    except Exception:
        model_iter = model_specs

    for model_name, adapter_path in model_iter:
        print(f"\n=== Evaluating: {model_name} ===")
        t_load0 = time.perf_counter()
        model, tok = load_model(
            base_model_path=args.base_model,
            adapter_path=adapter_path,
            load_in_4bit=args.load_in_4bit,
            torch_dtype=args.torch_dtype,
            attn_implementation=args.attn_implementation,
            force_cuda=args.force_cuda,
        )
        load_time_s = time.perf_counter() - t_load0
        samples = load_samples(tok, args.dataset)
        prompts = [s.prompt_text for s in samples]
        refs = [s.reference_text for s in samples]

        pred_path = out_dir / f"predictions_{model_name}.jsonl"
        pred_cache = {} if args.no_resume else load_predictions_map(pred_path)
        preds: List[str] = [""] * len(samples)
        missing_prompts: List[str] = []
        missing_indices: List[int] = []
        for i, s in enumerate(samples):
            cached = pred_cache.get(s.sample_id)
            if isinstance(cached, str):
                preds[i] = cached
            else:
                missing_indices.append(i)
                missing_prompts.append(prompts[i])

        if pred_cache and not missing_prompts:
            print(f"Reuse predictions cache: {pred_path}  (n={len(pred_cache)})")
        else:
            if pred_cache:
                print(
                    f"Resume predictions cache: {pred_path}  cached={len(pred_cache)} missing={len(missing_prompts)}"
                )

        if missing_prompts:
            gen, gen_stats = batched_generate(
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
        else:
            gen_stats = {"new_tokens": 0, "time_s": 0.0, "tok_per_s": 0.0}

        rouge_l = corpus_rouge_l(preds, refs)
        bleu_4 = corpus_bleu_4(preds, refs)

        valid = 0
        for p in preds:
            obj = try_parse_json_object(p)
            if obj is not None and json_has_required_keys(obj):
                valid += 1
        vjr = valid / max(len(preds), 1)

        exec_true = 0
        exec_covered = 0
        y_true = []
        y_pred = []

        for pred_text, s in zip(preds, samples):
            exec_ok, pred_codes, covered = evaluate_exec_and_violations(pred_text, s.validate_map)
            if covered:
                exec_covered += 1
            if exec_ok:
                exec_true += 1

            ref_obj = try_parse_json_object(s.reference_text)
            ref_codes = []
            if isinstance(ref_obj, dict) and isinstance(ref_obj.get("violations"), list):
                ref_codes = [v for v in ref_obj.get("violations") if isinstance(v, str)]
            y_true.append(violation_codes_to_labels(ref_codes))
            y_pred.append(violation_codes_to_labels(pred_codes))

        exec_acc = exec_true / max(len(preds), 1)
        exec_coverage = exec_covered / max(len(preds), 1)
        micro_f1 = micro_f1_multilabel(y_true, y_pred)

        rows_new.append(
            {
                "Model": model_name,
                "ROUGE-L": round(rouge_l * 100.0, 2),
                "BLEU-4": round(bleu_4, 2),
                "VJR": round(vjr * 100.0, 2),
                "Exec-Acc": round(exec_acc * 100.0, 2),
                "Exec-Coverage": round(exec_coverage * 100.0, 2),
                "Micro-F1(Violations)": round(micro_f1, 4),
                "Load-Time(s)": round(load_time_s, 3),
                "Gen-NSamples": int(len(missing_prompts)),
                "Gen-NewTokens": int(gen_stats.get("new_tokens", 0) or 0),
                "Gen-Time(s)": round(float(gen_stats.get("time_s", 0.0) or 0.0), 3),
                "Gen-Tok/s": round(float(gen_stats.get("tok_per_s", 0.0) or 0.0), 2),
            }
        )

        pred_rows = []
        for i, (p, r, s) in enumerate(zip(preds, refs, samples)):
            pred_rows.append(
                {
                    "idx": i,
                    "sample_id": s.sample_id,
                    "model": model_name,
                    "adapter_path": adapter_path,
                    "prediction": p,
                    "reference": r,
                }
            )
        save_jsonl(pred_path, pred_rows)
        print(f"Saved predictions: {pred_path}")

        manifest_models_new.append(
            {
                "model": model_name,
                "adapter_path": adapter_path,
                "predictions": str(pred_path),
                "dataset": args.dataset,
            }
        )

    # Merge into existing table/manifests by default.
    if args.overwrite_table:
        rows = rows_new
    else:
        rows = merge_table_rows(load_existing_table(out_dir), rows_new)

    # Merge manifest models by model key (keep newest predictions path).
    existing_manifest: List[Dict[str, Any]] = []
    manifest_path = out_dir / "pred_manifest_341.json"
    if (not args.overwrite_table) and manifest_path.exists():
        try:
            with manifest_path.open("r", encoding="utf-8") as f:
                obj = json.load(f)
            if isinstance(obj, dict) and isinstance(obj.get("models"), list):
                existing_manifest = [x for x in obj.get("models") if isinstance(x, dict)]
        except Exception:
            existing_manifest = []

    manifest_by_name: Dict[str, Dict[str, Any]] = {}
    manifest_order: List[str] = []
    for m in existing_manifest:
        name = m.get("model")
        if isinstance(name, str) and name and name not in manifest_by_name:
            manifest_by_name[name] = m
            manifest_order.append(name)
    for m in manifest_models_new:
        name = m.get("model")
        if not isinstance(name, str) or not name:
            continue
        if name not in manifest_by_name:
            manifest_order.append(name)
        manifest_by_name[name] = m
    manifest_models = [manifest_by_name[n] for n in manifest_order]

    with (out_dir / "main_table_341.json").open("w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
    with (out_dir / "main_table_341.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=compute_csv_fieldnames(rows))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved table: {out_dir / 'main_table_341.csv'}")

    with (out_dir / "pred_manifest_341.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "base_model": args.base_model,
                "dataset": args.dataset,
                "models": manifest_models,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )


if __name__ == "__main__":
    main()
