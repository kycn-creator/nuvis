# -*- coding: utf-8 -*-
"""
Nüvis v1.0.0 — Beyin (Qwen2.5 QLoRA) Değerlendirme Betiği
===========================================================
`beyin_val.jsonl` doğrulama seti üzerinde Qwen2.5-3B + Capa_Beyin_Qwen25_LoRA
modelinin ürettiği çevirileri `sacrebleu` ile değerlendirir (chrF++ ve BLEU),
sonuçları `benchmark_results_v1.json` dosyasına kaydeder.

Kullanım:
    python benchmark_beyin.py --limit 10
    python benchmark_beyin.py
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import types
from pathlib import Path
from typing import Any

# Transformers & huggingface_hub sürüm uyumsuzluk koruması
if "transformers.dependency_versions_check" not in sys.modules:
    _dep_dummy = types.ModuleType("transformers.dependency_versions_check")
    setattr(_dep_dummy, "dep_version_check", lambda *args, **kwargs: None)
    sys.modules["transformers.dependency_versions_check"] = _dep_dummy

import sacrebleu
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_VAL_FILE = BASE_DIR / "beyin_val.jsonl"
DEFAULT_ADAPTER_DIR = BASE_DIR / "Capa_Beyin_Qwen25_LoRA" / "final_adapter"
DEFAULT_BASE_MODEL = "Qwen/Qwen2.5-3B-Instruct"
DEFAULT_OUTPUT = BASE_DIR / "benchmark_results_v1.json"


def configure_stdio() -> None:
    """Windows konsollarında UTF-8 çıktıyı güvenceye alır."""
    for stream in (sys.stdout, sys.stderr):
        reconf = getattr(stream, "reconfigure", None)
        if callable(reconf):
            reconf(encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Beyin (Qwen2.5 QLoRA) chrF++ ve BLEU değerlendirme betiği"
    )
    parser.add_argument("--val-file", type=Path, default=DEFAULT_VAL_FILE)
    parser.add_argument("--adapter-dir", type=Path, default=DEFAULT_ADAPTER_DIR)
    parser.add_argument("--base-model", type=str, default=DEFAULT_BASE_MODEL)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Değerlendirilecek örnek sayısı (belirtilmezse tümü)",
    )
    parser.add_argument("--max-new-tokens", type=int, default=128)
    return parser.parse_args()


def load_model(base_model_name: str, adapter_dir: Path) -> tuple[Any, Any, str]:
    """Temel Qwen2.5 modelini ve eğitilmiş LoRA adaptörünü salt okunur olarak yükler."""
    if not adapter_dir.exists():
        raise FileNotFoundError(f"Adaptör klasörü bulunamadı: {adapter_dir}")

    has_cuda = torch.cuda.is_available()
    device = "cuda" if has_cuda else "cpu"
    bf16_ok = has_cuda and torch.cuda.is_bf16_supported()
    dt = torch.bfloat16 if bf16_ok else torch.float16

    tokenizer: Any = AutoTokenizer.from_pretrained(str(adapter_dir), use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_llm: Any
    if has_cuda:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dt,
        )
        base_llm = AutoModelForCausalLM.from_pretrained(
            base_model_name,
            quantization_config=bnb_config,
            device_map="auto",
            dtype=dt,
        )
    else:
        print(
            "[Uyarı] CUDA GPU bulunamadı — CPU (float32) modunda yükleniyor.",
            flush=True,
        )
        base_llm = AutoModelForCausalLM.from_pretrained(
            base_model_name,
            device_map="cpu",
            dtype=torch.float32,
        )

    model: Any = PeftModel.from_pretrained(base_llm, str(adapter_dir))
    model.config.use_cache = True
    model.eval()
    return tokenizer, model, device


def generate_prediction(
    tokenizer: Any,
    model: Any,
    device: str,
    prompt_msgs: list[dict[str, Any]],
    max_new_tokens: int,
) -> str:
    """Tek bir doğrulama kaydı için deterministik çeviri tahmini üretir."""
    prompt_str = str(
        tokenizer.apply_chat_template(
            prompt_msgs, tokenize=False, add_generation_prompt=True
        )
    )
    inputs = tokenizer(prompt_str, return_tensors="pt").to(device)
    with torch.no_grad():
        gen_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            repetition_penalty=1.1,
            pad_token_id=tokenizer.pad_token_id,
        )
    in_len = int(inputs["input_ids"].shape[1])
    new_tokens = gen_ids[0][in_len:]
    return str(tokenizer.decode(new_tokens, skip_special_tokens=True)).strip()


def compute_corpus_metrics(
    predictions: list[str], references: list[str]
) -> dict[str, float]:
    """Verilen tahmin/referans listeleri için corpus chrF++ ve BLEU hesaplar."""
    chrf_pp = sacrebleu.corpus_chrf(predictions, [references], word_order=2)
    bleu = sacrebleu.corpus_bleu(predictions, [references])
    return {
        "chrf_pp": round(float(chrf_pp.score), 2),
        "bleu": round(float(bleu.score), 2),
    }


def main() -> None:
    configure_stdio()
    args = parse_args()

    if not args.val_file.exists():
        raise FileNotFoundError(f"Doğrulama dosyası bulunamadı: {args.val_file}")

    raw_rows = [
        json.loads(line)
        for line in args.val_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.limit is not None:
        if args.limit <= 0:
            raise ValueError("--limit pozitif bir tam sayı olmalıdır.")
        raw_rows = raw_rows[: args.limit]

    if not raw_rows:
        raise ValueError("Değerlendirilecek geçerli kayıt bulunamadı.")

    print("=" * 72, flush=True)
    print(
        f"Beyin Değerlendirme Başlıyor | Örnek: {len(raw_rows)} | Adaptör: {args.adapter_dir}",
        flush=True,
    )
    t0 = time.time()
    tokenizer, model, device = load_model(args.base_model, args.adapter_dir)

    records: list[dict[str, Any]] = []
    predictions: list[str] = []
    references: list[str] = []

    for idx, row in enumerate(raw_rows, start=1):
        msgs = row.get("messages", [])
        if len(msgs) < 3:
            continue

        prompt_msgs = msgs[:2]
        user_content = str(msgs[1].get("content", "")).strip()
        reference = str(msgs[2].get("content", "")).strip()
        record_type = (
            "sentence"
            if user_content.startswith("Latin Osmanlıca Metin:")
            else "dictionary"
        )

        prediction = generate_prediction(
            tokenizer, model, device, prompt_msgs, args.max_new_tokens
        )
        sent_chrf = float(
            sacrebleu.sentence_chrf(prediction, [reference], word_order=2).score
        )
        sent_bleu = float(sacrebleu.sentence_bleu(prediction, [reference]).score)

        predictions.append(prediction)
        references.append(reference)
        records.append(
            {
                "index": idx - 1,
                "type": record_type,
                "input": user_content,
                "reference": reference,
                "prediction": prediction,
                "chrf_pp": round(sent_chrf, 2),
                "bleu": round(sent_bleu, 2),
            }
        )

        if idx % 25 == 0 or idx == len(raw_rows):
            print(f"  İlerleme: {idx}/{len(raw_rows)}", flush=True)

    elapsed_sec = round(time.time() - t0, 2)
    overall_metrics = compute_corpus_metrics(predictions, references)

    by_type: dict[str, dict[str, Any]] = {}
    for grp in ("sentence", "dictionary"):
        grp_recs = [r for r in records if r["type"] == grp]
        if grp_recs:
            grp_scores = compute_corpus_metrics(
                [r["prediction"] for r in grp_recs],
                [r["reference"] for r in grp_recs],
            )
            by_type[grp] = {"count": len(grp_recs), **grp_scores}

    worst_10 = sorted(records, key=lambda r: (r["chrf_pp"], r["bleu"]))[:10]

    report = {
        "model": args.base_model,
        "adapter": str(args.adapter_dir),
        "val_file": str(args.val_file),
        "evaluated_count": len(records),
        "limit": args.limit,
        "elapsed_sec": elapsed_sec,
        "sacrebleu_version": sacrebleu.__version__,
        "metrics": overall_metrics,
        "by_type": by_type,
        "worst_10_examples": worst_10,
    }

    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print("-" * 72, flush=True)
    print(f"Değerlendirilen Kayıt : {len(records)} | Süre: {elapsed_sec} sn", flush=True)
    print(
        f"Genel Skorlar         : chrF++ = {overall_metrics['chrf_pp']:.2f} | BLEU = {overall_metrics['bleu']:.2f}",
        flush=True,
    )
    for grp, stats in by_type.items():
        print(
            f"  - {grp:<10} ({stats['count']:>3}): chrF++ = {stats['chrf_pp']:.2f} | BLEU = {stats['bleu']:.2f}",
            flush=True,
        )
    print(f"\nEn Kötü {len(worst_10)} Örnek ({args.output.name} içine kaydedildi):", flush=True)
    for rank, ex in enumerate(worst_10, start=1):
        print(
            f"  #{rank} [idx={ex['index']}, {ex['type']}] chrF++={ex['chrf_pp']:.2f}, BLEU={ex['bleu']:.2f}\n"
            f"     Girdi  : {ex['input']}\n"
            f"     Hedef  : {ex['reference']}\n"
            f"     Tahmin : {ex['prediction']}",
            flush=True,
        )
    print("=" * 72, flush=True)


if __name__ == "__main__":
    main()
