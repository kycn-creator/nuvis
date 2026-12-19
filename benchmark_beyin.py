# -*- coding: utf-8 -*-
"""
Nüvis v1.0.0 — Beyin (Qwen2.5 QLoRA) Değerlendirme Betiği
===========================================================
`beyin_val.jsonl` doğrulama seti üzerinde Qwen2.5-3B + Capa_Beyin_Qwen25_LoRA
modelinin ürettiği çevirileri `sacrebleu` ile değerlendirir (chrF++ ve BLEU),
sonuçları `benchmark_results_v1.json` dosyasına kaydeder.

Kullanım:
    python benchmark_beyin.py --limit 16 --batch-size 8
    python benchmark_beyin.py
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import types
import urllib.request
from pathlib import Path
from typing import Any

# Transformers & huggingface_hub sürüm uyumsuzluk koruması
if "transformers.dependency_versions_check" not in sys.modules:
    _dep_dummy = types.ModuleType("transformers.dependency_versions_check")
    setattr(_dep_dummy, "dep_version_check", lambda *args, **kwargs: None)
    sys.modules["transformers.dependency_versions_check"] = _dep_dummy

import sacrebleu

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_TRAIN_FILE = BASE_DIR / "beyin_train.jsonl"
DEFAULT_VAL_FILE = BASE_DIR / "beyin_val.jsonl"
DEFAULT_ADAPTER_DIR = BASE_DIR / "Capa_Beyin_Qwen25_LoRA" / "final_adapter"
DEFAULT_BASE_MODEL = "Qwen/Qwen2.5-3B-Instruct"
DEFAULT_OUTPUT = BASE_DIR / "benchmark_results_v1.json"
DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
STOP_TOKENS: tuple[str, ...] = ("<|im_end|>", "<|endoftext|>")
SENTENCE_PREFIX = "Latin Osmanlıca Metin:"
V1_SYSTEM_PROMPT = (
    "Sen Osmanlıca metinleri bağlamına uygun şekilde günümüz modern Türkçesine "
    "çeviren uzman bir tarih ve dil asistanısın."
)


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
    parser.add_argument("--train-file", type=Path, default=DEFAULT_TRAIN_FILE)
    parser.add_argument(
        "--val-file",
        type=Path,
        default=DEFAULT_VAL_FILE,
        help="Değerlendirilecek JSONL doğrulama dosyası (varsayılan: beyin_val.jsonl)",
    )
    parser.add_argument(
        "--adapter-dir",
        type=Path,
        default=DEFAULT_ADAPTER_DIR,
        help="Değerlendirilecek LoRA adaptör klasörü (varsayılan: Capa_Beyin_Qwen25_LoRA/final_adapter)",
    )
    parser.add_argument("--base-model", type=str, default=DEFAULT_BASE_MODEL)
    parser.add_argument(
        "--output",
        "--output-json",
        dest="output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Sonuçların kaydedileceği JSON dosyası (varsayılan: benchmark_results_v1.json)",
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Değerlendirilecek örnek sayısı (belirtilmezse tümü)",
    )
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument(
        "--strip-rag",
        action="store_true",
        help="Referans Sözlük bloğunu temizleyip yalnızca 'Latin Osmanlıca Metin: <metin>' ve v2 sistem promptunu korur.",
    )
    parser.add_argument(
        "--v1-format",
        action="store_true",
        help="Referans Sözlük ve v2 ön eklerini soyarak hem system hem user mesajını v1 beyin_val.jsonl şablonuna çevirir.",
    )
    parser.add_argument(
        "--ollama-model",
        type=str,
        default=None,
        help="Verilirse PyTorch/PEFT yerine belirtilen Ollama modeli (örn. nuvis-beyin-v2, nuvis-beyin-v2-q8) değerlendirilir.",
    )
    parser.add_argument(
        "--ollama-url",
        type=str,
        default=DEFAULT_OLLAMA_URL,
        help=f"Ollama API taban adresi (varsayılan: {DEFAULT_OLLAMA_URL})",
    )
    parser.add_argument(
        "--repeat-penalty",
        type=float,
        default=1.0,
        help="Ollama repeat_penalty değeri (varsayılan: 1.0; 1.0 vs 1.05 kıyaslaması için).",
    )
    return parser.parse_args()


def format_qwen_chatml(prompt_msgs: list[dict[str, Any]]) -> str:
    """nuvis_arayuz.py ile birebir aynı ham Qwen2.5 ChatML istemini üretir."""
    sys_msg = str(prompt_msgs[0].get("content", "")) if prompt_msgs else ""
    usr_msg = str(prompt_msgs[1].get("content", "")) if len(prompt_msgs) > 1 else ""
    return (
        f"<|im_start|>system\n{sys_msg}<|im_end|>\n"
        f"<|im_start|>user\n{usr_msg}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )


def clean_output(raw_text: str) -> str:
    """Model çıktısındaki durma tokenlarını ve kenar boşluklarını temizler."""
    cleaned = raw_text
    cut_pos = len(cleaned)
    for stop_tok in STOP_TOKENS:
        idx = cleaned.find(stop_tok)
        if idx != -1 and idx < cut_pos:
            cut_pos = idx
    return cleaned[:cut_pos].strip()


def generate_ollama_prediction(
    ollama_url: str,
    model_name: str,
    prompt_msgs: list[dict[str, Any]],
    max_new_tokens: int,
    repeat_penalty: float,
    timeout: float = 120.0,
) -> str:
    """Yerel Ollama /api/generate uç noktasına ham ChatML istemiyle deterministik istek gönderir."""
    prompt_str = format_qwen_chatml(prompt_msgs)
    body = {
        "model": model_name,
        "prompt": prompt_str,
        "raw": True,
        "stream": False,
        "keep_alive": "15m",
        "options": {
            "temperature": 0.0,
            "repeat_penalty": float(repeat_penalty),
            "num_ctx": 2048,
            "num_predict": int(max_new_tokens),
            "stop": list(STOP_TOKENS),
        },
    }
    url = f"{ollama_url.rstrip('/')}/api/generate"
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    return clean_output(str(payload.get("response", "")))


def classify_record(user_content: str) -> str:
    """Kullanıcı mesajı ön ekine göre kaydı sentence veya dictionary olarak sınıflar."""
    return "sentence" if SENTENCE_PREFIX in user_content else "dictionary"


def extract_ottoman_sentence(user_content: str) -> str | None:
    """Kullanıcı mesajındaki 'Latin Osmanlıca Metin:' sonrası ham Osmanlıca metni ayıklar."""
    if SENTENCE_PREFIX not in user_content:
        return None
    return user_content.split(SENTENCE_PREFIX, 1)[1].strip()


def transform_prompt_messages(
    prompt_msgs: list[dict[str, Any]],
    strip_rag: bool = False,
    v1_format: bool = False,
) -> list[dict[str, Any]]:
    """Seçilen ablasyon bayrağına göre system ve user mesajlarını dönüştürür (--v1-format önceliklidir)."""
    copied = [dict(m) for m in prompt_msgs]
    if not strip_rag and not v1_format:
        return copied
    if len(copied) < 2:
        return copied

    raw_ott = extract_ottoman_sentence(str(copied[1].get("content", "")))
    if raw_ott is None:
        return copied

    if v1_format:
        return [
            {"role": "system", "content": V1_SYSTEM_PROMPT},
            {"role": "user", "content": f"{SENTENCE_PREFIX} {raw_ott}"},
        ]

    copied[1]["content"] = f"{SENTENCE_PREFIX} {raw_ott}"
    return copied


def compute_dataset_distribution(path: Path) -> dict[str, Any]:
    """Verilen JSONL dosyasındaki sentence ve dictionary kayıt sayı/yüzdelerini hesaplar."""
    if not path.exists():
        raise FileNotFoundError(f"Veri seti dosyası bulunamadı: {path}")

    sentence_count = 0
    dictionary_count = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        msgs = row.get("messages", [])
        if len(msgs) < 3:
            continue
        user_content = str(msgs[1].get("content", "")).strip()
        if classify_record(user_content) == "sentence":
            sentence_count += 1
        else:
            dictionary_count += 1

    total = sentence_count + dictionary_count
    sent_pct = round(100.0 * sentence_count / total, 2) if total else 0.0
    dict_pct = round(100.0 * dictionary_count / total, 2) if total else 0.0
    return {
        "file": path.name,
        "total": total,
        "sentence": {"count": sentence_count, "pct": sent_pct},
        "dictionary": {"count": dictionary_count, "pct": dict_pct},
    }


def load_model(base_model_name: str, adapter_dir: Path) -> tuple[Any, Any, str]:
    """Temel Qwen2.5 modelini ve eğitilmiş LoRA adaptörünü sol-dolgulu toplu çıkarım için yükler."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    if not adapter_dir.exists():
        raise FileNotFoundError(f"Adaptör klasörü bulunamadı: {adapter_dir}")

    has_cuda = torch.cuda.is_available()
    device = "cuda" if has_cuda else "cpu"
    bf16_ok = has_cuda and torch.cuda.is_bf16_supported()
    dt = torch.bfloat16 if bf16_ok else torch.float16

    tokenizer: Any = AutoTokenizer.from_pretrained(str(adapter_dir), use_fast=True)
    tokenizer.padding_side = "left"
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
    model.config.pad_token_id = tokenizer.pad_token_id
    if getattr(model, "generation_config", None) is not None:
        model.generation_config.pad_token_id = tokenizer.pad_token_id
    model.eval()
    return tokenizer, model, device


def generate_batch_predictions(
    tokenizer: Any,
    model: Any,
    device: str,
    batch_prompt_msgs: list[list[dict[str, Any]]],
    max_new_tokens: int,
) -> list[str]:
    """Bir batch doğrulama kaydı için padding_side='left' ve attention_mask ile tahmin üretir."""
    import torch

    prompt_strs = [
        str(
            tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True
            )
        )
        for msgs in batch_prompt_msgs
    ]
    inputs = tokenizer(prompt_strs, return_tensors="pt", padding=True).to(device)
    with torch.no_grad():
        gen_ids = model.generate(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            max_new_tokens=max_new_tokens,
            do_sample=False,
            repetition_penalty=1.1,
            pad_token_id=tokenizer.pad_token_id,
        )
    in_len = int(inputs["input_ids"].shape[1])
    outputs: list[str] = []
    for i in range(len(batch_prompt_msgs)):
        new_tokens = gen_ids[i][in_len:]
        outputs.append(str(tokenizer.decode(new_tokens, skip_special_tokens=True)).strip())
    return outputs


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

    if args.batch_size <= 0:
        raise ValueError("--batch-size pozitif bir tam sayı olmalıdır.")
    if args.limit is not None and args.limit <= 0:
        raise ValueError("--limit pozitif bir tam sayı olmalıdır.")
    if args.repeat_penalty <= 0:
        raise ValueError("--repeat-penalty pozitif bir sayı olmalıdır.")
    if not args.val_file.exists():
        raise FileNotFoundError(f"Doğrulama dosyası bulunamadı: {args.val_file}")

    if args.strip_rag and args.v1_format:
        print(
            "[Uyarı] Hem --strip-rag hem --v1-format birlikte verildi; --v1-format öncelikli olarak uygulanacak.",
            flush=True,
        )

    dataset_distribution = {
        "train": compute_dataset_distribution(args.train_file),
        "val": compute_dataset_distribution(args.val_file),
    }

    print("=" * 72, flush=True)
    print("Veri Seti Dağılımı (dataset_distribution):", flush=True)
    for split_name in ("train", "val"):
        d = dataset_distribution[split_name]
        print(
            f"  - {split_name:<5} ({d['file']}, toplam={d['total']}): "
            f"sentence={d['sentence']['count']} (%{d['sentence']['pct']:.2f}) | "
            f"dictionary={d['dictionary']['count']} (%{d['dictionary']['pct']:.2f})",
            flush=True,
        )

    valid_items: list[dict[str, Any]] = []
    for idx, line in enumerate(args.val_file.read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        row = json.loads(line)
        msgs = row.get("messages", [])
        if len(msgs) < 3:
            continue
        prompt_msgs = transform_prompt_messages(
            msgs[:2], strip_rag=args.strip_rag, v1_format=args.v1_format
        )
        user_content = str(prompt_msgs[1].get("content", "")).strip()
        reference = str(msgs[2].get("content", "")).strip()
        valid_items.append(
            {
                "index": idx,
                "type": classify_record(user_content),
                "prompt_msgs": prompt_msgs,
                "input": user_content,
                "reference": reference,
            }
        )
        if args.limit is not None and len(valid_items) >= args.limit:
            break

    if not valid_items:
        raise ValueError("Değerlendirilecek geçerli kayıt bulunamadı.")

    use_ollama = bool(args.ollama_model and args.ollama_model.strip())
    ollama_model = args.ollama_model.strip() if use_ollama else None
    backend_label = "ollama" if use_ollama else "transformers"

    print("-" * 72, flush=True)
    if use_ollama and ollama_model is not None:
        print(
            f"Beyin Değerlendirme Başlıyor [Ollama] | Örnek: {len(valid_items)} | "
            f"Model: {ollama_model} | URL: {args.ollama_url} | "
            f"repeat_penalty={args.repeat_penalty} | strip_rag={args.strip_rag} | v1_format={args.v1_format}",
            flush=True,
        )
    else:
        print(
            f"Beyin Değerlendirme Başlıyor [Transformers/PEFT] | Örnek: {len(valid_items)} | "
            f"Batch Size: {args.batch_size} | Adaptör: {args.adapter_dir} | "
            f"strip_rag={args.strip_rag} | v1_format={args.v1_format}",
            flush=True,
        )
    t0 = time.time()

    records: list[dict[str, Any]] = []
    predictions: list[str] = []
    references: list[str] = []

    total_items = len(valid_items)
    if use_ollama and ollama_model is not None:
        for idx_i, item in enumerate(valid_items, start=1):
            prediction = generate_ollama_prediction(
                ollama_url=args.ollama_url,
                model_name=ollama_model,
                prompt_msgs=item["prompt_msgs"],
                max_new_tokens=args.max_new_tokens,
                repeat_penalty=args.repeat_penalty,
            )
            reference = item["reference"]
            sent_chrf = float(
                sacrebleu.sentence_chrf(prediction, [reference], word_order=2).score
            )
            sent_bleu = float(sacrebleu.sentence_bleu(prediction, [reference]).score)
            predictions.append(prediction)
            references.append(reference)
            records.append(
                {
                    "index": item["index"],
                    "type": item["type"],
                    "input": item["input"],
                    "reference": reference,
                    "prediction": prediction,
                    "chrf_pp": round(sent_chrf, 2),
                    "bleu": round(sent_bleu, 2),
                }
            )
            if idx_i % 10 == 0 or idx_i == total_items:
                print(f"  İlerleme: {idx_i}/{total_items}", flush=True)
    else:
        tokenizer, model, device = load_model(args.base_model, args.adapter_dir)
        for start in range(0, total_items, args.batch_size):
            batch = valid_items[start : start + args.batch_size]
            batch_preds = generate_batch_predictions(
                tokenizer,
                model,
                device,
                [item["prompt_msgs"] for item in batch],
                args.max_new_tokens,
            )
            for item, prediction in zip(batch, batch_preds):
                reference = item["reference"]
                sent_chrf = float(
                    sacrebleu.sentence_chrf(prediction, [reference], word_order=2).score
                )
                sent_bleu = float(sacrebleu.sentence_bleu(prediction, [reference]).score)
                predictions.append(prediction)
                references.append(reference)
                records.append(
                    {
                        "index": item["index"],
                        "type": item["type"],
                        "input": item["input"],
                        "reference": reference,
                        "prediction": prediction,
                        "chrf_pp": round(sent_chrf, 2),
                        "bleu": round(sent_bleu, 2),
                    }
                )
            done = min(start + len(batch), total_items)
            print(f"  İlerleme: {done}/{total_items}", flush=True)

    elapsed_sec = round(time.time() - t0, 2)
    avg_ms_per_sample = round(1000.0 * elapsed_sec / max(1, len(records)), 2)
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

    worst_10_sentence = sorted(
        (r for r in records if r["type"] == "sentence"),
        key=lambda r: (r["chrf_pp"], r["bleu"]),
    )[:10]
    worst_10_dictionary = sorted(
        (r for r in records if r["type"] == "dictionary"),
        key=lambda r: (r["chrf_pp"], r["bleu"]),
    )[:10]

    report = {
        "backend": backend_label,
        "dataset_distribution": dataset_distribution,
        "model": ollama_model if use_ollama else args.base_model,
        "adapter": None if use_ollama else str(args.adapter_dir),
        "ollama_model": ollama_model,
        "ollama_url": args.ollama_url if use_ollama else None,
        "repeat_penalty": float(args.repeat_penalty) if use_ollama else 1.1,
        "val_file": str(args.val_file),
        "evaluated_count": len(records),
        "limit": args.limit,
        "batch_size": 1 if use_ollama else args.batch_size,
        "strip_rag": bool(args.strip_rag),
        "v1_format": bool(args.v1_format),
        "elapsed_sec": elapsed_sec,
        "avg_ms_per_sample": avg_ms_per_sample,
        "sacrebleu_version": sacrebleu.__version__,
        "metrics": overall_metrics,
        "by_type": by_type,
        "worst_10_examples": {
            "sentence": worst_10_sentence,
            "dictionary": worst_10_dictionary,
        },
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print("-" * 72, flush=True)
    print(
        f"Değerlendirilen Kayıt : {len(records)} | Süre: {elapsed_sec} sn "
        f"| Ortalama Hız: {avg_ms_per_sample:.1f} ms/örnek",
        flush=True,
    )
    print(
        f"Genel Skorlar         : chrF++ = {overall_metrics['chrf_pp']:.2f} | BLEU = {overall_metrics['bleu']:.2f}",
        flush=True,
    )
    for grp, stats in by_type.items():
        print(
            f"  - {grp:<10} ({stats['count']:>3}): chrF++ = {stats['chrf_pp']:.2f} | BLEU = {stats['bleu']:.2f}",
            flush=True,
        )

    for grp_title, grp_list in (
        ("En Kötü Cümle Çevirileri (sentence)", worst_10_sentence),
        ("En Kötü Sözlük Çevirileri (dictionary)", worst_10_dictionary),
    ):
        print(f"\n{grp_title} (Top {len(grp_list)}):", flush=True)
        for rank, ex in enumerate(grp_list, start=1):
            print(
                f"  #{rank} [idx={ex['index']}] chrF++={ex['chrf_pp']:.2f}, BLEU={ex['bleu']:.2f}\n"
                f"     Girdi  : {ex['input']}\n"
                f"     Hedef  : {ex['reference']}\n"
                f"     Tahmin : {ex['prediction']}",
                flush=True,
            )
    print(f"\nRapor kaydedildi: {args.output}", flush=True)
    print("=" * 72, flush=True)


if __name__ == "__main__":
    main()
