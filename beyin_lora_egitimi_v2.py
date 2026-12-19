# -*- coding: utf-8 -*-
"""
Nüvis — Beyin v2 Qwen2.5-3B-Instruct QLoRA Eğitim Betiği (`beyin_lora_egitimi_v2.py`)
=====================================================================================
Orijinal `beyin_lora_egitimi.py` ve `Nuvis_Beyin_Qwen25_LoRA` klasörlerine dokunmadan:
  - Eğitim veri seti: `beyin_train_v2.jsonl`
  - Doğrulama seti  : `beyin_val_v2_clean.jsonl`
  - Çıktı klasörü   : `Nuvis_Beyin_Qwen25_LoRA_v2/final_adapter`
  - Hızlı test      : `--max-steps 2` vb. argüman desteği
"""

from __future__ import annotations

import argparse
import json
import logging
import os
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

import torch
from datasets import Dataset
from peft import LoraConfig, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainerCallback,
)
from trl import SFTConfig, SFTTrainer

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_TRAIN = BASE_DIR / "beyin_train_v2.jsonl"
DEFAULT_VAL = BASE_DIR / "beyin_val_v2_clean.jsonl"
DEFAULT_OUT = BASE_DIR / "Nuvis_Beyin_Qwen25_LoRA_v2"
BEYIN_V2_LOG_PATH = BASE_DIR / "beyin_egitimi_v2.log"

PROTECTED_OUTPUT_DIRS = (
    BASE_DIR / "models",
    BASE_DIR / "Nuvis_Beyin_Qwen25_LoRA",
    BASE_DIR / "Nuvis_Goz_TrOCR",
    BASE_DIR / "Goz_Egitim_Seti",
)


class SyncFileHandler(logging.FileHandler):
    """Her log satırında os.fsync çağırarak açık terminal/editör sekmesini anında yeniler."""

    def flush(self) -> None:
        super().flush()
        if self.stream and hasattr(self.stream, "fileno"):
            try:
                os.fsync(self.stream.fileno())
            except OSError:
                pass


log = logging.getLogger("nuvis_beyin_v2")


def _validate_output_dir(output_dir: Path) -> Path:
    """Eski v1 model/veri klasörlerinin üzerine yazmayı kod seviyesinde engeller."""
    resolved = output_dir.resolve()
    for protected in PROTECTED_OUTPUT_DIRS:
        prot_res = protected.resolve()
        if resolved == prot_res or resolved.is_relative_to(prot_res):
            raise ValueError(
                f"Güvenlik engeli: Beyin v2 çıktısı korumalı v1 klasörüne yazılamaz: {resolved} "
                f"(korumalı: {prot_res})"
            )
    return resolved


class LiveBeyinV2Callback(TrainerCallback):
    """Terminalde ve log dosyasında Loss + v2 çeviri örneklemesini canlı gösterir."""

    def __init__(self, val_rows: list[dict], tokenizer: Any, sample_every: int = 100):
        self.sentence_rows = [
            r
            for r in val_rows
            if len(r.get("messages", [])) >= 3
            and "Latin Osmanlıca Metin:" in str(r["messages"][1].get("content", ""))
        ] or val_rows
        self.tokenizer = tokenizer
        self.sample_every = sample_every
        self.t0 = time.time()

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs or state.global_step == 0:
            return
        if "loss" in logs:
            elapsed = time.time() - self.t0
            steps_per_sec = state.global_step / elapsed if elapsed > 0 else 0
            rem_steps = max(0, state.max_steps - state.global_step)
            eta_min = (rem_steps / steps_per_sec) / 60 if steps_per_sec > 0 else 0
            vram_gb = torch.cuda.memory_allocated(0) / (1024**3)
            pct = 100.0 * state.global_step / max(1, state.max_steps)
            log.info(
                "[BEYİN v2] Adım %d/%d (%.1f%%) | Epoch %.2f | Loss: %.4f | LR: %.2e | VRAM: %.2f GB | Kalan: ~%.1f dk",
                state.global_step,
                state.max_steps,
                pct,
                state.epoch or 0.0,
                float(logs["loss"]),
                float(logs.get("learning_rate", 0.0)),
                vram_gb,
                eta_min,
            )
        if "eval_loss" in logs:
            log.info(
                "=== [BEYİN v2 DOĞRULAMA - Adım %d] | Eval Loss: %.4f ===",
                state.global_step,
                float(logs["eval_loss"]),
            )

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if state.global_step == 0 or state.global_step % self.sample_every != 0 or model is None:
            return
        model.eval()
        device = next(model.parameters()).device
        indices = [
            (state.global_step // self.sample_every + k) % len(self.sentence_rows)
            for k in range(2)
        ]
        log.info("--- [BEYİN v2 CANLI ÇEVİRİ TESTİ - Adım %d] ---", state.global_step)
        with torch.no_grad():
            for idx in indices:
                msgs = self.sentence_rows[idx]["messages"]
                prompt_msgs = msgs[:2]
                gt_text = str(msgs[2]["content"])
                user_content = str(msgs[1]["content"])
                src_text = user_content.split("Latin Osmanlıca Metin:", 1)[-1].strip()
                prompt_str = str(
                    self.tokenizer.apply_chat_template(
                        prompt_msgs, tokenize=False, add_generation_prompt=True
                    )
                )
                inputs = self.tokenizer(prompt_str, return_tensors="pt").to(device)
                gen_ids = model.generate(
                    **inputs,
                    max_new_tokens=128,
                    do_sample=False,
                    pad_token_id=self.tokenizer.pad_token_id,
                )
                input_len = int(inputs["input_ids"].shape[1])
                new_tokens = gen_ids[0][input_len:]
                pred_text = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
                log.info(
                    "  Osmanlıca : %s\n  Gerçek    : %s\n  Model     : %s",
                    src_text,
                    gt_text,
                    pred_text,
                )
        model.train()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Nüvis — Beyin v2 (RAG + OCR Dayanıklı) QLoRA Eğitimi")
    p.add_argument(
        "--model",
        default="Qwen/Qwen2.5-3B-Instruct",
        help="Temel model (8GB VRAM için Qwen/Qwen2.5-3B-Instruct)",
    )
    p.add_argument("--train-file", type=Path, default=DEFAULT_TRAIN)
    p.add_argument("--val-file", type=Path, default=DEFAULT_VAL)
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument(
        "--max-steps",
        type=int,
        default=-1,
        help="Pozitif verilirse eğitimi belirtilen adım sayısıyla sınırlar (hızlı deneme için ör. 2).",
    )
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--max-seq-len", type=int, default=384)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--resume", action="store_true", help="Son checkpoint'ten devam et")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    for stream in (sys.stdout, sys.stderr):
        reconf = getattr(stream, "reconfigure", None)
        if callable(reconf):
            reconf(encoding="utf-8")

    args = parse_args(argv)
    out_dir = _validate_output_dir(args.output_dir)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
        handlers=[
            logging.StreamHandler(sys.stdout),
            SyncFileHandler(BEYIN_V2_LOG_PATH, mode="w", encoding="utf-8"),
        ],
    )
    for noisy in ("httpx", "urllib3", "huggingface_hub", "datasets"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    assert torch.cuda.is_available(), "CUDA destekli GPU bulunamadı!"
    device_name = torch.cuda.get_device_name(0)
    bf16_ok = torch.cuda.is_bf16_supported()
    log.info("=========================================================================")
    log.info("BEYİN v2 (Qwen2.5-3B-Instruct 4-Bit QLoRA + RAG + OCR Noise) EĞİTİMİ")
    log.info("GPU: %s | BF16: %s | Çıktı: %s", device_name, bf16_ok, out_dir)

    train_rows = [
        json.loads(line)
        for line in args.train_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    val_rows = [
        json.loads(line)
        for line in args.val_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    train_ds: Any = Dataset.from_list(train_rows)
    val_ds: Any = Dataset.from_list(val_rows)

    log.info(
        "Beyin v2 Veri Seti -> Eğitim: %d (%s) | Doğrulama: %d (%s)",
        len(train_rows), args.train_file.name, len(val_rows), args.val_file.name,
    )

    try:
        tokenizer: Any = AutoTokenizer.from_pretrained(
            args.model, use_fast=True, local_files_only=True
        )
        log.info("Tokenizer yerel önbellekten yüklendi: %s", args.model)
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True, token=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16 if bf16_ok else torch.float16,
    )

    try:
        model: Any = AutoModelForCausalLM.from_pretrained(
            args.model,
            quantization_config=bnb_config,
            device_map="auto",
            dtype=torch.bfloat16 if bf16_ok else torch.float16,
            local_files_only=True,
        )
        log.info("Temel model yerel önbellekten yüklendi: %s", args.model)
    except Exception:
        model = AutoModelForCausalLM.from_pretrained(
            args.model,
            quantization_config=bnb_config,
            device_map="auto",
            dtype=torch.bfloat16 if bf16_ok else torch.float16,
            token=False,
        )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model)

    peft_config: Any = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )

    is_short_run = args.max_steps > 0 and args.max_steps < 300
    sft_config: Any = SFTConfig(
        output_dir=str(out_dir),
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=0 if is_short_run else 100,
        weight_decay=0.01,
        bf16=bf16_ok,
        fp16=not bf16_ok,
        gradient_checkpointing=True,
        optim="paged_adamw_8bit",
        logging_steps=1 if is_short_run else 20,
        eval_strategy="no" if is_short_run else "steps",
        eval_steps=300,
        save_strategy="no" if is_short_run else "steps",
        save_steps=300,
        save_total_limit=2,
        load_best_model_at_end=False if is_short_run else True,
        max_length=args.max_seq_len,
        report_to="none",
    )

    live_cb = LiveBeyinV2Callback(val_rows=val_rows, tokenizer=tokenizer, sample_every=100)

    trainer: Any = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        peft_config=peft_config,
        callbacks=[live_cb],
    )

    if trainer.model is not None:
        trainable_params = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
        all_param = sum(p.numel() for p in trainer.model.parameters())
        log.info(
            "Beyin v2 Modeli Hazır: %s | Eğitilebilir LoRA: %.2fM / Toplam: %.1fM (%.2f%%)",
            args.model, trainable_params / 1e6, all_param / 1e6, 100 * trainable_params / max(1, all_param),
        )

    trainer.train(resume_from_checkpoint=args.resume)

    final_dir = out_dir / "final_adapter"
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    log.info("BEYİN v2 EĞİTİMİ TAMAMLANDI! LoRA adaptörü kaydedildi: %s", final_dir)


if __name__ == "__main__":
    main()
