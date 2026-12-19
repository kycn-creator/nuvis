# -*- coding: utf-8 -*-
"""
Nüvis — Beyin v2 LoRA Adaptör Birleştirme Betiği (`merge_beyin_v2.py`)
======================================================================
`Qwen/Qwen2.5-3B-Instruct` temel modelini **4-bit OLMADAN** CPU üzerinde tam
hassasiyetle (`float16` veya `bfloat16`) yükler, `models/lora`
adaptörünü salt okunur bağlar, `merge_and_unload()` çalıştırır ve birleştirilmiş
modeli tokenizer ile birlikte `Nuvis_Beyin_Qwen25_Merged_v2` klasörüne kaydeder.

Kullanım:
    python merge_beyin_v2.py
    python merge_beyin_v2.py --dtype bfloat16 --output-dir Nuvis_Beyin_Qwen25_Merged_v2
"""

from __future__ import annotations

import argparse
import sys
import types
from pathlib import Path
from typing import Any

# Transformers & huggingface_hub sürüm uyumsuzluk bypass'ı
if "transformers.dependency_versions_check" not in sys.modules:
    _dep_dummy = types.ModuleType("transformers.dependency_versions_check")
    setattr(_dep_dummy, "dep_version_check", lambda *args, **kwargs: None)
    sys.modules["transformers.dependency_versions_check"] = _dep_dummy

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_DIR = Path(__file__).resolve().parent
PROTECTED_DIRS = (
    BASE_DIR / "models",
    BASE_DIR / "Nuvis_Beyin_Qwen25_LoRA",
    BASE_DIR / "Nuvis_Beyin_Qwen25_LoRA_v2",
    BASE_DIR / "Nuvis_Goz_TrOCR",
    BASE_DIR / "Goz_Egitim_Seti",
)

DTYPE_MAP: dict[str, torch.dtype] = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Beyin v2 LoRA adaptörünü baz Qwen2.5-3B-Instruct modeliyle birleştirip kaydeder (4-bit yok, CPU)."
    )
    parser.add_argument(
        "--base-model",
        default="Qwen/Qwen2.5-3B-Instruct",
        help="Temel Hugging Face model kimliği veya yerel yol (varsayılan: Qwen/Qwen2.5-3B-Instruct).",
    )
    parser.add_argument(
        "--adapter-dir",
        default="models/lora",
        help="Salt okunur açılacak PEFT LoRA adaptör klasörü (varsayılan: models/lora).",
    )
    parser.add_argument(
        "--output-dir",
        default="Nuvis_Beyin_Qwen25_Merged_v2",
        help="Birleştirilmiş modelin kaydedileceği hedef klasör (varsayılan: Nuvis_Beyin_Qwen25_Merged_v2).",
    )
    parser.add_argument(
        "--dtype",
        choices=("float16", "bfloat16"),
        default="float16",
        help="Birleştirme ve kayıt veri tipi (varsayılan: float16).",
    )
    return parser.parse_args(argv)


def _is_same_or_nested(candidate: Path, protected: Path) -> bool:
    cand_res = candidate.resolve()
    prot_res = protected.resolve()
    return cand_res == prot_res or cand_res.is_relative_to(prot_res)


def _validate_paths(adapter_path: Path, output_path: Path) -> None:
    if not (adapter_path / "adapter_config.json").is_file():
        raise FileNotFoundError(
            f"Adaptör klasöründe 'adapter_config.json' bulunamadı: {adapter_path}"
        )

    for protected in (*PROTECTED_DIRS, adapter_path):
        if _is_same_or_nested(output_path, protected):
            raise ValueError(
                f"Güvenlik engeli: çıktı klasörü korumalı dizin içine yazılamaz: {output_path} "
                f"(korumalı: {protected})"
            )


def _load_base_model_cpu(base_model_name: str, torch_dtype: torch.dtype) -> Any:
    """Baz modeli 4-bit OLMADAN CPU üzerinde yükler (yerel önbellek -> token=False fallback)."""
    try:
        model = AutoModelForCausalLM.from_pretrained(
            base_model_name,
            dtype=torch_dtype,
            device_map="cpu",
            low_cpu_mem_usage=True,
            local_files_only=True,
        )
        print(f"      Baz model yerel önbellekten yüklendi: {base_model_name}", flush=True)
        return model
    except Exception:
        return AutoModelForCausalLM.from_pretrained(
            base_model_name,
            dtype=torch_dtype,
            device_map="cpu",
            low_cpu_mem_usage=True,
            token=False,
        )


def _load_tokenizer(adapter_path: Path) -> Any:
    try:
        return AutoTokenizer.from_pretrained(str(adapter_path), use_fast=True, local_files_only=True)
    except Exception:
        return AutoTokenizer.from_pretrained(str(adapter_path), use_fast=True)


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        reconf = getattr(stream, "reconfigure", None)
        if callable(reconf):
            reconf(encoding="utf-8")

    args = parse_args(argv)
    adapter_path = Path(args.adapter_dir)
    if not adapter_path.is_absolute():
        adapter_path = (BASE_DIR / adapter_path).resolve()

    output_path = Path(args.output_dir)
    if not output_path.is_absolute():
        output_path = (BASE_DIR / output_path).resolve()

    _validate_paths(adapter_path, output_path)
    torch_dtype = DTYPE_MAP[args.dtype]

    print("=" * 72, flush=True)
    print("Nüvis — Beyin v2 LoRA Birleştirme (4-bit Yok, CPU)", flush=True)
    print(f"  Temel Model : {args.base_model}", flush=True)
    print(f"  Adaptör     : {adapter_path} (salt okunur)", flush=True)
    print(f"  Çıktı       : {output_path}", flush=True)
    print(f"  Veri Tipi   : {args.dtype}", flush=True)
    print("=" * 72, flush=True)

    print("[1/4] Baz model CPU üzerinde tam hassasiyetle yükleniyor...", flush=True)
    base_model = _load_base_model_cpu(args.base_model, torch_dtype)

    print("[2/4] PEFT adaptörü bağlanıyor ve merge_and_unload() çalıştırılıyor...", flush=True)
    peft_model: Any = PeftModel.from_pretrained(base_model, str(adapter_path))
    merged_model: Any = peft_model.merge_and_unload()

    print("[3/4] Tokenizer okunuyor...", flush=True)
    tokenizer = _load_tokenizer(adapter_path)

    print(f"[4/4] Birleştirilmiş model kaydediliyor (safe_serialization=True): {output_path}", flush=True)
    output_path.mkdir(parents=True, exist_ok=True)
    merged_model.save_pretrained(str(output_path), safe_serialization=True)
    tokenizer.save_pretrained(str(output_path))

    print("\n[Tamam] Beyin v2 birleştirme başarıyla tamamlandı!", flush=True)
    print("Sonraki adım (GGUF Q4_K_M dönüşümü):", flush=True)
    print(
        f'  python <llama.cpp>/convert_hf_to_gguf.py "{output_path}" --outfile nuvis_beyin_v2_f16.gguf',
        flush=True,
    )
    print(
        "  llama-quantize nuvis_beyin_v2_f16.gguf models/gguf/nuvis-beyin-q8_0.gguf Q8_0\n"
        "  llama-quantize nuvis_beyin_v2_f16.gguf models/gguf/nuvis-beyin-q4_k_m.gguf Q4_K_M",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
