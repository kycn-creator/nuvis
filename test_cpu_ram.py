# -*- coding: utf-8 -*-
"""
Nüvis — CPU Modu Beyin Modeli RAM Tüketimi Ölçüm Betiği
======================================================
CUDA devre dışıyken (CUDA_VISIBLE_DEVICES="") nuvis_arayuz.py içindeki
Transformers + PEFT yükleme akışının süreç (RSS) belleği tüketimini GB cinsinden ölçer.
Orijinal model/adaptör dosyalarına yalnızca salt okunur erişir.
"""

from __future__ import annotations

import os

# CUDA'yı tamamen gizle ve PyTorch yüklenmeden önce CPU modunu zorla
# Windows üzerinde boş string ("") PyTorch'ta CUDA'yı her zaman gizlemediği için "-1" kullanılır.
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import ctypes
import gc
import sys
import time
import types
from pathlib import Path
from typing import Any

# Transformers & huggingface_hub sürüm uyumsuzluk bypass'ı
_dep_dummy = types.ModuleType("transformers.dependency_versions_check")
setattr(_dep_dummy, "dep_version_check", lambda *args, **kwargs: None)
sys.modules["transformers.dependency_versions_check"] = _dep_dummy

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_DIR = Path(__file__).resolve().parent
BEYIN_ADAPTER_DIR = BASE_DIR / "Capa_Beyin_Qwen25_LoRA" / "final_adapter"
BEYIN_BASE_MODEL = "Qwen/Qwen2.5-3B-Instruct"


class _MemoryStatusEx(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


class _ProcessMemoryCounters(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_ulong),
        ("PageFaultCount", ctypes.c_ulong),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def get_system_ram_gb() -> tuple[float, float]:
    """Sistem toplam ve kullanılabilir fiziksel RAM miktarını (GB) döndürür."""
    if os.name == "nt":
        status = _MemoryStatusEx()
        status.dwLength = ctypes.sizeof(_MemoryStatusEx)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return (
                status.ullTotalPhys / (1024**3),
                status.ullAvailPhys / (1024**3),
            )
    try:
        import psutil  # type: ignore

        vm = psutil.virtual_memory()
        return vm.total / (1024**3), vm.available / (1024**3)
    except Exception:
        return 0.0, 0.0


def get_process_rss_gb() -> float:
    """Mevcut Python sürecinin fiziksel bellek (RSS / Working Set) kullanımını GB cinsinden döndürür."""
    try:
        import psutil  # type: ignore

        return psutil.Process(os.getpid()).memory_info().rss / (1024**3)
    except Exception:
        pass

    if os.name == "nt":
        counters = _ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(_ProcessMemoryCounters)
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        fn = getattr(ctypes.windll.kernel32, "K32GetProcessMemoryInfo", None)
        if fn is None:
            fn = ctypes.windll.psapi.GetProcessMemoryInfo
        if fn(handle, ctypes.byref(counters), counters.cb):
            return counters.WorkingSetSize / (1024**3)

    raise RuntimeError("Süreç RSS belleği bu ortamda ölçülemedi.")


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        reconf = getattr(stream, "reconfigure", None)
        if callable(reconf):
            reconf(encoding="utf-8")

    print("=" * 68, flush=True)
    print("Nüvis — CPU Modu Beyin Bellek Ölçümü (Transformers + PEFT)", flush=True)
    print("=" * 68, flush=True)

    if not (BEYIN_ADAPTER_DIR / "adapter_config.json").is_file():
        print(
            f"[HATA] Adaptör klasörü bulunamadı: {BEYIN_ADAPTER_DIR}",
            file=sys.stderr,
            flush=True,
        )
        return 1

    total_ram_gb, avail_before_gb = get_system_ram_gb()
    before_rss_gb = get_process_rss_gb()

    print(f"CUDA_VISIBLE_DEVICES      : {os.environ.get('CUDA_VISIBLE_DEVICES')!r}", flush=True)
    print(f"torch.cuda.is_available() : {torch.cuda.is_available()}", flush=True)
    print(f"Sistem Toplam / Boş RAM   : {total_ram_gb:.2f} GB / {avail_before_gb:.2f} GB", flush=True)
    print(f"Başlangıç Süreç RSS       : {before_rss_gb:.3f} GB", flush=True)

    if avail_before_gb > 0 and avail_before_gb < 6.5:
        print(
            "[Uyarı] Kullanılabilir sistem RAM'i float32 yükleme (~12 GB) için düşük görünüyor; "
            "bellek sınırı aşılırsa güvenli çıkış yapılacaktır.",
            flush=True,
        )

    tokenizer: Any = None
    base_llm: Any = None
    beyin_model: Any = None
    t0 = time.perf_counter()

    try:
        print(f"[1/3] Tokenizer yükleniyor (salt okunur): {BEYIN_ADAPTER_DIR}", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(str(BEYIN_ADAPTER_DIR), use_fast=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        print(f"[2/3] Temel model CPU float32 yükleniyor: {BEYIN_BASE_MODEL}", flush=True)
        base_llm = AutoModelForCausalLM.from_pretrained(
            BEYIN_BASE_MODEL,
            device_map="cpu",
            dtype=torch.float32,
        )
        after_base_rss_gb = get_process_rss_gb()
        print(f"      Temel model sonrası RSS : {after_base_rss_gb:.3f} GB", flush=True)

        print(f"[3/3] LoRA adaptörü bağlanıyor (salt okunur): {BEYIN_ADAPTER_DIR}", flush=True)
        beyin_model = PeftModel.from_pretrained(base_llm, str(BEYIN_ADAPTER_DIR))
        beyin_model.config.use_cache = True
        beyin_model.eval()
        after_peft_rss_gb = get_process_rss_gb()
        model_device = str(next(beyin_model.parameters()).device)

        elapsed = time.perf_counter() - t0
        _, avail_after_gb = get_system_ram_gb()
        delta_gb = after_peft_rss_gb - before_rss_gb

        print("-" * 68, flush=True)
        print(f"Ölçüm Özeti ({elapsed:.2f} sn | Cihaz: {model_device}):", flush=True)
        print(f"  Başlangıç RSS          : {before_rss_gb:.3f} GB", flush=True)
        print(f"  Temel Model Sonrası    : {after_base_rss_gb:.3f} GB", flush=True)
        print(f"  PEFT Bağlandıktan Sonra: {after_peft_rss_gb:.3f} GB", flush=True)
        print(f"  Toplam Model RAM Artışı: +{delta_gb:.3f} GB", flush=True)
        print(f"  Kalan Boş Sistem RAM'i : {avail_after_gb:.2f} GB", flush=True)
        print("=" * 68, flush=True)
        return 0
    except (MemoryError, RuntimeError, OSError) as exc:
        print(
            f"\n[HATA] CPU model yükleme sırasında bellek/sistem hatası oluştu: {exc}",
            file=sys.stderr,
            flush=True,
        )
        return 1
    finally:
        del beyin_model, base_llm, tokenizer
        gc.collect()


if __name__ == "__main__":
    raise SystemExit(main())
