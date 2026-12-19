# -*- coding: utf-8 -*-
"""
Nüvis v1.0.0 — Osmanlıca Okuma ve Çeviri Web Arayüzü
====================================================
- Göz (OCR)     : models/ocr (TrOCR + Yatay Aynalama)
- Beyin (LLM)   : models/gguf/nuvis-beyin-q8_0.gguf | nuvis-beyin-q4_k_m.gguf | models/lora (Qwen2.5-3B-Instruct QLoRA)
- Sözlük        : osmanlica_turkce_sozluk.json (9.965 Osmanlıca-Türkçe madde)

Çalıştırma:
    python app.py
Tarayıcı:
    http://localhost:8000
"""

from __future__ import annotations

import base64
import io
import json
import os
import re
import sys
import time
import types
import urllib.error
import urllib.request
import zipfile

# Transformers & huggingface_hub sürüm uyumsuzluk bypass'ı
_dep_dummy = types.ModuleType("transformers.dependency_versions_check")
setattr(_dep_dummy, "dep_version_check", lambda *args, **kwargs: None)
sys.modules["transformers.dependency_versions_check"] = _dep_dummy

from pathlib import Path
from typing import Any

import cv2
import jiwer
import numpy as np
import torch
import uvicorn
from fastapi import FastAPI
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from peft import PeftModel
from PIL import Image, ImageOps
from pydantic import BaseModel
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrOCRProcessor,
    VisionEncoderDecoderModel,
)

from dilimleyici_v2 import segment_page_v2
from sozluk_rag import OsmanlicaSozlukRAG, build_user_prompt

BASE_DIR = Path(__file__).resolve().parent
HF_MODELS_REPO = "EnsarKycn/nuvis-v1-models"
HF_MODELS_URL = f"https://huggingface.co/{HF_MODELS_REPO}"
HF_DOWNLOAD_CMD = (
    'python -c "from huggingface_hub import snapshot_download; '
    f"snapshot_download('{HF_MODELS_REPO}', local_dir='models')\""
)
MODELS_DIR = BASE_DIR / "models"
GOZ_MODEL_DIR = MODELS_DIR / "ocr"
BEYIN_ADAPTER_DIR = MODELS_DIR / "lora"
BEYIN_ADAPTER_V2_DIR = BEYIN_ADAPTER_DIR
BEYIN_ADAPTER_V1_DIR = BASE_DIR / "Nuvis_Beyin_Qwen25_LoRA" / "final_adapter"
BEYIN_GGUF_Q8_PATH = MODELS_DIR / "gguf" / "nuvis-beyin-q8_0.gguf"
BEYIN_GGUF_Q4_PATH = MODELS_DIR / "gguf" / "nuvis-beyin-q4_k_m.gguf"
BEYIN_GGUF_DEFAULT_PATH = BEYIN_GGUF_Q8_PATH
OLLAMA_DEFAULT_URL = "http://127.0.0.1:11434"
OLLAMA_DEFAULT_MODELS: tuple[str, ...] = ("nuvis-beyin-v2-q8", "nuvis-beyin-v2")
OLLAMA_DEFAULT_MODEL = OLLAMA_DEFAULT_MODELS[0]
OLLAMA_HEALTH_TIMEOUT_SEC = 2.0
OLLAMA_GENERATE_TIMEOUT_SEC = 120.0
BEYIN_BASE_MODEL = "Qwen/Qwen2.5-3B-Instruct"
BEYIN_STOP_TOKENS: tuple[str, ...] = ("<|im_end|>", "<|endoftext|>")
BEYIN_REPETITION_PENALTY = 1.05
BEYIN_GGUF_OLLAMA_REPEAT_PENALTY = 1.0
BEYIN_MIN_NEW_TOKENS = 128
BEYIN_MAX_NEW_TOKENS = 512
OCR_CONTEXT_MAX_CHARS = 500
GOZ_BATCH_SIZE = max(1, int(os.environ.get("NUVIS_GOZ_BATCH_SIZE", "8")))
VAL_JSONL = BASE_DIR / "Goz_Egitim_Seti" / "goz_val.jsonl"
DATA_DIR = BASE_DIR / "Goz_Egitim_Seti"
DICT_PATH = BASE_DIR / "osmanlica_turkce_sozluk.json"

RELEASE_BASE_URL = os.environ.get(
    "NUVIS_RELEASE_BASE_URL",
    "https://github.com/kycn-creator/nuvis/releases/download/v1.0.0",
).rstrip("/")
GOZ_ZIP_NAME = "Nuvis_Goz_TrOCR_final_model.zip"
BEYIN_ZIP_NAME = "Nuvis_Beyin_Qwen25_LoRA_final_adapter.zip"

SYSTEM_PROMPT = (
    "Sen Osmanlıca metinleri bağlamına uygun şekilde günümüz modern Türkçesine "
    "çeviren uzman bir tarih ve dil asistanısın."
)

app = FastAPI(title="Nüvis v1.0 — Osmanlıca Okuma ve Çeviri Platformu")
app.mount("/assets", StaticFiles(directory=str(BASE_DIR / "assets")), name="assets")


class EngineState:
    goz_processor: Any = None
    goz_model: Any = None
    goz_dtype: torch.dtype = torch.float32
    beyin_tokenizer: Any = None
    beyin_model: Any = None
    beyin_backend: BeyinBackend | None = None
    beyin_backend_name: str = "unloaded"
    beyin_adapter_source: str = "unloaded"
    sozluk_rag: OsmanlicaSozlukRAG | None = None
    sozluk: dict[str, str] = {}
    samples: list[dict[str, Any]] = []
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


state = EngineState()


def pil_to_base64(img: Image.Image, fmt: str = "JPEG") -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format=fmt, quality=90)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    mime = "image/jpeg" if fmt.upper() == "JPEG" else "image/png"
    return f"data:{mime};base64,{b64}"


def base64_to_pil(data_url: str) -> Image.Image:
    if "," in data_url:
        data_url = data_url.split(",", 1)[1]
    raw = base64.b64decode(data_url)
    return Image.open(io.BytesIO(raw)).convert("RGB")


def segment_lines_opencv(pil_img: Image.Image) -> tuple[list[tuple[int, int, int, int]], Image.Image]:
    """
    Tam sayfa veya çok satırlı bir Osmanlıca belge görselini OpenCV yatay projeksiyon
    ve morfolojik satır birleştirme ile yukarıdan aşağıya satır kutularına böler.
    """
    rgb = np.array(pil_img.convert("RGB"))
    h, w, _ = rgb.shape
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    # Arka plan aydınlatma farklarını dengele ve ikili (binary) görüntüye çevir
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    thresh = cv2.adaptiveThreshold(
        blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 35, 15
    )

    # Yatayda harfleri ve kelimeleri birleştirerek satır şeritleri oluştur
    kernel_w = max(25, w // 30)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_w, 3))
    dilated = cv2.dilate(thresh, kernel, iterations=1)

    # Yatay projeksiyon profili + bağlı bileşen analizi
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(dilated, connectivity=8)

    raw_boxes: list[tuple[int, int, int, int]] = []
    min_w = max(40, int(w * 0.08))
    min_h = max(14, int(h * 0.012))

    for i in range(1, num_labels):
        x, y, bw, bh, area = stats[i]
        if bw < min_w or bh < min_h or area < 200:
            continue
        if bh > h * 0.6:
            continue
        raw_boxes.append((int(x), int(y), int(x + bw), int(y + bh)))

    if not raw_boxes:
        return [(0, 0, w, h)], pil_img

    # Aynı satır hizasındaki kutuları (dikey örtüşmesi yüksek olanları) tek satırda birleştir
    raw_boxes.sort(key=lambda b: b[1])
    merged: list[list[int]] = []
    for box in raw_boxes:
        x1, y1, x2, y2 = box
        placed = False
        for m in merged:
            my1, my2 = m[1], m[3]
            overlap = min(y2, my2) - max(y1, my1)
            min_height = min(y2 - y1, my2 - my1)
            if overlap > 0.45 * min_height:
                m[0] = min(m[0], x1)
                m[1] = min(m[1], y1)
                m[2] = max(m[2], x2)
                m[3] = max(m[3], y2)
                placed = True
                break
        if not placed:
            merged.append([x1, y1, x2, y2])

    # Satır kutularına üst/alt/yan nefes payı (padding) ekle
    final_boxes: list[tuple[int, int, int, int]] = []
    annotated: Any = rgb.copy()
    pad_y = max(4, int(h * 0.006))
    pad_x = max(8, int(w * 0.01))

    for idx, (x1, y1, x2, y2) in enumerate(merged, start=1):
        px1 = max(0, x1 - pad_x)
        py1 = max(0, y1 - pad_y)
        px2 = min(w, x2 + pad_x)
        py2 = min(h, y2 + pad_y)
        final_boxes.append((px1, py1, px2, py2))
        cv2.rectangle(annotated, (px1, py1), (px2, py2), (212, 168, 83), 2)  # type: ignore[call-overload]
        cv2.putText(  # type: ignore[call-overload]
            annotated,
            f"#{idx}",
            (max(4, px1 + 4), max(18, py1 + 18)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (180, 40, 40),
            2,
            cv2.LINE_AA,
        )

    return final_boxes, Image.fromarray(annotated)


def goz_read_lines(
    line_imgs: list[Image.Image], batch_size: int = GOZ_BATCH_SIZE
) -> list[str]:
    """Osmanlıca satır görsellerini yatay aynalayarak Göz (TrOCR) modeliyle toplu okur."""
    assert state.goz_processor is not None and state.goz_model is not None
    if not line_imgs:
        return []

    chunk_size = max(1, int(batch_size))
    model_dtype = state.goz_dtype
    results: list[str] = []
    with torch.inference_mode():
        for i in range(0, len(line_imgs), chunk_size):
            mirrored_chunk = [
                ImageOps.mirror(img.convert("RGB")) for img in line_imgs[i : i + chunk_size]
            ]
            pix = (
                state.goz_processor(images=mirrored_chunk, return_tensors="pt")
                .pixel_values.to(device=state.device, dtype=model_dtype)
            )
            gen_ids = state.goz_model.generate(
                pix,
                max_new_tokens=96,
                num_beams=2,
                use_cache=True,
            )
            decoded = state.goz_processor.batch_decode(gen_ids, skip_special_tokens=True)
            results.extend(text.strip() for text in decoded)
    return results


def goz_read_line(line_img: Image.Image) -> str:
    """Tek bir Osmanlıca satır görselini yatay aynalayarak Göz (TrOCR) modeliyle okur."""
    return goz_read_lines([line_img], batch_size=1)[0]


def resolve_beyin_adapter_dir(
    v2_dir: Path | None = None,
    v1_dir: Path | None = None,
) -> tuple[Path, str]:
    """Beyin LoRA adaptör klasörünü seçer: NUVIS_BEYIN_ADAPTER_DIR > models/lora > varsa legacy v1."""
    env_val = os.environ.get("NUVIS_BEYIN_ADAPTER_DIR", "").strip()
    if env_val:
        candidate = Path(env_val)
        resolved = candidate if candidate.is_absolute() else (BASE_DIR / candidate)
        return resolved, "env:NUVIS_BEYIN_ADAPTER_DIR"

    target_v2 = v2_dir if v2_dir is not None else BEYIN_ADAPTER_DIR
    target_v1 = v1_dir if v1_dir is not None else BEYIN_ADAPTER_V1_DIR
    if (target_v2 / "adapter_config.json").is_file():
        return target_v2, "models/lora"

    if (target_v1 / "adapter_config.json").is_file():
        print(
            f"[Uyarı] Beyin v2 adaptörü bulunamadı ({target_v2}); legacy v1 adaptörüne düşülüyor: {target_v1}",
            flush=True,
        )
        return target_v1, "v1-fallback"

    return target_v2, "models/lora"


def resolve_gguf_path() -> Path:
    """NUVIS_GGUF_PATH ortam değişkenini veya mevcut ilk GGUF yolunu (models/gguf Q8 -> Q4) döndürür."""
    env_val = os.environ.get("NUVIS_GGUF_PATH", "").strip()
    if env_val:
        candidate = Path(env_val)
        return candidate if candidate.is_absolute() else (BASE_DIR / candidate)
    for path in (BEYIN_GGUF_Q8_PATH, BEYIN_GGUF_Q4_PATH):
        if path.is_file():
            return path
    return BEYIN_GGUF_DEFAULT_PATH


def _import_llama_cls() -> Any | None:
    """llama-cpp-python kuruluysa Llama sınıfını döndürür, yoksa None verir."""
    try:
        from llama_cpp import Llama  # type: ignore

        return Llama
    except (ImportError, OSError):
        return None


def _ollama_quant_label(model_name: str) -> str:
    """Ollama model adına göre okunabilir kuantalama etiketini döndürür."""
    low = model_name.lower()
    base = low[:-7] if low.endswith(":latest") else low
    if "q8" in base:
        return "Q8_0"
    if "q6" in base:
        return "Q6_K"
    if "q5" in base:
        return "Q5_K_M"
    if "q4" in base or base == "nuvis-beyin-v2":
        return "Q4_K_M"
    return "GGUF"


def resolve_ollama_candidates() -> tuple[str, list[str]]:
    """NUVIS_OLLAMA_URL ve model aday listesini döndürür (env yoksa: q8 -> q4 önceliği)."""
    base_url = os.environ.get("NUVIS_OLLAMA_URL", OLLAMA_DEFAULT_URL).strip().rstrip("/")
    env_model = os.environ.get("NUVIS_OLLAMA_MODEL", "").strip()
    models = [env_model] if env_model else list(OLLAMA_DEFAULT_MODELS)
    return (base_url or OLLAMA_DEFAULT_URL), models


def resolve_ollama_config() -> tuple[str, str]:
    """NUVIS_OLLAMA_URL ve öncelikli Ollama model adını döndürür."""
    base_url, models = resolve_ollama_candidates()
    return base_url, models[0]


def find_available_ollama_model(
    base_url: str | None = None,
    model_name: str | None = None,
    timeout: float = OLLAMA_HEALTH_TIMEOUT_SEC,
) -> tuple[bool, str | None, str]:
    """Yerel Ollama /api/tags çıktısından öncelik sırasına göre ilk mevcut modeli seçer."""
    cfg_url, cfg_candidates = resolve_ollama_candidates()
    url = (base_url or cfg_url).rstrip("/")
    candidates = [model_name.strip()] if (model_name and model_name.strip()) else cfg_candidates
    tags_url = f"{url}/api/tags"
    try:
        req = urllib.request.Request(tags_url, headers={"Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        models = payload.get("models", []) if isinstance(payload, dict) else []
        available_names = [
            str(item.get("name") or item.get("model") or "").strip()
            for item in models
            if isinstance(item, dict)
        ]
        available_set = {n for n in available_names if n}
        for target in candidates:
            accepted = [target]
            if ":" not in target:
                accepted.append(f"{target}:latest")
            elif target.endswith(":latest"):
                accepted.append(target[: -len(":latest")])
            for acc in accepted:
                if acc in available_set:
                    return True, target, f"Ollama hazır ({acc})"
        return False, None, f"Ollama erişilebilir ancak aday modeller ({candidates}) bulunamadı"
    except (urllib.error.URLError, TimeoutError, OSError, ValueError, json.JSONDecodeError) as exc:
        return False, None, f"Ollama erişilemedi ({exc})"


def check_ollama_available(
    base_url: str | None = None,
    model_name: str | None = None,
    timeout: float = OLLAMA_HEALTH_TIMEOUT_SEC,
) -> tuple[bool, str]:
    """Yerel Ollama servisine kısa timeout ile GET /api/tags atıp hedef modelin varlığını kontrol eder."""
    ok, _chosen, msg = find_available_ollama_model(
        base_url=base_url,
        model_name=model_name,
        timeout=timeout,
    )
    return ok, msg


def decide_beyin_backend(
    gguf_path: Path | None = None,
    llama_cls: Any | None = None,
    ollama_checker: Any | None = None,
    backend_pref: str | None = None,
) -> tuple[str, Path | str, str]:
    """
    NUVIS_BEYIN_BACKEND önceliğine göre aktif Beyin backend'ini belirler.
    Varsayılan 'auto' sırası: GGUF (llama_cpp) -> Ollama -> Transformers/PEFT.
    """
    pref = (
        backend_pref
        if backend_pref is not None
        else os.environ.get("NUVIS_BEYIN_BACKEND", "auto")
    ).strip().lower() or "auto"

    target_gguf = gguf_path if gguf_path is not None else resolve_gguf_path()
    resolved_llama = llama_cls if llama_cls is not None else _import_llama_cls()
    ollama_url, ollama_model = resolve_ollama_config()
    env_ollama_model = os.environ.get("NUVIS_OLLAMA_MODEL", "").strip() or None

    def _probe_ollama() -> tuple[bool, str, str]:
        if ollama_checker is not None:
            ok, msg = ollama_checker(ollama_url, ollama_model)
            return ok, ollama_model, msg
        ok, chosen, msg = find_available_ollama_model(ollama_url, env_ollama_model)
        return ok, (chosen or ollama_model), msg

    if pref == "transformers":
        return ("transformers", resolve_beyin_adapter_dir()[0], "NUVIS_BEYIN_BACKEND=transformers")

    if pref == "gguf":
        if target_gguf.is_file() and resolved_llama is not None:
            return ("gguf", target_gguf, "NUVIS_BEYIN_BACKEND=gguf")
        return (
            "transformers",
            resolve_beyin_adapter_dir()[0],
            "NUVIS_BEYIN_BACKEND=gguf istendi ancak GGUF/llama_cpp hazır değil",
        )

    if pref == "ollama":
        ok, chosen_model, ollama_msg = _probe_ollama()
        if ok:
            return ("ollama", f"{ollama_url}|{chosen_model}", f"NUVIS_BEYIN_BACKEND=ollama ({ollama_msg})")
        return (
            "transformers",
            resolve_beyin_adapter_dir()[0],
            f"NUVIS_BEYIN_BACKEND=ollama istendi ancak erişilemedi ({ollama_msg})",
        )

    # Varsayılan auto önceliği: 1) GGUF -> 2) Ollama -> 3) Transformers/PEFT
    if target_gguf.is_file() and resolved_llama is not None:
        return ("gguf", target_gguf, "GGUF dosyası ve llama_cpp mevcut")

    ok, chosen_model, ollama_msg = _probe_ollama()
    if ok:
        return ("ollama", f"{ollama_url}|{chosen_model}", ollama_msg)

    if not target_gguf.is_file() and resolved_llama is None:
        gguf_reason = f"GGUF dosyası bulunamadı ({target_gguf.name}) ve llama_cpp kurulu değil"
    elif not target_gguf.is_file():
        gguf_reason = f"GGUF dosyası bulunamadı ({target_gguf})"
    else:
        gguf_reason = "llama_cpp (llama-cpp-python) paketi kurulu değil"
    return ("transformers", resolve_beyin_adapter_dir()[0], f"{gguf_reason}; {ollama_msg}")


def get_sozluk_rag() -> OsmanlicaSozlukRAG:
    """OsmanlicaSozlukRAG örneğini tek seferde yükleyip önbellekten döndürür."""
    if state.sozluk_rag is None:
        state.sozluk_rag = OsmanlicaSozlukRAG(DICT_PATH)
    return state.sozluk_rag


def build_beyin_messages(
    ottoman_text: str,
    is_word: bool = False,
    reference_block: str = "",
) -> list[dict[str, str]]:
    """Beyin v2 eğitim ve değerlendirme formatıyla birebir aynı sistem/kullanıcı mesajlarını üretir."""
    clean_text = ottoman_text.strip()
    if is_word:
        user_content = f"Osmanlıca Kelime/Tamlama: {clean_text}"
    else:
        user_content = build_user_prompt(clean_text, reference_block)
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def format_qwen_chat_prompt(
    ottoman_text: str,
    is_word: bool = False,
    tokenizer: Any | None = None,
    reference_block: str = "",
) -> str:
    """GGUF ve Transformers backend'leri için birebir aynı Qwen2.5 ChatML istemini üretir."""
    msgs = build_beyin_messages(
        ottoman_text, is_word=is_word, reference_block=reference_block
    )
    if tokenizer is not None and hasattr(tokenizer, "apply_chat_template"):
        return str(
            tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True
            )
        )
    return (
        f"<|im_start|>system\n{msgs[0]['content']}<|im_end|>\n"
        f"<|im_start|>user\n{msgs[1]['content']}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )


def resolve_repeat_penalty() -> float:
    """GGUF/Ollama için NUVIS_REPEAT_PENALTY ortam değişkenini veya varsayılan 1.0 değerini döndürür."""
    env_val = os.environ.get("NUVIS_REPEAT_PENALTY", "").strip()
    if env_val:
        try:
            parsed = float(env_val)
            if parsed > 0:
                return parsed
        except ValueError:
            pass
    return BEYIN_GGUF_OLLAMA_REPEAT_PENALTY


def compute_dynamic_max_new_tokens(input_tokens: int) -> int:
    """Girdi token uzunluğuna göre kesilmeyi önleyen dinamik üst sınır hesaplar."""
    return min(BEYIN_MAX_NEW_TOKENS, max(BEYIN_MIN_NEW_TOKENS, int(input_tokens * 1.5)))


def _split_oversized_segment(segment: str, max_chars: int) -> list[str]:
    """max_chars üstündeki tek bir cümleyi noktalı virgül/virgül veya kelime sınırından böler."""
    parts = [p.strip() for p in re.split(r"(?<=[;,])\s+", segment.strip()) if p.strip()]
    out: list[str] = []
    cur = ""
    for part in parts:
        candidate = f"{cur} {part}".strip() if cur else part
        if len(candidate) <= max_chars:
            cur = candidate
            continue
        if cur:
            out.append(cur)
            cur = ""
        if len(part) <= max_chars:
            cur = part
            continue
        words = part.split()
        w_cur = ""
        for w in words:
            w_cand = f"{w_cur} {w}".strip() if w_cur else w
            if len(w_cand) <= max_chars:
                w_cur = w_cand
            else:
                if w_cur:
                    out.append(w_cur)
                w_cur = w
        if w_cur:
            cur = w_cur
    if cur:
        out.append(cur)
    return out


def join_ocr_lines_for_context(lines: list[str]) -> str:
    """OCR satırlarını satır sonu tire ve gereksiz boşlukları temizleyerek tek bağlamda birleştirir."""
    acc = ""
    for raw_ln in lines:
        ln = re.sub(r"\s+", " ", (raw_ln or "")).strip()
        if not ln:
            continue
        if not acc:
            acc = ln
        elif re.search(r"[A-Za-zÇĞİÖŞÜçğıöşüÂÎÛÊÔâîûêô]-$", acc):
            acc = f"{acc[:-1]}{ln}"
        else:
            acc = f"{acc} {ln}"
    return re.sub(r"\s+", " ", acc).strip()


def split_context_blocks(text: str, max_chars: int = OCR_CONTEXT_MAX_CHARS) -> list[str]:
    """Kısa metinleri tek blokta tutar; uzun metinleri cümle sınırlarından güvenli bloklara böler."""
    clean = re.sub(r"\s+", " ", (text or "")).strip()
    if not clean:
        return []
    if len(clean) <= max_chars:
        return [clean]

    sentences = [s.strip() for s in re.split(r"(?<=[.!?…])\s+", clean) if s.strip()]
    blocks: list[str] = []
    cur = ""
    for sent in sentences:
        if len(sent) > max_chars:
            if cur:
                blocks.append(cur)
                cur = ""
            blocks.extend(_split_oversized_segment(sent, max_chars))
            continue
        candidate = f"{cur} {sent}".strip() if cur else sent
        if len(candidate) <= max_chars:
            cur = candidate
        else:
            if cur:
                blocks.append(cur)
            cur = sent
    if cur:
        blocks.append(cur)
    return blocks


def clean_beyin_output(raw_text: str) -> str:
    """Model çıktısındaki durma tokenlarını ve kenar boşluklarını temizler."""
    cleaned = raw_text
    cut_pos = len(cleaned)
    for stop_tok in BEYIN_STOP_TOKENS:
        idx = cleaned.find(stop_tok)
        if idx != -1 and idx < cut_pos:
            cut_pos = idx
    return cleaned[:cut_pos].strip()


class BeyinBackend:
    """Beyin (LLM) çıkarım motorları için soyut arayüz."""

    name: str = "unknown"
    description: str = ""

    def translate(
        self,
        ottoman_text: str,
        is_word: bool = False,
        reference_block: str = "",
    ) -> str:
        raise NotImplementedError


class GGUFBeyinBackend(BeyinBackend):
    """llama-cpp-python üzerinden kuantalama destekli hızlı GGUF Beyin motoru."""

    name = "GGUF"

    def __init__(self, gguf_path: Path, has_cuda: bool, llama_cls: Any) -> None:
        self.gguf_path = gguf_path
        env_layers = os.environ.get("NUVIS_GGUF_GPU_LAYERS", "").strip()
        if env_layers:
            try:
                n_gpu_layers = int(env_layers)
            except ValueError:
                n_gpu_layers = -1 if has_cuda else 0
        else:
            n_gpu_layers = -1 if has_cuda else 0
        n_threads = max(1, min(8, os.cpu_count() or 4))
        self.llm: Any = llama_cls(
            model_path=str(gguf_path),
            n_ctx=2048,
            n_gpu_layers=n_gpu_layers,
            n_threads=n_threads,
            verbose=False,
        )
        accel = "CUDA GPU" if n_gpu_layers != 0 else f"CPU ({n_threads} thread)"
        self.description = f"{gguf_path.name} ({accel})"

    def translate(
        self,
        ottoman_text: str,
        is_word: bool = False,
        reference_block: str = "",
    ) -> str:
        clean_text = ottoman_text.strip()
        if not clean_text:
            return ""
        prompt_str = format_qwen_chat_prompt(
            clean_text,
            is_word=is_word,
            tokenizer=None,
            reference_block=reference_block,
        )
        tok_fn = getattr(self.llm, "tokenize", None)
        if callable(tok_fn):
            try:
                prompt_tokens = len(tok_fn(prompt_str.encode("utf-8")))
            except Exception:
                prompt_tokens = max(1, len(prompt_str) // 3)
        else:
            prompt_tokens = max(1, len(prompt_str) // 3)
        max_toks = compute_dynamic_max_new_tokens(prompt_tokens)
        resp = self.llm(
            prompt_str,
            max_tokens=max_toks,
            temperature=0.0,
            repeat_penalty=resolve_repeat_penalty(),
            stop=list(BEYIN_STOP_TOKENS),
            echo=False,
        )
        raw_out = str(resp["choices"][0]["text"])
        return clean_beyin_output(raw_out)


class OllamaBeyinBackend(BeyinBackend):
    """Yerel Ollama HTTP API'si üzerinden harici paketsiz GGUF (Q8_0/Q4_K_M) Beyin motoru."""

    def __init__(
        self,
        base_url: str = OLLAMA_DEFAULT_URL,
        model_name: str = OLLAMA_DEFAULT_MODEL,
        timeout: float = OLLAMA_GENERATE_TIMEOUT_SEC,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name
        self.timeout = float(timeout)
        display_model = model_name[:-7] if model_name.endswith(":latest") else model_name
        quant_tag = _ollama_quant_label(display_model)
        self.name = f"Ollama ({display_model} {quant_tag})"
        self.description = f"{self.base_url} | {display_model} {quant_tag}"

    def translate(
        self,
        ottoman_text: str,
        is_word: bool = False,
        reference_block: str = "",
    ) -> str:
        clean_text = ottoman_text.strip()
        if not clean_text:
            return ""
        prompt_str = format_qwen_chat_prompt(
            clean_text,
            is_word=is_word,
            tokenizer=None,
            reference_block=reference_block,
        )
        prompt_tokens = max(1, len(prompt_str) // 3)
        num_predict = compute_dynamic_max_new_tokens(prompt_tokens)
        body = {
            "model": self.model_name,
            "prompt": prompt_str,
            "raw": True,
            "stream": False,
            "keep_alive": "15m",
            "options": {
                "temperature": 0.0,
                "repeat_penalty": resolve_repeat_penalty(),
                "num_ctx": 2048,
                "num_predict": num_predict,
                "stop": list(BEYIN_STOP_TOKENS),
            },
        }
        req = urllib.request.Request(
            f"{self.base_url}/api/generate",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        raw_out = str(payload.get("response", ""))
        return clean_beyin_output(raw_out)


class TransformersBeyinBackend(BeyinBackend):
    """Mevcut Hugging Face Transformers + PEFT QLoRA Beyin motoru."""

    name = "Transformers/PEFT"

    def __init__(
        self,
        base_model_name: str,
        adapter_dir: Path,
        device: str,
        has_cuda: bool,
        compute_dtype: torch.dtype,
    ) -> None:
        self.device = device
        self.tokenizer: Any = AutoTokenizer.from_pretrained(str(adapter_dir), use_fast=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        base_llm: Any
        if has_cuda:
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=compute_dtype,
            )
            try:
                base_llm = AutoModelForCausalLM.from_pretrained(
                    base_model_name,
                    quantization_config=bnb_config,
                    device_map="auto",
                    dtype=compute_dtype,
                    local_files_only=True,
                )
            except Exception:
                base_llm = AutoModelForCausalLM.from_pretrained(
                    base_model_name,
                    quantization_config=bnb_config,
                    device_map="auto",
                    dtype=compute_dtype,
                    token=False,
                )
        else:
            print(
                "[Uyarı] NVIDIA CUDA GPU algılanmadı — CPU modunda yükleniyor (daha yavaş çalışabilir, ~12 GB RAM gerekir).",
                flush=True,
            )
            try:
                base_llm = AutoModelForCausalLM.from_pretrained(
                    base_model_name,
                    device_map="cpu",
                    dtype=torch.float32,
                    local_files_only=True,
                )
            except Exception:
                base_llm = AutoModelForCausalLM.from_pretrained(
                    base_model_name,
                    device_map="cpu",
                    dtype=torch.float32,
                    token=False,
                )

        beyin_model: Any = PeftModel.from_pretrained(base_llm, str(adapter_dir))
        beyin_model.config.use_cache = True
        beyin_model.config.pad_token_id = self.tokenizer.pad_token_id
        gen_cfg = getattr(beyin_model, "generation_config", None)
        if gen_cfg is not None:
            gen_cfg.pad_token_id = self.tokenizer.pad_token_id
            gen_cfg.do_sample = False
            gen_cfg.temperature = None
            gen_cfg.top_p = None
            gen_cfg.top_k = None
            gen_cfg.max_length = None
        beyin_model.eval()
        self.model = beyin_model

        eos_ids: list[int] = []
        for stop_tok in BEYIN_STOP_TOKENS:
            tid = self.tokenizer.convert_tokens_to_ids(stop_tok)
            if isinstance(tid, int) and tid >= 0 and tid not in eos_ids:
                eos_ids.append(tid)
        if not eos_ids and isinstance(self.tokenizer.eos_token_id, int):
            eos_ids.append(self.tokenizer.eos_token_id)
        self.eos_token_ids: int | list[int] | None = (
            eos_ids[0] if len(eos_ids) == 1 else (eos_ids or None)
        )
        mode_tag = "4-bit CUDA" if has_cuda else "CPU float32"
        ver_tag = adapter_dir.parent.name
        self.description = f"{ver_tag}/{adapter_dir.name} ({mode_tag})"

    def translate(
        self,
        ottoman_text: str,
        is_word: bool = False,
        reference_block: str = "",
    ) -> str:
        clean_text = ottoman_text.strip()
        if not clean_text:
            return ""
        prompt_str = format_qwen_chat_prompt(
            clean_text,
            is_word=is_word,
            tokenizer=self.tokenizer,
            reference_block=reference_block,
        )
        inputs = self.tokenizer(prompt_str, return_tensors="pt").to(self.device)
        in_len = int(inputs["input_ids"].shape[1])
        max_new = compute_dynamic_max_new_tokens(in_len)
        with torch.no_grad():
            gen_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new,
                do_sample=False,
                repetition_penalty=BEYIN_REPETITION_PENALTY,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.eos_token_ids,
            )
        new_tokens = gen_ids[0][in_len:]
        raw_out = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
        return clean_beyin_output(raw_out)


def beyin_translate_with_rag(
    ottoman_text: str,
    is_word: bool = False,
    enable_fuzzy: bool = True,
) -> tuple[str, list[dict[str, Any]]]:
    """Osmanlıca metni RAG sözlük ipuçlarıyla zenginleştirip aktif Beyin backend'i ile çevirir."""
    assert state.beyin_backend is not None
    clean_text = ottoman_text.strip()
    if not clean_text:
        return "", []

    rag_hints: list[dict[str, Any]] = []
    reference_block = ""
    if not is_word and DICT_PATH.is_file():
        rag = get_sozluk_rag()
        hits = rag.retrieve(clean_text, enable_fuzzy=enable_fuzzy)
        if hits:
            reference_block = rag.format_entries(hits)
            for h in hits:
                hint: dict[str, Any] = {
                    "word": h["word"],
                    "meaning": h["meaning"],
                    "match_type": h["match_type"],
                    "score": h["score"],
                }
                if h.get("source_token"):
                    hint["source_token"] = h["source_token"]
                rag_hints.append(hint)

    modern = state.beyin_backend.translate(
        clean_text,
        is_word=is_word,
        reference_block=reference_block,
    )
    return modern, rag_hints


def beyin_translate(ottoman_text: str, is_word: bool = False) -> str:
    """Latin harfli Osmanlıca cümleyi veya kelimeyi aktif Beyin backend'i ile günümüz Türkçesine çevirir."""
    modern, _ = beyin_translate_with_rag(ottoman_text, is_word=is_word)
    return modern


def _download_and_extract_release(zip_name: str, check_file: Path, label: str) -> None:
    """Yerel diskte model ağırlığı yoksa GitHub Releases üzerinden indirip çıkarır."""
    if check_file.exists():
        return

    url = f"{RELEASE_BASE_URL}/{zip_name}"
    tmp_zip = BASE_DIR / f".tmp_{zip_name}"
    print(f"\n[İndirme] '{label}' yerel diskte bulunamadı.", flush=True)
    print(f"[İndirme] GitHub Releases üzerinden indiriliyor: {url}", flush=True)

    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Nuvis/1.0"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            total_size = int(resp.headers.get("Content-Length", 0))
            downloaded = 0
            chunk_size = 1024 * 1024  # 1 MB
            last_pct = -1
            with tmp_zip.open("wb") as out_f:
                while True:
                    chunk = resp.read(chunk_size)
                    if not chunk:
                        break
                    out_f.write(chunk)
                    downloaded += len(chunk)
                    if total_size > 0:
                        pct = int(downloaded * 100 / total_size)
                        if pct != last_pct and (pct % 5 == 0 or pct == 100):
                            mb_done = downloaded / (1024 * 1024)
                            mb_tot = total_size / (1024 * 1024)
                            print(
                                f"\r  -> {label}: %{pct:3d} ({mb_done:.1f} / {mb_tot:.1f} MB)",
                                end="",
                                flush=True,
                            )
                            last_pct = pct
        print("\n[Çıkarma] Arşiv açılıyor...", flush=True)
        base_resolved = BASE_DIR.resolve()
        with zipfile.ZipFile(tmp_zip, "r") as zf:
            for member in zf.infolist():
                dest = (BASE_DIR / member.filename).resolve()
                if not str(dest).startswith(str(base_resolved)):
                    raise RuntimeError(f"Güvensiz arşiv yolu: {member.filename}")
            zf.extractall(BASE_DIR)
        print(f"[Tamam] {label} başarıyla hazırlandı: {check_file.parent}", flush=True)
    except Exception as exc:
        raise RuntimeError(
            f"\n❌ '{label}' indirilemedi ({exc}).\n"
            f"   Beklenen klasör : {check_file.parent}\n"
            f"   İndirme adresi  : {url}\n"
            f"   Çözüm: GitHub Releases (v1.0.0) sayfasından '{zip_name}' dosyasını indirip\n"
            f"   proje ana dizinine ({BASE_DIR}) çıkarın veya modeli kendiniz eğitin."
        ) from exc
    finally:
        if tmp_zip.exists():
            try:
                tmp_zip.unlink()
            except OSError:
                pass


def _missing_model_message(label: str, expected_dir: Path) -> str:
    """Eksik model ağırlıkları için Hugging Face indirme komutunu içeren açık mesaj üretir."""
    return (
        f"\n❌ '{label}' yerel diskte bulunamadı.\n"
        f"   Beklenen klasör : {expected_dir}\n"
        f"   Hugging Face    : {HF_MODELS_URL}\n"
        f"   İndirme komutu  :\n"
        f"     {HF_DOWNLOAD_CMD}\n"
    )


def ensure_models_ready() -> None:
    """Göz ve (gerekliyse) Beyin model ağırlıklarının yerel diskte mevcut olduğundan emin olur."""
    if not (GOZ_MODEL_DIR / "config.json").is_file():
        raise FileNotFoundError(_missing_model_message("Göz (TrOCR OCR Modeli)", GOZ_MODEL_DIR))

    backend_kind, _, _ = decide_beyin_backend()
    if backend_kind not in ("gguf", "ollama"):
        chosen_adapter_dir, _ = resolve_beyin_adapter_dir()
        if not (chosen_adapter_dir / "adapter_config.json").is_file():
            raise FileNotFoundError(
                _missing_model_message("Beyin (Qwen2.5 QLoRA Adaptörü)", chosen_adapter_dir)
            )


def load_engines() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconf = getattr(stream, "reconfigure", None)
        if callable(reconf):
            reconf(encoding="utf-8")

    print("=" * 72, flush=True)
    print("Nüvis v1.0.0 Motorları Başlatılıyor...", flush=True)
    ensure_models_ready()

    has_cuda = torch.cuda.is_available()
    bf16_ok = has_cuda and torch.cuda.is_bf16_supported()
    dt = torch.bfloat16 if bf16_ok else torch.float16

    # 1) GÖZ (TrOCR) Yükle
    print(f"[1/3] Göz (OCR) Modeli yükleniyor: {GOZ_MODEL_DIR}", flush=True)
    goz_dtype = torch.float16 if has_cuda else torch.float32
    goz_processor: Any = TrOCRProcessor.from_pretrained(str(GOZ_MODEL_DIR))
    state.goz_processor = goz_processor
    goz_model: Any = VisionEncoderDecoderModel.from_pretrained(str(GOZ_MODEL_DIR))
    pos_emb = goz_model.decoder.model.decoder.embed_positions
    if hasattr(pos_emb, "weights"):
        pos_emb.weights = pos_emb.get_embedding(
            1024, pos_emb.embedding_dim, pos_emb.padding_idx
        ).to(device=state.device, dtype=goz_dtype)
    goz_model.to(device=state.device, dtype=goz_dtype)
    goz_model.eval()
    goz_cfg = getattr(goz_model, "config", None)
    if goz_cfg is not None:
        goz_cfg.use_cache = True
        dec_cfg = getattr(goz_cfg, "decoder", None)
        if dec_cfg is not None:
            dec_cfg.use_cache = True
    goz_gen_cfg = getattr(goz_model, "generation_config", None)
    if goz_gen_cfg is not None:
        goz_gen_cfg.max_length = None
        goz_gen_cfg.use_cache = True
    state.goz_dtype = goz_dtype
    state.goz_model = goz_model
    print(
        f"      Göz hazır: device={state.device}, dtype={str(goz_dtype).replace('torch.', '')}, "
        f"use_cache=True, batch_size={GOZ_BATCH_SIZE}",
        flush=True,
    )

    # 2) BEYİN (Hibrit: GGUF -> Ollama -> Transformers/PEFT) Yükle
    backend_kind, target_path, reason = decide_beyin_backend()
    backend: BeyinBackend | None = None
    adapter_source = backend_kind
    if backend_kind == "gguf" and isinstance(target_path, Path):
        llama_cls = _import_llama_cls()
        if llama_cls is not None:
            print(f"[2/3] Beyin (GGUF) Modeli yükleniyor: {target_path}", flush=True)
            try:
                backend = GGUFBeyinBackend(
                    gguf_path=target_path,
                    has_cuda=has_cuda,
                    llama_cls=llama_cls,
                )
            except Exception as exc:
                print(
                    f"[Uyarı] GGUF yüklenemedi ({exc}) — Transformers/PEFT fallback moduna geçiliyor.",
                    flush=True,
                )
                backend = None
    elif backend_kind == "ollama":
        if isinstance(target_path, str) and "|" in target_path:
            ollama_url, ollama_model = target_path.split("|", 1)
        else:
            ollama_url, ollama_model = resolve_ollama_config()
        print(f"[2/3] Beyin (Ollama) bağlanıyor: {ollama_url} -> {ollama_model}", flush=True)
        try:
            backend = OllamaBeyinBackend(base_url=ollama_url, model_name=ollama_model)
        except Exception as exc:
            print(
                f"[Uyarı] Ollama başlatılamadı ({exc}) — Transformers/PEFT fallback moduna geçiliyor.",
                flush=True,
            )
            backend = None

    if backend is None:
        chosen_adapter_dir, adapter_source = resolve_beyin_adapter_dir()
        if backend_kind not in ("gguf", "ollama"):
            print(
                f"[2/3] Beyin GGUF/Ollama atlandı ({reason}) -> Transformers/PEFT ({adapter_source}) yükleniyor: {chosen_adapter_dir}",
                flush=True,
            )
        if not (chosen_adapter_dir / "adapter_config.json").is_file():
            raise FileNotFoundError(
                _missing_model_message("Beyin (Qwen2.5 QLoRA Adaptörü)", chosen_adapter_dir)
            )
        peft_backend = TransformersBeyinBackend(
            base_model_name=BEYIN_BASE_MODEL,
            adapter_dir=chosen_adapter_dir,
            device=state.device,
            has_cuda=has_cuda,
            compute_dtype=dt,
        )
        backend = peft_backend
        state.beyin_tokenizer = peft_backend.tokenizer
        state.beyin_model = peft_backend.model
    else:
        state.beyin_tokenizer = None
        state.beyin_model = None

    state.beyin_backend = backend
    state.beyin_backend_name = backend.name
    state.beyin_adapter_source = adapter_source
    print(
        f"      Aktif Beyin Backend: {state.beyin_backend_name} ({backend.description})",
        flush=True,
    )

    # 3) Sözlük (RAG) ve Test Örneklerini Yükle
    print("[3/3] Sözlük (OsmanlicaSozlukRAG) ve Test Galerisi hazırlanıyor...", flush=True)
    if DICT_PATH.exists():
        rag = get_sozluk_rag()
        state.sozluk = {orig_k: meaning for orig_k, _norm_k, meaning in rag.full_entries}
        print(
            f"      Sözlük RAG hazır: tam={len(rag.full_entries)} | RAG indeks={len(rag.exact_index)} tekil + {len(rag.multi_index)} tamlama",
            flush=True,
        )

    if VAL_JSONL.exists():
        val_rows = [
            json.loads(line)
            for line in VAL_JSONL.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        # Farklı eser ve fontlardan seçilmiş 8 doğrulama örneği
        chosen_indices = [0, 7, 15, 22, 30, 58, 73, 120]
        for idx in chosen_indices:
            if idx < len(val_rows):
                row = val_rows[idx]
                img_p = DATA_DIR / row["file_name"]
                if img_p.exists():
                    pil_im = Image.open(img_p).convert("RGB")
                    state.samples.append(
                        {
                            "id": row["file_name"],
                            "ground_truth": row["text"],
                            "image_b64": pil_to_base64(pil_im),
                        }
                    )

    vram_gb = torch.cuda.memory_allocated(0) / (1024**3) if torch.cuda.is_available() else 0.0
    if torch.cuda.is_available():
        print(
            f"Nüvis v1.0.0 Hazır! Beyin Backend: {state.beyin_backend_name} | "
            f"Toplam GPU VRAM Kullanımı: {vram_gb:.2f} GB",
            flush=True,
        )
    else:
        print(
            f"Nüvis v1.0.0 Hazır! (CPU Modu | Beyin Backend: {state.beyin_backend_name})",
            flush=True,
        )
    print("Tarayıcıdan açın -> http://localhost:8000", flush=True)
    print("=" * 72, flush=True)


class OCRRequest(BaseModel):
    image_b64: str
    mode: str = "auto"  # "auto" | "single_line" | "full_page"
    ground_truth: str | None = None
    slicer: str = "v2"  # "v2" (Çok Sütunlu / Otomatik Düzeltme) | "v1" (Klasik)


class TranslateRequest(BaseModel):
    text: str


class DictRequest(BaseModel):
    query: str


@app.get("/api/samples")
def get_samples() -> JSONResponse:
    dict_size = len(state.sozluk)
    if not dict_size and DICT_PATH.is_file():
        dict_size = len(get_sozluk_rag().full_entries)
    return JSONResponse(
        {
            "samples": state.samples,
            "dict_size": dict_size,
            "beyin_backend": state.beyin_backend_name,
        }
    )


@app.post("/api/ocr")
def api_ocr(req: OCRRequest, slicer: str | None = None) -> JSONResponse:
    t0 = time.perf_counter()
    pil_img = base64_to_pil(req.image_b64)
    w, h = pil_img.size
    chosen_slicer = (slicer or req.slicer or "v2").strip().lower()
    if chosen_slicer not in ("v1", "v2"):
        chosen_slicer = "v2"

    # Dilimleyici seçimi: v1 (Klasik) veya v2 (Çok Sütunlu / Otomatik Düzeltme)
    t_slice_start = time.perf_counter()
    if chosen_slicer == "v1":
        if req.mode == "single_line" or (req.mode == "auto" and (h < 180 or (w / max(1, h)) > 3.2)):
            boxes = [(0, 0, w, h)]
            annotated_b64 = pil_to_base64(pil_img)
            is_multiline = False
        else:
            boxes, annotated_pil = segment_lines_opencv(pil_img)
            annotated_b64 = pil_to_base64(annotated_pil)
            is_multiline = len(boxes) > 1
        crops = [pil_img.crop(box) for box in boxes]
        column_count = 1
        skew_angle = 0.0
    else:
        res_v2 = segment_page_v2(
            pil_img,
            force_single_line=(req.mode == "single_line"),
            force_full_page=(req.mode == "full_page"),
        )
        boxes = res_v2.boxes
        crops = res_v2.crops
        annotated_b64 = pil_to_base64(res_v2.annotated_image)
        is_multiline = len(boxes) > 1
        column_count = res_v2.column_count
        skew_angle = res_v2.skew_angle
    t_slice_ms = int(round((time.perf_counter() - t_slice_start) * 1000))

    t_ocr_start = time.perf_counter()
    raw_ottoman_lines = goz_read_lines(crops)
    t_ocr_ms = int(round((time.perf_counter() - t_ocr_start) * 1000))

    unified_ottoman = join_ocr_lines_for_context(raw_ottoman_lines)
    context_blocks = split_context_blocks(unified_ottoman, max_chars=OCR_CONTEXT_MAX_CHARS)

    t_beyin_start = time.perf_counter()
    translated_blocks: list[str] = []
    seen_hint_words: set[str] = set()
    page_rag_hints: list[dict[str, Any]] = []
    for block in context_blocks:
        mod_block, block_hints = beyin_translate_with_rag(block, is_word=False)
        if mod_block:
            translated_blocks.append(mod_block)
        for h in block_hints:
            if h["word"] not in seen_hint_words:
                seen_hint_words.add(h["word"])
                page_rag_hints.append(h)
    t_beyin_ms = int(round((time.perf_counter() - t_beyin_start) * 1000))

    full_ottoman = "\n".join(raw_ottoman_lines)
    full_modern = "\n".join(translated_blocks)
    lines_out: list[dict[str, Any]] = []

    for idx, (crop, ott_text) in enumerate(zip(crops, raw_ottoman_lines), start=1):
        line_modern = full_modern if len(crops) == 1 else ""
        line_hints = page_rag_hints if len(crops) == 1 else []
        line_info: dict[str, Any] = {
            "index": idx,
            "crop_b64": pil_to_base64(crop),
            "ottoman": ott_text,
            "modern": line_modern,
            "rag_hints": line_hints,
        }
        if req.ground_truth and len(boxes) == 1:
            cer = jiwer.cer(req.ground_truth, ott_text)
            line_info["accuracy"] = round(max(0.0, (1.0 - cer) * 100), 1)
            line_info["ground_truth"] = req.ground_truth
        lines_out.append(line_info)

    elapsed = round(time.perf_counter() - t0, 2)
    rag_fuzzy_count = sum(1 for h in page_rag_hints if h.get("match_type") == "fuzzy")
    print(
        f"[OCR] mod={req.mode}({len(crops)} satır) | dilimleme={t_slice_ms}ms | "
        f"trOCR={t_ocr_ms}ms | beyin={t_beyin_ms}ms | "
        f"rag={len(page_rag_hints)}({rag_fuzzy_count} fuzzy) | toplam={elapsed:.2f}s",
        flush=True,
    )
    return JSONResponse(
        {
            "slicer": chosen_slicer,
            "column_count": column_count,
            "skew_angle": skew_angle,
            "is_multiline": is_multiline,
            "line_count": len(boxes),
            "annotated_b64": annotated_b64,
            "full_ottoman": full_ottoman,
            "full_modern": full_modern,
            "lines": lines_out,
            "rag_hints": page_rag_hints,
            "rag_fuzzy_count": rag_fuzzy_count,
            "elapsed_sec": elapsed,
        }
    )


@app.post("/api/translate")
def api_translate(req: TranslateRequest) -> JSONResponse:
    t0 = time.time()
    raw_lines = [ln.strip() for ln in req.text.splitlines() if ln.strip()]
    translated_lines: list[str] = []
    seen_hint_words: set[str] = set()
    all_hints: list[dict[str, Any]] = []
    for ln in raw_lines:
        mod_ln, ln_hints = beyin_translate_with_rag(ln, is_word=False)
        translated_lines.append(mod_ln)
        for h in ln_hints:
            if h["word"] not in seen_hint_words:
                seen_hint_words.add(h["word"])
                all_hints.append(h)
    rag_fuzzy_count = sum(1 for h in all_hints if h.get("match_type") == "fuzzy")
    return JSONResponse(
        {
            "ottoman": req.text,
            "modern": "\n".join(translated_lines),
            "rag_hints": all_hints,
            "rag_fuzzy_count": rag_fuzzy_count,
            "elapsed_sec": round(time.time() - t0, 2),
        }
    )


@app.post("/api/dictionary")
def api_dictionary(req: DictRequest) -> JSONResponse:
    t0 = time.time()
    q = req.query.strip()
    rag = get_sozluk_rag()
    res = rag.search_dictionary(q, limit=8)
    message = None
    if not res["found"] and q:
        message = f"'{q}' kelimesi Osmanlıca sözlükte bulunamadı."
    elif not q:
        message = "Lütfen aramak istediğiniz kelimeyi girin."

    return JSONResponse(
        {
            "query": q,
            "found": res["found"],
            "exact_match": res["exact_match"],
            "matched_word": res["matched_word"],
            "match_type": res["match_type"],
            "message": message,
            "matches": res["matches"],
            "suggestions": res["suggestions"],
            "elapsed_sec": round(time.time() - t0, 4),
        }
    )


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Nüvis v1.0 — Osmanlıca Okuma ve Çeviri Platformu</title>
<style>
  :root {
    --bg: #0d1117;
    --panel: #161b22;
    --panel-alt: #1f2630;
    --border: #30363d;
    --gold: #d4a853;
    --gold-soft: rgba(212, 168, 83, 0.14);
    --text: #e6edf3;
    --muted: #8b949e;
    --green: #3fb950;
    --blue: #58a6ff;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    background: var(--bg);
    color: var(--text);
    font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
    line-height: 1.5;
    padding-bottom: 60px;
  }
  header {
    background: linear-gradient(135deg, #161b22 0%, #1b222d 100%);
    border-bottom: 1px solid var(--border);
    padding: 20px 32px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 16px;
  }
  .brand {
    display: flex;
    align-items: center;
    gap: 14px;
  }
  .brand-badge {
    width: 44px;
    height: 44px;
    border-radius: 10px;
    background: var(--gold-soft);
    border: 1px solid var(--gold);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 22px;
    font-weight: 700;
    color: var(--gold);
  }
  .brand h1 {
    font-size: 21px;
    font-weight: 700;
    color: var(--gold);
    letter-spacing: 0.3px;
  }
  .brand p {
    font-size: 13px;
    color: var(--muted);
  }
  .status-pills {
    display: flex;
    gap: 10px;
    flex-wrap: wrap;
    align-items: center;
  }
  .pill {
    font-size: 12px;
    background: var(--panel-alt);
    border: 1px solid var(--border);
    padding: 6px 12px;
    border-radius: 999px;
    color: var(--text);
    display: flex;
    align-items: center;
    gap: 6px;
  }
  .pill strong { color: var(--gold); }
  .beta-badge {
    background: var(--gold);
    color: #0d1117;
    font-weight: 800;
    font-size: 10px;
    padding: 2px 7px;
    border-radius: 4px;
    letter-spacing: 0.5px;
  }
  .beta-banner {
    background: rgba(212, 168, 83, 0.08);
    border: 1px solid rgba(212, 168, 83, 0.35);
    color: var(--text);
    border-radius: 10px;
    padding: 12px 18px;
    margin-bottom: 22px;
    display: flex;
    align-items: center;
    gap: 12px;
    font-size: 13.5px;
  }
  .beta-banner-icon {
    font-size: 22px;
    line-height: 1;
  }
  .container {
    max-width: 1320px;
    margin: 24px auto;
    padding: 0 24px;
  }
  .tabs {
    display: flex;
    gap: 10px;
    margin-bottom: 22px;
    border-bottom: 1px solid var(--border);
    padding-bottom: 12px;
    flex-wrap: wrap;
  }
  .tab-btn {
    background: var(--panel);
    color: var(--muted);
    border: 1px solid var(--border);
    padding: 10px 18px;
    border-radius: 8px;
    cursor: pointer;
    font-size: 14px;
    font-weight: 600;
    transition: all 0.15s;
  }
  .tab-btn.active, .tab-btn:hover {
    color: var(--gold);
    border-color: var(--gold);
    background: var(--gold-soft);
  }
  .tab-panel { display: none; }
  .tab-panel.active { display: block; }
  .grid-2 {
    display: grid;
    grid-template-columns: 1fr 1.25fr;
    gap: 22px;
  }
  @media (max-width: 980px) {
    .grid-2 { grid-template-columns: 1fr; }
  }
  .card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 20px;
  }
  .card h2 {
    font-size: 16px;
    color: var(--gold);
    margin-bottom: 12px;
    display: flex;
    align-items: center;
    justify-content: space-between;
  }
  .dropzone {
    border: 2px dashed var(--border);
    border-radius: 10px;
    padding: 26px 18px;
    text-align: center;
    cursor: pointer;
    transition: all 0.2s;
    background: rgba(255,255,255,0.01);
  }
  .dropzone:hover, .dropzone.dragover {
    border-color: var(--gold);
    background: var(--gold-soft);
  }
  .dropzone p { color: var(--muted); font-size: 14px; margin-top: 6px; }
  .controls {
    display: flex;
    gap: 10px;
    margin-top: 14px;
    flex-wrap: wrap;
    align-items: center;
  }
  select, input[type="text"], textarea {
    background: var(--panel-alt);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px 12px;
    font-size: 14px;
    width: 100%;
  }
  .btn {
    background: var(--gold);
    color: #0d1117;
    font-weight: 700;
    border: none;
    padding: 10px 20px;
    border-radius: 8px;
    cursor: pointer;
    font-size: 14px;
    transition: opacity 0.15s;
  }
  .btn:hover { opacity: 0.9; }
  .btn:disabled { opacity: 0.5; cursor: not-allowed; }
  .preview-box {
    margin-top: 16px;
    background: #090c10;
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px;
    text-align: center;
    max-height: 440px;
    overflow: auto;
  }
  .preview-box img {
    max-width: 100%;
    height: auto;
    border-radius: 4px;
  }
  .samples-bar {
    margin-top: 18px;
  }
  .samples-bar h3 {
    font-size: 13px;
    color: var(--muted);
    margin-bottom: 8px;
  }
  .sample-list {
    display: flex;
    gap: 8px;
    flex-wrap: wrap;
  }
  .sample-chip {
    font-size: 12px;
    padding: 6px 11px;
    border-radius: 6px;
    background: var(--panel-alt);
    border: 1px solid var(--border);
    color: var(--text);
    cursor: pointer;
  }
  .sample-chip:hover {
    border-color: var(--gold);
    color: var(--gold);
  }
  .result-block {
    background: var(--panel-alt);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 14px 16px;
    margin-bottom: 14px;
  }
  .result-label {
    font-size: 12px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.5px;
    margin-bottom: 6px;
    display: flex;
    justify-content: space-between;
  }
  .label-goz { color: var(--blue); }
  .label-beyin { color: var(--green); }
  .label-gt { color: var(--gold); }
  .label-warn { color: #d29922; }
  .result-text {
    font-size: 16px;
    white-space: pre-wrap;
    color: var(--text);
  }
  .line-card {
    background: #12171e;
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 12px;
    margin-top: 10px;
    transition: border-color 0.15s, box-shadow 0.15s, opacity 0.15s;
  }
  .line-card.edited {
    border-color: rgba(212, 168, 83, 0.7);
    box-shadow: inset 3px 0 0 var(--gold);
  }
  .line-card.loading {
    opacity: 0.85;
  }
  .line-card img {
    max-width: 100%;
    max-height: 75px;
    border-radius: 4px;
    margin-bottom: 8px;
    border: 1px solid #2b313a;
    display: block;
  }
  .lines-toolbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    flex-wrap: wrap;
    background: var(--panel-alt);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 10px 14px;
    margin-top: 14px;
  }
  .lines-toolbar-info {
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
    font-size: 13px;
    color: var(--text);
  }
  .lines-toolbar-actions {
    display: flex;
    gap: 8px;
    flex-wrap: wrap;
  }
  .line-card-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    flex-wrap: wrap;
    margin-bottom: 8px;
  }
  .line-badges {
    display: flex;
    align-items: center;
    gap: 6px;
    flex-wrap: wrap;
  }
  .line-title {
    font-size: 12px;
    color: var(--gold);
    font-weight: 700;
  }
  .status-badge {
    font-size: 11px;
    font-weight: 700;
    padding: 2px 8px;
    border-radius: 999px;
    border: 1px solid transparent;
  }
  .edited-badge {
    background: rgba(212, 168, 83, 0.16);
    color: var(--gold);
    border-color: rgba(212, 168, 83, 0.45);
  }
  .stale-badge {
    background: rgba(242, 166, 90, 0.14);
    color: #f2a65a;
    border-color: rgba(242, 166, 90, 0.4);
  }
  .updated-badge {
    background: rgba(63, 185, 80, 0.14);
    color: var(--green);
    border-color: rgba(63, 185, 80, 0.4);
  }
  .line-actions {
    display: flex;
    align-items: center;
    gap: 6px;
  }
  .btn-sm {
    font-size: 12px;
    font-weight: 600;
    padding: 5px 10px;
    border-radius: 6px;
    cursor: pointer;
    border: 1px solid var(--border);
    transition: all 0.15s;
  }
  .btn-sm:disabled {
    opacity: 0.45;
    cursor: not-allowed;
  }
  .btn-sm-primary {
    background: var(--gold);
    color: #0d1117;
    border-color: var(--gold);
  }
  .btn-sm-primary:hover:not(:disabled) {
    opacity: 0.9;
  }
  .btn-sm-ghost {
    background: var(--panel-alt);
    color: var(--text);
  }
  .btn-sm-ghost:hover:not(:disabled) {
    border-color: var(--gold);
    color: var(--gold);
  }
  .line-field-label {
    font-size: 11px;
    font-weight: 700;
    color: var(--muted);
    margin: 4px 0;
  }
  .line-edit-input {
    width: 100%;
    min-height: 52px;
    resize: vertical;
    background: #0d1117;
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 8px 10px;
    font-family: inherit;
    font-size: 14px;
    line-height: 1.45;
    transition: border-color 0.15s;
  }
  .line-edit-input:focus {
    outline: none;
    border-color: var(--gold);
  }
  .line-modern-box {
    margin-top: 8px;
    padding: 8px 10px;
    background: rgba(88, 166, 255, 0.06);
    border: 1px solid rgba(88, 166, 255, 0.22);
    border-radius: 6px;
    font-size: 14px;
    color: #a5d6ff;
    white-space: pre-wrap;
  }
  .line-modern-box.loading-text {
    color: var(--muted);
    font-style: italic;
  }
</style>
</head>
<body>
<header>
  <div class="brand">
    <img src="/assets/logo.png" alt="Nüvis Logo" style="width:50px;height:50px;border-radius:12px;object-fit:cover;border:1px solid rgba(232,93,74,0.45)" />
    <div>
      <h1>Nüvis <span style="font-size:13px;color:var(--muted);font-weight:600;margin-left:6px">v1.0.0</span></h1>
      <p>Yapay zekâ ile matbu Osmanlıca belgeleri okuma ve günümüz modern Türkçesine çevirme platformu</p>
    </div>
  </div>
  <div class="status-pills">
    <div class="pill"><span class="beta-badge">v1.0.0</span> <strong>Kararlı Sürüm</strong></div>
    <div class="pill" id="backendPill" style="display:none"><strong>Beyin:</strong> <span id="backendName"></span></div>
    <div class="pill"><strong>Sözlük Kapsamı:</strong> <span id="dictCount">9.965</span> Kelime</div>
  </div>
</header>

<div class="container">
  <div class="beta-banner">
    <span class="beta-banner-icon">ℹ️</span>
    <div>
      <strong>Araştırma ve Doğruluk Bilgilendirmesi:</strong> Çıktılar araştırma amaçlı üretilmektedir. Belgenin matbu netliği, yıpranma durumu ve çözünürlüğe bağlı olarak okuma ve çeviri farklılıkları oluşabilir.
    </div>
  </div>

  <div class="tabs">
    <button class="tab-btn active" onclick="switchTab('ocr')">1. Görselden Oku ve Çevir</button>
    <button class="tab-btn" onclick="switchTab('translate')">2. Metin Çevirisi</button>
    <button class="tab-btn" onclick="switchTab('dict')">3. Osmanlıca Sözlük</button>
  </div>

  <!-- SEKME 1: GÖRSEL OCR + ÇEVİRİ -->
  <div id="tab-ocr" class="tab-panel active">
    <div class="grid-2">
      <div class="card">
        <h2>Belge Görseli Yükle</h2>
        <div id="dropzone" class="dropzone" onclick="document.getElementById('fileInput').click()">
          <strong>Görsel Seçmek İçin Tıklayın, Sürükleyin veya Yapıştırın</strong>
          <p>Tek satır veya çok satırlı matbu Osmanlıca gazete/kitap sayfası (.jpg, .png, .webp)</p>
          <input id="fileInput" type="file" accept="image/*" style="display:none" onchange="handleFile(this.files[0])" />
        </div>

        <div class="controls">
          <select id="ocrMode" style="flex:1">
            <option value="auto">Otomatik Algıla (Tek Satır veya Tam Sayfa)</option>
            <option value="single_line">Tek Satır Belge</option>
            <option value="full_page">Çok Satırlı / Tam Sayfa Belge</option>
          </select>
          <select id="slicerSelect" style="flex:1" title="Dilimleyici Sürümü">
            <option value="v2" selected>Dilimleyici: v2 — Çok Sütunlu / Otomatik Düzeltme</option>
            <option value="v1">Dilimleyici: v1 — Klasik</option>
          </select>
          <button id="runOcrBtn" class="btn" onclick="runOCR()">Metni Oku ve Çevir</button>
        </div>

        <div class="preview-box" id="previewBox" style="display:none">
          <img id="previewImg" src="" alt="Önizleme" />
        </div>

        <div class="samples-bar">
          <h3>Hızlı Deneme İçin Örnek Satırlar:</h3>
          <div id="sampleList" class="sample-list"></div>
        </div>
      </div>

      <div class="card">
        <h2>
          <span>Okuma ve Çeviri Sonucu</span>
          <span id="ocrTiming" style="font-size:12px;color:var(--muted);font-weight:400"></span>
        </h2>

        <div id="gtBlock" class="result-block" style="display:none">
          <div class="result-label label-gt">
            <span>Referans Metin</span>
            <span id="accBadge"></span>
          </div>
          <div id="gtText" class="result-text"></div>
        </div>

        <div class="result-block">
          <div class="result-label label-goz">
            <span>1. Belgeden Okunan Metin (Osmanlıca / Transkripsiyon)</span>
          </div>
          <div id="gozText" class="result-text" style="color:#c9d1d9">Henüz bir görsel yüklenmedi. Soldaki alandan görsel seçebilir veya hazır örnekleri deneyebilirsiniz.</div>
        </div>

        <div class="result-block">
          <div class="result-label label-beyin">
            <span>2. Günümüz Türkçesi Çevirisi</span>
          </div>
          <div id="beyinText" class="result-text" style="color:#a5d6ff">...</div>
        </div>

        <div id="linesContainer"></div>
      </div>
    </div>
  </div>

  <!-- SEKME 2: METİN ÇEVİRİSİ -->
  <div id="tab-translate" class="tab-panel">
    <div class="grid-2">
      <div class="card">
        <h2>Osmanlıca / Eski Türkçe Metin</h2>
        <textarea id="rawOttomanInput" rows="7" placeholder="Çevirmek istediğiniz Osmanlıca veya eski Türkçe metni buraya yazın veya yapıştırın..."></textarea>
        <div class="controls">
          <button id="runTransBtn" class="btn" onclick="runTranslate()">Günümüz Türkçesine Çevir</button>
        </div>
      </div>
      <div class="card">
        <h2>
          <span>Günümüz Türkçesi Çevirisi</span>
          <span id="transTiming" style="font-size:12px;color:var(--muted)"></span>
        </h2>
        <div class="result-block">
          <div id="transOutput" class="result-text">Çeviri burada görünecektir...</div>
        </div>
      </div>
    </div>
  </div>

  <!-- SEKME 3: SÖZLÜK -->
  <div id="tab-dict" class="tab-panel">
    <div class="card">
      <h2>Osmanlıca Kelime Arama</h2>
      <div class="controls" style="margin-bottom:18px">
        <input id="dictInput" type="text" placeholder="Aramak istediğiniz kelimeyi yazın (Örn: müstelzim, ferzend, şerâit, teessüf, paymâl)..." style="flex:1" onkeydown="if(event.key==='Enter') runDict()" />
        <button class="btn" onclick="runDict()">Ara</button>
      </div>
      <div id="dictResult"></div>
    </div>
  </div>
</div>

<script>
let currentImageB64 = null;
let currentGroundTruth = null;
let currentFullModern = '';
let samplesData = [];
let ocrLinesState = [];
let isBatchRetranslating = false;

function switchTab(name) {
  document.querySelectorAll('.tab-btn').forEach((b, i) => {
    const map = ['ocr', 'translate', 'dict'];
    b.classList.toggle('active', map[i] === name);
  });
  document.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('active'));
  document.getElementById('tab-' + name).classList.add('active');
}

async function initSamples() {
  const res = await fetch('/api/samples');
  const data = await res.json();
  samplesData = data.samples || [];
  document.getElementById('dictCount').textContent = (data.dict_size || 9965).toLocaleString('tr-TR');
  if (data.beyin_backend && data.beyin_backend !== 'unloaded') {
    const bp = document.getElementById('backendPill');
    const bn = document.getElementById('backendName');
    if (bp && bn) {
      bn.textContent = data.beyin_backend;
      bp.style.display = 'flex';
    }
  }
  const box = document.getElementById('sampleList');
  box.innerHTML = '';
  samplesData.forEach((s, idx) => {
    const btn = document.createElement('button');
    btn.className = 'sample-chip';
    btn.textContent = `Örnek #${idx + 1} (${s.id.replace('images/', '')})`;
    btn.onclick = () => selectSample(idx);
    box.appendChild(btn);
  });
}

function selectSample(idx) {
  const s = samplesData[idx];
  currentImageB64 = s.image_b64;
  currentGroundTruth = s.ground_truth;
  document.getElementById('previewImg').src = currentImageB64;
  document.getElementById('previewBox').style.display = 'block';
  runOCR();
}

function handleFile(file) {
  if (!file) return;
  const reader = new FileReader();
  reader.onload = e => {
    currentImageB64 = e.target.result;
    currentGroundTruth = null;
    document.getElementById('previewImg').src = currentImageB64;
    document.getElementById('previewBox').style.display = 'block';
    document.getElementById('gtBlock').style.display = 'none';
  };
  reader.readAsDataURL(file);
}

window.addEventListener('paste', e => {
  const items = (e.clipboardData || e.originalEvent.clipboardData).items;
  for (const item of items) {
    if (item.type.indexOf('image') === 0) {
      handleFile(item.getAsFile());
    }
  }
});

const dz = document.getElementById('dropzone');
dz.addEventListener('dragover', e => { e.preventDefault(); dz.classList.add('dragover'); });
dz.addEventListener('dragleave', () => dz.classList.remove('dragover'));
dz.addEventListener('drop', e => {
  e.preventDefault();
  dz.classList.remove('dragover');
  if (e.dataTransfer.files.length) handleFile(e.dataTransfer.files[0]);
});

function syncTopSummary() {
  const fullOttoman = ocrLinesState.map(l => l.currentOttoman).join('\n').trim();
  const hasLineModern = ocrLinesState.some(l => l.currentModern && l.currentModern.trim());
  const fullModern = hasLineModern
    ? ocrLinesState.map(l => l.currentModern).filter(t => t && t.trim()).join('\n')
    : currentFullModern;
  document.getElementById('gozText').textContent = fullOttoman || '(Boş)';
  document.getElementById('beyinText').textContent = fullModern || '(Boş)';
}

function updateToolbarState() {
  const editedCount = ocrLinesState.filter(l => l.isEdited || l.needsRetranslate).length;
  const pill = document.getElementById('editedCountPill');
  const editBtn = document.getElementById('retranslateEditedBtn');
  const allBtn = document.getElementById('retranslateAllBtn');
  if (pill) {
    pill.textContent = editedCount > 0
      ? `${editedCount} satır düzenlendi`
      : 'Satırlara tıklayarak transkripsiyonu düzeltebilirsiniz';
  }
  if (editBtn && !isBatchRetranslating) {
    editBtn.disabled = editedCount === 0;
  }
  if (allBtn && !isBatchRetranslating) {
    allBtn.disabled = ocrLinesState.length === 0;
  }
}

function updateLineCardUI(idx) {
  const item = ocrLinesState[idx];
  const card = document.getElementById(`lineCard-${idx}`);
  if (!item || !card) return;

  card.classList.toggle('edited', item.isEdited);
  card.classList.toggle('loading', item.isLoading);

  const badgesBox = document.getElementById(`lineBadges-${idx}`);
  if (badgesBox) {
    badgesBox.innerHTML = '';
    const titleSpan = document.createElement('span');
    titleSpan.className = 'line-title';
    titleSpan.textContent = `Satır #${item.index}`;
    badgesBox.appendChild(titleSpan);

    if (item.isEdited) {
      const eb = document.createElement('span');
      eb.className = 'status-badge edited-badge';
      eb.textContent = 'Düzenlendi';
      badgesBox.appendChild(eb);
    }
    if (item.needsRetranslate) {
      const sb = document.createElement('span');
      sb.className = 'status-badge stale-badge';
      sb.textContent = 'Çeviri bekliyor';
      badgesBox.appendChild(sb);
    } else if (item.isRetranslated) {
      const ub = document.createElement('span');
      ub.className = 'status-badge updated-badge';
      ub.textContent = 'Çeviri güncellendi';
      badgesBox.appendChild(ub);
    }
  }

  const reBtn = document.getElementById(`lineRetransBtn-${idx}`);
  if (reBtn) {
    reBtn.disabled = item.isLoading;
    reBtn.textContent = item.isLoading ? 'Çevriliyor...' : 'Çeviriyi Yenile';
  }

  const resetBtn = document.getElementById(`lineResetBtn-${idx}`);
  if (resetBtn) {
    const canReset = item.isEdited || item.currentModern !== item.originalModern;
    resetBtn.style.display = canReset ? 'inline-block' : 'none';
    resetBtn.disabled = item.isLoading;
  }

  const modernBox = document.getElementById(`lineModern-${idx}`);
  if (modernBox) {
    modernBox.classList.toggle('loading-text', item.isLoading || (!item.currentModern && ocrLinesState.length > 1));
    if (item.isLoading) {
      modernBox.textContent = 'Çeviri yenileniyor...';
    } else if (item.currentModern) {
      modernBox.textContent = item.currentModern;
    } else if (ocrLinesState.length > 1) {
      modernBox.textContent = "Bütünleşik bağlam çevirisi üstte gösteriliyor (tekil çeviri için 'Çeviriyi Yenile')";
    } else {
      modernBox.textContent = '(Boş)';
    }
  }
}

function renderLines() {
  const lc = document.getElementById('linesContainer');
  lc.innerHTML = '';
  if (!ocrLinesState.length) return;

  const toolbar = document.createElement('div');
  toolbar.className = 'lines-toolbar';

  const info = document.createElement('div');
  info.className = 'lines-toolbar-info';
  const infoStrong = document.createElement('strong');
  infoStrong.textContent = `Satır Düzenleme (${ocrLinesState.length})`;
  const pill = document.createElement('span');
  pill.id = 'editedCountPill';
  pill.style.color = 'var(--muted)';
  info.appendChild(infoStrong);
  info.appendChild(pill);

  const toolbarActions = document.createElement('div');
  toolbarActions.className = 'lines-toolbar-actions';

  const editBtn = document.createElement('button');
  editBtn.id = 'retranslateEditedBtn';
  editBtn.className = 'btn-sm btn-sm-primary';
  editBtn.textContent = 'Düzenlenenleri Yeniden Çevir';
  editBtn.onclick = () => retranslateEditedLines();

  const allBtn = document.createElement('button');
  allBtn.id = 'retranslateAllBtn';
  allBtn.className = 'btn-sm btn-sm-ghost';
  allBtn.textContent = 'Tümünü Yeniden Çevir';
  allBtn.onclick = () => retranslateAllLines();

  toolbarActions.appendChild(editBtn);
  toolbarActions.appendChild(allBtn);
  toolbar.appendChild(info);
  toolbar.appendChild(toolbarActions);
  lc.appendChild(toolbar);

  ocrLinesState.forEach((item, idx) => {
    const card = document.createElement('div');
    card.id = `lineCard-${idx}`;
    card.className = 'line-card';

    const header = document.createElement('div');
    header.className = 'line-card-header';

    const badgesBox = document.createElement('div');
    badgesBox.id = `lineBadges-${idx}`;
    badgesBox.className = 'line-badges';

    const actions = document.createElement('div');
    actions.className = 'line-actions';

    const reBtn = document.createElement('button');
    reBtn.id = `lineRetransBtn-${idx}`;
    reBtn.className = 'btn-sm btn-sm-primary';
    reBtn.textContent = 'Çeviriyi Yenile';
    reBtn.onclick = () => retranslateLine(idx);

    const resetBtn = document.createElement('button');
    resetBtn.id = `lineResetBtn-${idx}`;
    resetBtn.className = 'btn-sm btn-sm-ghost';
    resetBtn.textContent = 'Sıfırla';
    resetBtn.onclick = () => resetLine(idx);

    actions.appendChild(reBtn);
    actions.appendChild(resetBtn);
    header.appendChild(badgesBox);
    header.appendChild(actions);
    card.appendChild(header);

    if (item.crop_b64) {
      const img = document.createElement('img');
      img.src = item.crop_b64;
      img.alt = `Satır #${item.index}`;
      card.appendChild(img);
    }

    const editLabel = document.createElement('div');
    editLabel.className = 'line-field-label';
    editLabel.textContent = 'Okunan Metin (Düzenlenebilir • Çevirmek için Ctrl+Enter)';
    card.appendChild(editLabel);

    const textarea = document.createElement('textarea');
    textarea.id = `lineInput-${idx}`;
    textarea.className = 'line-edit-input';
    textarea.rows = 2;
    textarea.value = item.currentOttoman;
    textarea.addEventListener('input', () => {
      item.currentOttoman = textarea.value;
      item.isEdited = item.currentOttoman.trim() !== item.originalOttoman.trim();
      const backToOriginal = !item.isEdited && item.currentModern === item.originalModern;
      item.needsRetranslate = !backToOriginal;
      item.isRetranslated = false;
      updateLineCardUI(idx);
      syncTopSummary();
      updateToolbarState();
    });
    textarea.addEventListener('keydown', e => {
      if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
        e.preventDefault();
        retranslateLine(idx);
      }
    });
    card.appendChild(textarea);

    const modernLabel = document.createElement('div');
    modernLabel.className = 'line-field-label';
    modernLabel.style.marginTop = '8px';
    modernLabel.textContent = 'Günümüz Türkçesi';
    card.appendChild(modernLabel);

    const modernBox = document.createElement('div');
    modernBox.id = `lineModern-${idx}`;
    modernBox.className = 'line-modern-box';
    card.appendChild(modernBox);

    lc.appendChild(card);
    updateLineCardUI(idx);
  });

  updateToolbarState();
}

async function retranslateLine(idx) {
  const item = ocrLinesState[idx];
  if (!item || item.isLoading) return;

  const singleLineText = item.currentOttoman.replace(/\r?\n+/g, ' ').trim();
  if (!singleLineText) {
    item.currentModern = '';
    item.needsRetranslate = false;
    item.isRetranslated = item.isEdited;
    updateLineCardUI(idx);
    syncTopSummary();
    updateToolbarState();
    return;
  }

  item.isLoading = true;
  updateLineCardUI(idx);

  try {
    const res = await fetch('/api/translate', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({text: singleLineText})
    });
    if (!res.ok) {
      throw new Error(`HTTP ${res.status}`);
    }
    const data = await res.json();
    item.currentModern = data.modern || '';
    item.needsRetranslate = false;
    item.isRetranslated = item.isEdited;
  } catch (err) {
    alert(`Satır #${item.index} çevirisi yenilenemedi: ${err.message || err}`);
  } finally {
    item.isLoading = false;
    updateLineCardUI(idx);
    syncTopSummary();
    updateToolbarState();
  }
}

async function retranslateEditedLines() {
  if (isBatchRetranslating) return;
  let targets = ocrLinesState
    .map((item, idx) => (item.needsRetranslate ? idx : -1))
    .filter(idx => idx !== -1);
  if (!targets.length) {
    targets = ocrLinesState
      .map((item, idx) => (item.isEdited ? idx : -1))
      .filter(idx => idx !== -1);
  }
  if (!targets.length) return;

  isBatchRetranslating = true;
  const editBtn = document.getElementById('retranslateEditedBtn');
  const allBtn = document.getElementById('retranslateAllBtn');
  if (editBtn) editBtn.disabled = true;
  if (allBtn) allBtn.disabled = true;

  try {
    for (let i = 0; i < targets.length; i++) {
      if (editBtn) editBtn.textContent = `Çevriliyor (${i + 1}/${targets.length})...`;
      await retranslateLine(targets[i]);
    }
  } finally {
    isBatchRetranslating = false;
    if (editBtn) editBtn.textContent = 'Düzenlenenleri Yeniden Çevir';
    updateToolbarState();
  }
}

async function retranslateAllLines() {
  if (isBatchRetranslating || !ocrLinesState.length) return;

  isBatchRetranslating = true;
  const editBtn = document.getElementById('retranslateEditedBtn');
  const allBtn = document.getElementById('retranslateAllBtn');
  if (editBtn) editBtn.disabled = true;
  if (allBtn) allBtn.disabled = true;

  try {
    for (let i = 0; i < ocrLinesState.length; i++) {
      if (allBtn) allBtn.textContent = `Çevriliyor (${i + 1}/${ocrLinesState.length})...`;
      await retranslateLine(i);
    }
  } finally {
    isBatchRetranslating = false;
    if (allBtn) allBtn.textContent = 'Tümünü Yeniden Çevir';
    updateToolbarState();
  }
}

function resetLine(idx) {
  const item = ocrLinesState[idx];
  if (!item || item.isLoading) return;
  item.currentOttoman = item.originalOttoman;
  item.currentModern = item.originalModern;
  item.isEdited = false;
  item.needsRetranslate = false;
  item.isRetranslated = false;

  const textarea = document.getElementById(`lineInput-${idx}`);
  if (textarea) textarea.value = item.originalOttoman;

  updateLineCardUI(idx);
  syncTopSummary();
  updateToolbarState();
}

async function runOCR() {
  if (!currentImageB64) {
    alert('Lütfen önce bir görsel yükleyin veya aşağıdaki hazır örneklerden birine tıklayın.');
    return;
  }
  const btn = document.getElementById('runOcrBtn');
  btn.disabled = true;
  btn.textContent = 'Okunuyor ve Çevriliyor...';
  currentFullModern = '';
  ocrLinesState = [];
  document.getElementById('linesContainer').innerHTML = '';
  document.getElementById('gozText').textContent = 'Belgedeki satırlar okunuyor...';
  document.getElementById('beyinText').textContent = 'Günümüz Türkçesine çevriliyor...';

  try {
    const mode = document.getElementById('ocrMode').value;
    const slicer = document.getElementById('slicerSelect').value;
    const res = await fetch('/api/ocr', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({
        image_b64: currentImageB64,
        mode: mode,
        slicer: slicer,
        ground_truth: currentGroundTruth
      })
    });
    const data = await res.json();
    currentFullModern = data.full_modern || '';
    document.getElementById('previewImg').src = data.annotated_b64;
    document.getElementById('gozText').textContent = data.full_ottoman || '(Boş)';
    document.getElementById('beyinText').textContent = data.full_modern || '(Boş)';
    const colSuffix = (data.column_count && data.column_count > 1) ? ` (${data.column_count} sütun)` : '';
    document.getElementById('ocrTiming').textContent = `${data.line_count} satır${colSuffix} • ${data.elapsed_sec} sn`;

    if (data.lines.length === 1 && data.lines[0].ground_truth) {
      document.getElementById('gtBlock').style.display = 'block';
      document.getElementById('gtText').textContent = data.lines[0].ground_truth;
      document.getElementById('accBadge').textContent = `Örnek Doğruluğu: %${data.lines[0].accuracy}`;
    } else {
      document.getElementById('gtBlock').style.display = 'none';
    }

    ocrLinesState = (data.lines || []).map(ln => ({
      index: ln.index,
      crop_b64: ln.crop_b64,
      originalOttoman: ln.ottoman || '',
      originalModern: ln.modern || '',
      currentOttoman: ln.ottoman || '',
      currentModern: ln.modern || '',
      isEdited: false,
      needsRetranslate: false,
      isRetranslated: false,
      isLoading: false
    }));
    renderLines();
    syncTopSummary();
  } finally {
    btn.disabled = false;
    btn.textContent = 'Metni Oku ve Çevir';
  }
}

async function runTranslate() {
  const txt = document.getElementById('rawOttomanInput').value.trim();
  if (!txt) return;
  const btn = document.getElementById('runTransBtn');
  btn.disabled = true;
  document.getElementById('transOutput').textContent = 'Çevriliyor...';
  try {
    const res = await fetch('/api/translate', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({text: txt})
    });
    const data = await res.json();
    document.getElementById('transOutput').textContent = data.modern;
    document.getElementById('transTiming').textContent = `${data.elapsed_sec} sn`;
  } finally {
    btn.disabled = false;
  }
}

function escapeHtml(str) {
  return String(str ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function selectDictSuggestion(word) {
  const input = document.getElementById('dictInput');
  if (!input) return;
  input.value = word;
  runDict();
}

async function runDict() {
  const q = document.getElementById('dictInput').value.trim();
  if (!q) return;
  const box = document.getElementById('dictResult');
  box.innerHTML = '<div class="result-block">Sorgulanıyor...</div>';
  const res = await fetch('/api/dictionary', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({query: q})
  });
  const data = await res.json();
  let html = '';

  if (data.found && data.exact_match) {
    const titleWord = data.matched_word || data.query;
    html += `
      <div class="result-block">
        <div class="result-label label-gt"><span>Sözlük Tanımı (${escapeHtml(titleWord)})</span><span>${data.elapsed_sec} sn</span></div>
        <div class="result-text">${escapeHtml(data.exact_match)}</div>
      </div>
    `;
  } else {
    const msg = data.message || `'${data.query}' kelimesi Osmanlıca sözlükte bulunamadı.`;
    html += `
      <div class="result-block">
        <div class="result-label label-warn"><span>Sözlükte Bulunamadı</span><span>${data.elapsed_sec} sn</span></div>
        <div class="result-text" style="color:var(--muted)">${escapeHtml(msg)}</div>
      </div>
    `;
  }

  if (data.matches && data.matches.length) {
    html += `<div class="result-block"><div class="result-label label-goz"><span>İlgili Sözlük Maddeleri</span></div>`;
    data.matches.forEach(m => {
      html += `<div style="padding:6px 0;border-bottom:1px solid var(--border)"><strong>${escapeHtml(m.word)}:</strong> ${escapeHtml(m.meaning)}</div>`;
    });
    html += `</div>`;
  }

  if (!data.found && data.suggestions && data.suggestions.length) {
    html += `<div class="result-block"><div class="result-label label-goz"><span>Yakın Öneriler</span></div><div class="sample-list">`;
    data.suggestions.forEach(s => {
      html += `<button class="sample-chip" data-word="${escapeHtml(s.word)}" onclick="selectDictSuggestion(this.dataset.word)"><strong>${escapeHtml(s.word)}</strong></button>`;
    });
    html += `</div></div>`;
  }
  box.innerHTML = html;
}

initSamples();
</script>
</body>
</html>
"""


@app.get("/favicon.ico", include_in_schema=False)
def favicon() -> Response:
    logo_path = BASE_DIR / "assets" / "logo.png"
    if logo_path.is_file():
        return FileResponse(logo_path, media_type="image/png")
    return Response(status_code=204)


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    return HTMLResponse(HTML_PAGE)


if __name__ == "__main__":
    load_engines()
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="info")

