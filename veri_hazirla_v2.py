# -*- coding: utf-8 -*-
"""
Nüvis — Beyin v2 Eğitim ve Doğrulama Veri Hazırlama Betiği (`veri_hazirla_v2.py`)
===================================================================================
Orijinal `beyin_train.jsonl`, `beyin_val.jsonl`, `Goz_Egitim_Seti` ve
`osmanlica_turkce_sozluk.json` dosyalarına dokunmadan (salt okunur okuyarak):
  1) Ham sözlük ezberine yol açan `Osmanlıca Kelime/Tamlama` kayıtlarını temizler,
     yalnızca `Latin Osmanlıca Metin` cümle çiftlerini korur.
  2) Belge/sayfa sıra kimliği olup olmadığını denetler (yoksa uydurma birleştirme yapmaz).
  3) Göz OCR modelinin ~%12.17 CER profiline kalibre edilmiş deterministik (`seed=42`)
     sentetik OCR gürültüsü enjekte eder (hedef Türkçe çeviri %100 temiz kalır).
  4) `sozluk_rag.py` ile ~%50 RAG'lı / ~%50 RAG'sız dengeli eğitim ve temiz/gürültülü
     doğrulama setlerini üretir:
       - `beyin_train_v2.jsonl`
       - `beyin_val_v2_clean.jsonl`
       - `beyin_val_v2_noisy.jsonl`
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from typing import Any

import jiwer

from sozluk_rag import OsmanlicaSozlukRAG, build_user_prompt

BASE_DIR = Path(__file__).resolve().parent
RAW_TRAIN_PATH = BASE_DIR / "beyin_train.jsonl"
RAW_VAL_PATH = BASE_DIR / "beyin_val.jsonl"
GOZ_META_PATH = BASE_DIR / "Goz_Egitim_Seti" / "metadata.jsonl"

OUT_TRAIN_V2 = BASE_DIR / "beyin_train_v2.jsonl"
OUT_VAL_CLEAN_V2 = BASE_DIR / "beyin_val_v2_clean.jsonl"
OUT_VAL_NOISY_V2 = BASE_DIR / "beyin_val_v2_noisy.jsonl"

SYSTEM_PROMPT = (
    "Sen Osmanlıca metinleri bağlamına uygun şekilde günümüz modern Türkçesine "
    "çeviren uzman bir tarih ve dil asistanısın."
)
SENTENCE_PREFIX = "Latin Osmanlıca Metin:"

# Osmanlıca matbu/transkripsiyon harf ve noktalama karışıklıkları
_CONFUSION_GROUPS: dict[str, tuple[str, ...]] = {
    "b": ("p", "n", "t"),
    "p": ("b", "t", "n"),
    "t": ("b", "n", "s"),
    "n": ("b", "t", "s"),
    "s": ("ş", "n", "t"),
    "ş": ("s",),
    "c": ("ç", "h"),
    "ç": ("c", "h"),
    "h": ("c", "ç", "k"),
    "r": ("z",),
    "z": ("r", "d"),
    "d": ("z", "r"),
    "k": ("g",),
    "g": ("k", "ğ"),
    "ğ": ("g", "y"),
    "i": ("ı",),
    "ı": ("i",),
    "o": ("ö",),
    "ö": ("o",),
    "u": ("ü",),
    "ü": ("u",),
    "â": ("a",),
    "î": ("i",),
    "û": ("u",),
}

_CIRCUMFLEX_DROP = {"â": "a", "î": "i", "û": "u", "Â": "A", "Î": "I", "Û": "U"}


def _preserve_case(orig: str, repl: str) -> str:
    if orig.isupper():
        if repl == "i":
            return "İ"
        if repl == "ı":
            return "I"
        return repl.upper()
    return repl


def load_sentence_pairs(jsonl_path: Path) -> tuple[list[tuple[str, str]], dict[str, int]]:
    """Yalnızca 'Latin Osmanlıca Metin:' cümle çiftlerini yükler, sözlük maddelerini eler."""
    rows = [
        json.loads(line)
        for line in jsonl_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    sentences: list[tuple[str, str]] = []
    skipped_dict = 0
    for row in rows:
        msgs = row.get("messages", [])
        if len(msgs) < 3:
            continue
        user_txt = str(msgs[1].get("content", "")).strip()
        asst_txt = str(msgs[2].get("content", "")).strip()
        if user_txt.startswith(SENTENCE_PREFIX) and asst_txt:
            ott = user_txt[len(SENTENCE_PREFIX) :].strip()
            if ott:
                sentences.append((ott, asst_txt))
        else:
            skipped_dict += 1
    stats = {
        "raw_total": len(rows),
        "sentence_count": len(sentences),
        "filtered_dictionary": skipped_dict,
    }
    return sentences, stats


def check_multiline_context_support() -> tuple[bool, str]:
    """Ardışık satırları güvenle birleştirmeye yetecek belge/sayfa sıra kimliği varlığını denetler."""
    beyin_keys: set[str] = set()
    for path in (RAW_TRAIN_PATH, RAW_VAL_PATH):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            beyin_keys.update(json.loads(line).keys())

    goz_keys: set[str] = set()
    if GOZ_META_PATH.is_file():
        for line in GOZ_META_PATH.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            goz_keys.update(json.loads(line).keys())

    order_markers = {"doc_id", "page_id", "book_id", "line_order", "document", "page", "source_id"}
    found = sorted((beyin_keys | goz_keys) & order_markers)
    if found:
        return True, f"Belge/sayfa sıra alanları tespit edildi: {found}"
    return (
        False,
        f"Belge/sayfa sıra kimliği YOK (beyin keys={sorted(beyin_keys)}, goz keys={sorted(goz_keys)}). "
        "Karışık cümlelerin uydurma birleştirilmesi yapılmadı.",
    )


def inject_ocr_noise(text: str, rng: random.Random) -> str:
    """
    Göz TrOCR modelinin ~%12.17 CER hata profiline kalibre edilmiş gerçekçi Osmanlıca
    transkripsiyon gürültüsü üretir (nokta/harf karışıklığı, şapka düşmesi, silme,
    yer değiştirme ve kelime birleşmesi).
    """
    clean = text.strip()
    if len(clean) < 4:
        return clean

    # Hedef karakter hatası sayısını ~%9-%15 bandında seç (ortalama ~%12 CER hedefli)
    target_rate = rng.uniform(0.085, 0.145)
    target_edits = max(1, round(len(clean) * target_rate))
    if len(clean) < 10:
        target_edits = 1

    chars = list(clean)
    applied = 0
    attempts = 0
    max_attempts = max(24, target_edits * 8)

    while applied < target_edits and attempts < max_attempts and len(chars) >= 4:
        attempts += 1
        op_roll = rng.random()

        # 1) Şapka / diyakritik düşmesi veya Osmanlıca nokta/harf karışıklığı (%64)
        if op_roll < 0.64:
            cand_idxs = [
                i for i, ch in enumerate(chars)
                if ch in _CIRCUMFLEX_DROP or ch.lower() in _CONFUSION_GROUPS
            ]
            if not cand_idxs:
                continue
            # Şapkalı karakterlere biraz daha öncelik ver
            circ_idxs = [i for i in cand_idxs if chars[i] in _CIRCUMFLEX_DROP]
            if circ_idxs and rng.random() < 0.35:
                idx = rng.choice(circ_idxs)
                chars[idx] = _CIRCUMFLEX_DROP[chars[idx]]
                applied += 1
                continue
            idx = rng.choice(cand_idxs)
            orig = chars[idx]
            low = orig.lower()
            options = _CONFUSION_GROUPS.get(low)
            if options:
                repl = _preserve_case(orig, rng.choice(options))
                if repl != orig:
                    chars[idx] = repl
                    applied += 1

        # 2) Karakter silme (%16)
        elif op_roll < 0.80:
            del_idxs = [
                i for i in range(1, len(chars) - 1)
                if chars[i].isalpha() and chars[i - 1] != " " and chars[i + 1] != " "
            ]
            if not del_idxs:
                continue
            idx = rng.choice(del_idxs)
            chars.pop(idx)
            applied += 1

        # 3) Bitişik harf yer değiştirme / swap (%12)
        elif op_roll < 0.92:
            swap_idxs = [
                i for i in range(1, len(chars) - 2)
                if chars[i].isalpha() and chars[i + 1].isalpha() and chars[i] != chars[i + 1]
            ]
            if not swap_idxs:
                continue
            idx = rng.choice(swap_idxs)
            chars[idx], chars[idx + 1] = chars[idx + 1], chars[idx]
            applied += 1

        # 4) Kelime birleşmesi: aradaki boşluğu düşür (%8)
        else:
            space_idxs = [
                i for i in range(1, len(chars) - 1)
                if chars[i] == " " and chars[i - 1].isalpha() and chars[i + 1].isalpha()
            ]
            if not space_idxs:
                continue
            idx = rng.choice(space_idxs)
            chars.pop(idx)
            applied += 1

    noisy = "".join(chars).strip()
    return noisy if noisy else clean


def _make_record(user_prompt: str, target_modern: str) -> dict[str, Any]:
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": target_modern},
        ]
    }


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    lines = [json.dumps(rec, ensure_ascii=False) for rec in records]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        reconf = getattr(stream, "reconfigure", None)
        if callable(reconf):
            reconf(encoding="utf-8")

    print("=" * 72, flush=True)
    print("Nüvis — Beyin v2 Veri Hazırlama Başlıyor", flush=True)
    print("=" * 72, flush=True)

    train_pairs, train_raw_stats = load_sentence_pairs(RAW_TRAIN_PATH)
    val_pairs, val_raw_stats = load_sentence_pairs(RAW_VAL_PATH)

    assert train_raw_stats["sentence_count"] == 7599, train_raw_stats
    assert val_raw_stats["sentence_count"] == 399, val_raw_stats

    has_multiline_meta, multiline_msg = check_multiline_context_support()
    print(f"[1/4] Ham cümle filtresi: train={train_raw_stats} | val={val_raw_stats}", flush=True)
    print(f"[2/4] Çok satırlı bağlam kontrolü ({has_multiline_meta}): {multiline_msg}", flush=True)

    rag = OsmanlicaSozlukRAG(fuzzy_threshold=88, min_word_len=4, max_entries=5)
    print(
        f"[3/4] OsmanlicaSozlukRAG yüklendi: tekil={len(rag.exact_index)} | çoklu={len(rag.multi_index)}",
        flush=True,
    )

    # Eğitim verisi (temiz + kalibre edilmiş OCR gürültülü)
    train_rng = random.Random(42)
    train_candidates: list[tuple[str, str, str, str]] = []
    train_clean_refs: list[str] = []
    train_noisy_hyps: list[str] = []

    for clean_ott, target_mod in train_pairs:
        clean_ref_block = rag.format_reference_block(clean_ott)
        train_candidates.append(("clean", clean_ott, target_mod, clean_ref_block))

        noisy_ott = inject_ocr_noise(clean_ott, train_rng)
        noisy_ref_block = rag.format_reference_block(noisy_ott)
        train_candidates.append(("noisy", noisy_ott, target_mod, noisy_ref_block))
        train_clean_refs.append(clean_ott)
        train_noisy_hyps.append(noisy_ott)

    train_matched = sum(1 for item in train_candidates if item[3])
    # Eşleşen örneklerde olasılık ayarıyla toplam eğitim setinde ~%50 RAG kapsama hedefi
    rag_include_prob = min(0.85, (0.5 * len(train_candidates)) / max(1, train_matched))

    train_records_tagged: list[tuple[str, bool, dict[str, Any]]] = []
    train_rag_included = 0
    for kind, input_ott, target_mod, ref_block in train_candidates:
        use_rag = bool(ref_block) and (train_rng.random() < rag_include_prob)
        chosen_ref = ref_block if use_rag else ""
        if use_rag:
            train_rag_included += 1
        prompt = build_user_prompt(input_ott, chosen_ref)
        train_records_tagged.append((kind, use_rag, _make_record(prompt, target_mod)))

    train_rng.shuffle(train_records_tagged)
    train_records = [item[2] for item in train_records_tagged]
    _write_jsonl(OUT_TRAIN_V2, train_records)

    # Doğrulama setleri: 399 temiz + 399 deterministik OCR-gürültülü (ikisi de RAG destekli)
    val_rng = random.Random(42)
    val_clean_records: list[dict[str, Any]] = []
    val_noisy_records: list[dict[str, Any]] = []
    val_clean_refs: list[str] = []
    val_noisy_hyps: list[str] = []
    val_clean_rag_hits = 0
    val_noisy_rag_hits = 0

    for clean_ott, target_mod in val_pairs:
        c_ref = rag.format_reference_block(clean_ott)
        if c_ref:
            val_clean_rag_hits += 1
        val_clean_records.append(_make_record(build_user_prompt(clean_ott, c_ref), target_mod))

        noisy_ott = inject_ocr_noise(clean_ott, val_rng)
        n_ref = rag.format_reference_block(noisy_ott)
        if n_ref:
            val_noisy_rag_hits += 1
        val_noisy_records.append(_make_record(build_user_prompt(noisy_ott, n_ref), target_mod))
        val_clean_refs.append(clean_ott)
        val_noisy_hyps.append(noisy_ott)

    _write_jsonl(OUT_VAL_CLEAN_V2, val_clean_records)
    _write_jsonl(OUT_VAL_NOISY_V2, val_noisy_records)

    train_cer_pct = jiwer.cer(train_clean_refs, train_noisy_hyps) * 100.0
    val_cer_pct = jiwer.cer(val_clean_refs, val_noisy_hyps) * 100.0
    train_clean_cnt = sum(1 for k, _, _ in train_records_tagged if k == "clean")
    train_noisy_cnt = sum(1 for k, _, _ in train_records_tagged if k == "noisy")

    print("[4/4] Üretim Tamamlandı — İstatistik Özeti:", flush=True)
    print(f"  beyin_train_v2.jsonl     : {len(train_records)} kayıt ({train_clean_cnt} temiz + {train_noisy_cnt} gürültülü)", flush=True)
    print(f"  beyin_val_v2_clean.jsonl : {len(val_clean_records)} kayıt", flush=True)
    print(f"  beyin_val_v2_noisy.jsonl : {len(val_noisy_records)} kayıt", flush=True)
    print(f"  Sentetik OCR Ortalama CER: train={train_cer_pct:.2f}% | val={val_cer_pct:.2f}%", flush=True)
    print(
        f"  Sözlük RAG Oranları      : train aday eşleşme={train_matched}/{len(train_records)} (%{100*train_matched/len(train_records):.1f}), "
        f"eğitimde eklenen={train_rag_included}/{len(train_records)} (%{100*train_rag_included/len(train_records):.1f}) | "
        f"val_clean=%{100*val_clean_rag_hits/len(val_clean_records):.1f} ({val_clean_rag_hits}/{len(val_clean_records)}) | "
        f"val_noisy=%{100*val_noisy_rag_hits/len(val_noisy_records):.1f} ({val_noisy_rag_hits}/{len(val_noisy_records)})",
        flush=True,
    )

    clean_no_rag_ex = [r for k, r_used, r in train_records_tagged if k == "clean" and not r_used][:3]
    noisy_ex = [r for k, _, r in train_records_tagged if k == "noisy"][:3]
    rag_ex = [r for _, r_used, r in train_records_tagged if r_used][:3]

    def _print_examples(title: str, items: list[dict[str, Any]]) -> None:
        print(f"\n--- {title} ---", flush=True)
        for i, item in enumerate(items, start=1):
            usr = item["messages"][1]["content"]
            asst = item["messages"][2]["content"]
            print(f"[{i}] USER:\n{usr}\n    ASST: {asst}", flush=True)

    _print_examples("3 TEMİZ (RAG'SIZ) ÖRNEK", clean_no_rag_ex)
    _print_examples("3 OCR-GÜRÜLTÜLÜ ÖRNEK", noisy_ex)
    _print_examples("3 SÖZLÜK-RAG DESTEKLİ ÖRNEK", rag_ex)
    print("=" * 72, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
