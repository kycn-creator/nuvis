# -*- coding: utf-8 -*-
"""
Nüvis — Sözlük RAG ve Sıkı Eşikli Fuzzy Yedek Katmanı Birim Testleri
====================================================================
Doğrulanan başlıklar:
  a) Mevcut tam ve ek-soyma eşleşmelerinin birebir korunumu (enable_fuzzy=False dahil)
  b) OCR kaynaklı 1-2 karakterlik hata örneklerinin kurtarılması
  c) Prompt formatının (- <kelime>: <anlam>) kesinlikle bozulmaması
  d) Kısa kelime (<5) ve RAG_SKIP_MODERN_WORDS korumaları (lookup/search etkilenmez)
  e) 399 modern Türkçe hedef cümle üzerinde yanlış-pozitif denetimi + <10 ms hız testi
  f) Gerçek gazete kupürü OCR çıktısı üzerinde fuzzy=False vs fuzzy=True kıyaslaması

Çalıştırma:
    python test_sozluk_rag.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from sozluk_rag import OsmanlicaSozlukRAG, RAG_SKIP_MODERN_WORDS

BASE_DIR = Path(__file__).resolve().parent
VAL_CLEAN_PATH = BASE_DIR / "beyin_val_v2_clean.jsonl"
NEWSPAPER_CLIP = (
    "düşmanın mehkûtlar ile beklek köprüden taarruzunu müteakip muhaber, "
    "bütün Cephelere sarayet etmiştir"
)


def test_exact_and_stem_preserved(rag: OsmanlicaSozlukRAG) -> None:
    cases = [
        ("ufunet", "ufunet"),
        ("bitab", "bitab"),
        ("şeraitin", "şerait"),
        ("taarruzunu", "taarruz"),
    ]
    for raw, expected_norm in cases:
        hits_on = rag.retrieve(raw, enable_fuzzy=True)
        hits_off = rag.retrieve(raw, enable_fuzzy=False)
        assert hits_on, f"Tam eşleşme bulunamadı: {raw}"
        assert hits_on[0]["norm_key"] == expected_norm, f"{raw} -> {hits_on[0]}"
        assert hits_on[0]["match_type"] == "exact", f"Öncelik 1 exact olmalıydı: {raw}"
        assert hits_on == hits_off, f"Exact sonuç enable_fuzzy bayrağından etkilenmemeli: {raw}"
    print("[PASS] A: Tam ve ek-soyma eşleşmeleri birebir korundu (4/4 exact)")


def test_ocr_fuzzy_recovery(rag: OsmanlicaSozlukRAG) -> None:
    cases = [
        ("sarayet", "sirayet"),
        ("teşebüs", "teşebbüs"),
        ("taaruzunu", "taarruz"),
        ("müteakip", "müteakib"),
        ("muhaber", "muhabere"),
        ("bitap", "bitab"),
    ]
    for raw, expected_norm in cases:
        hits_off = rag.retrieve(raw, enable_fuzzy=False)
        assert not hits_off, f"enable_fuzzy=False iken fuzzy tetiklenmemeli: {raw} -> {hits_off}"
        hits_on = rag.retrieve(raw, enable_fuzzy=True)
        assert hits_on, f"OCR örneği fuzzy ile kurtarılamadı: {raw}"
        assert hits_on[0]["norm_key"] == expected_norm, (
            f"Yanlış fuzzy eşleşmesi: {raw} -> {hits_on[0]}"
        )
        assert hits_on[0]["match_type"] == "fuzzy", f"{raw} fuzzy olmalıydı: {hits_on[0]}"
    print("[PASS] B: OCR hata kurtarma örnekleri geçti (6/6 fuzzy)")


def test_prompt_format_unchanged(rag: OsmanlicaSozlukRAG) -> None:
    block = rag.format_reference_block(NEWSPAPER_CLIP, enable_fuzzy=True)
    lines = block.splitlines()
    assert lines[0] == "Referans Sözlük:", f"Başlık bozuk: {lines[0]!r}"
    for ln in lines[1:]:
        assert ln.startswith("- ") and ": " in ln, f"Satır formatı bozuk: {ln!r}"
        assert "fuzzy" not in ln.lower(), f"Prompta yabancı etiket sızdı: {ln!r}"
        assert "source_token" not in ln.lower(), f"Prompta yabancı etiket sızdı: {ln!r}"
    print(f"[PASS] C: Prompt formatı temiz ({len(lines) - 1} madde, '- <kelime>: <anlam>')")


def test_short_word_and_modern_guards(rag: OsmanlicaSozlukRAG) -> None:
    # 4 karakter ve altı kelimelerde fuzzy çalışmamalı
    for short_tok in ("müte", "sara", "ufun", "tara", "nasi"):
        hits = rag.retrieve(short_tok, enable_fuzzy=True)
        assert all(h["match_type"] != "fuzzy" for h in hits), (
            f"Kısa kelimede fuzzy tetiklendi: {short_tok} -> {hits}"
        )

    # RAG_SKIP_MODERN_WORDS çeviri RAG'ında filtrelenmeli ama lookup()'ta eksiksiz dönmeli
    for modern_w in ("manevi", "tasdik", "timarhane", "hücre"):
        rag_hits = rag.retrieve(modern_w, enable_fuzzy=True)
        assert not rag_hits, f"Modern kelime RAG'da filtrelenmedi: {modern_w} -> {rag_hits}"
        lk = rag.lookup(modern_w)
        assert lk is not None and lk.get("meaning"), (
            f"lookup('{modern_w}') modern filtresinden etkilenmemeli!"
        )

    assert "insan" in RAG_SKIP_MODERN_WORDS and "cephe" in RAG_SKIP_MODERN_WORDS
    print("[PASS] D: Kısa kelime (<5) ve RAG_SKIP_MODERN_WORDS korumaları doğrulandı")


def test_false_positive_audit_and_speed(rag: OsmanlicaSozlukRAG) -> None:
    assert VAL_CLEAN_PATH.is_file(), f"Doğrulama dosyası bulunamadı: {VAL_CLEAN_PATH}"
    rows = [
        json.loads(line)
        for line in VAL_CLEAN_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    modern_targets = [r["messages"][-1]["content"] for r in rows]

    # Hız ölçümü (önbelleksiz ilk geçiş)
    rag._fuzzy_cache.clear()
    t0 = time.perf_counter()
    fuzzy_events: list[tuple[int, str, str, float]] = []
    for idx, text in enumerate(modern_targets):
        for h in rag.retrieve(text, enable_fuzzy=True):
            if h["match_type"] == "fuzzy":
                fuzzy_events.append(
                    (idx, str(h.get("source_token", "")), h["word"], float(h["score"]))
                )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    avg_ms = elapsed_ms / len(modern_targets)

    print(
        f"[AUDIT] 399 modern Türkçe hedef cümle | toplam={elapsed_ms:.1f}ms | "
        f"ort={avg_ms:.3f}ms/cümle | fuzzy_tetiklenme={len(fuzzy_events)}"
    )
    for idx, src, word, score in fuzzy_events:
        print(f"    - satır #{idx}: '{src}' -> '{word}' ({score:.2f})")

    assert avg_ms < 10.0, f"RAG çok yavaş: {avg_ms:.2f}ms/cümle (>= 10 ms)"
    assert len(fuzzy_events) <= 20, (
        f"Yanlış-pozitif fuzzy tetiklenmesi çok yüksek: {len(fuzzy_events)} (> 20)"
    )
    print("[PASS] E: Hız (<10 ms) ve yanlış-pozitif eşiği (<=20/399) doğrulandı")


def test_newspaper_clip_ab(rag: OsmanlicaSozlukRAG) -> None:
    hits_off = rag.retrieve(NEWSPAPER_CLIP, enable_fuzzy=False)
    hits_on = rag.retrieve(NEWSPAPER_CLIP, enable_fuzzy=True)

    norms_off = {h["norm_key"] for h in hits_off}
    norms_on = {h["norm_key"] for h in hits_on}
    assert "taarruz" in norms_off
    assert "sirayet" not in norms_off and "müteakib" not in norms_off

    assert {"taarruz", "sirayet", "müteakib", "muhabere"}.issubset(norms_on), (
        f"Gazete kupürü eksik eşleşme: {norms_on}"
    )
    fuzzy_sources = {h.get("source_token") for h in hits_on if h["match_type"] == "fuzzy"}
    for forbidden in ("düşmanın", "köprüden", "cephelere", "bütün"):
        assert forbidden not in fuzzy_sources, f"Yanlış pozitif tespit edildi: {forbidden}"

    print(
        f"[PASS] F: Gazete kupürü A/B | fuzzy=False={sorted(norms_off)} | "
        f"fuzzy=True={sorted(norms_on)}"
    )


if __name__ == "__main__":
    t_init = time.perf_counter()
    rag_instance = OsmanlicaSozlukRAG()
    init_ms = (time.perf_counter() - t_init) * 1000.0
    print(
        f"OsmanlicaSozlukRAG yüklendi ({init_ms:.1f}ms): "
        f"full={len(rag_instance.full_entries)}, exact={len(rag_instance.exact_index)}, "
        f"del1={len(rag_instance._del1_index)}"
    )
    test_exact_and_stem_preserved(rag_instance)
    test_ocr_fuzzy_recovery(rag_instance)
    test_prompt_format_unchanged(rag_instance)
    test_short_word_and_modern_guards(rag_instance)
    test_false_positive_audit_and_speed(rag_instance)
    test_newspaper_clip_ab(rag_instance)
    print("\nTüm sozluk_rag testleri başarıyla geçti!")
