<div align="center">

<img src="assets/logo.png" alt="Nüvis Logo" width="150" style="border-radius:32px;" />

# Nüvis
### Matbu Osmanlıca Belgeler İçin Yapay Zekâ Okuma ve Çeviri Platformu

[![Version](https://img.shields.io/badge/version-1.0.0-E85D4A.svg?style=flat-square)](https://github.com/kycn-creator/nuvis)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg?style=flat-square)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blueviolet?style=flat-square&logo=python)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?style=flat-square&logo=fastapi)](https://fastapi.tiangolo.com)
[![TrOCR](https://img.shields.io/badge/OCR-TrOCR%20FP16%20%2B%20KV%20Cache-orange?style=flat-square)](https://huggingface.co/microsoft/trocr-base-stage1)
[![Qwen2.5](https://img.shields.io/badge/LLM-Qwen2.5--3B--Instruct%20LoRA%20%2F%20GGUF-brightgreen?style=flat-square)](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct)

</div>

---

## 🏛️ Nüvis Nedir?

Adını Osmanlı saray tarihçisi ve yazıcısı **Vakanüvis** geleneğinden alan **Nüvis**, matbu Osmanlıca gazete, dergi ve kitap sayfalarını görselden okuyup bağlamına uygun şekilde günümüz modern Türkçesine çeviren, yerel çalışan uçtan uca bir yapay zekâ platformudur.

`v1.0.0` sürümü üç aşamalı bir hat kullanır:
1. **Göz (`models/ocr`) + Dilimleyici v2 (`dilimleyici_v2.py`):** Eğrilik düzeltme, siyah kenar kırpma, sağdan sola çok sütunlu ayırma ve `auto` modda yatay bant destekli satır tespiti; CUDA'da native **FP16**, **`use_cache=True`**, `torch.inference_mode()` ve toplu okuma (`batch_size=8`).
2. **Sözlük RAG (`sozluk_rag.py` / `OsmanlicaSozlukRAG`):** 9.965 maddelik Osmanlıca–Türkçe sözlük üzerinde tam/ek-soyma eşleşmeleri, modern Türkçe koruma filtresi ve harici paket gerektirmeyen standart kütüphaneli **Damerau-Levenshtein / SymSpell Fuzzy RAG** yedek katmanı (`0.15 ms/cümle`).
3. **Beyin v2 (`Qwen2.5-3B-Instruct` LoRA / GGUF):** OCR gürültüsüne dayanıklı, sözlük-RAG destekli çeviri modeli. Otomatik öncelikli motor yönlendirmesi: **`GGUF (llama-cpp-python) → Ollama (Q8_0 → Q4_K_M) → Transformers/PEFT (4-bit NF4)`**.

---

## 🏗️ Mimari Şema

```
                           [Matbu Osmanlıca Belge]
                                      │
                                      ▼
            ┌──────────────────────────────────────────────────┐
            │  Dilimleyici v2 (dilimleyici_v2.py)              │
            │  • Otomatik eğrilik düzeltme (deskew) & kırpma   │
            │  • Auto yatay bant tespiti (enine geniş kupür)   │
            │  • Çok sütunlu sayfalarda sağdan sola okuma      │
            └─────────────────────────┬────────────────────────┘
                                      │  Satır Görselleri
                                      ▼
            ┌──────────────────────────────────────────────────┐
            │  1) GÖZ — models/ocr (TrOCR, 225.7M Parametre)   │
            │  • ViT Encoder + TrOCR Decoder + Yatay Aynalama  │
            │  • CUDA Native FP16 + use_cache=True + Batch 8   │
            │  • 8 galeri satırında 3.92x hızlanma, 8/8 eşleşme│
            └─────────────────────────┬────────────────────────┘
                                      │  Latin Transkripsiyon
                                      ▼
            ┌──────────────────────────────────────────────────┐
            │  2) SÖZLÜK RAG — OsmanlicaSozlukRAG              │
            │  • 9.965 maddelik sözlük + güvenli ek soyma      │
            │  • Modern Türkçe koruma (RAG_SKIP_MODERN_WORDS)  │
            │  • Standart kütüphaneli SymSpell Fuzzy RAG       │
            │  • Ortalama 0.15 ms/cümle (OCR hatası kurtarma)  │
            └─────────────────────────┬────────────────────────┘
                                      │  Bağlam + Referans Sözlük
                                      ▼
            ┌──────────────────────────────────────────────────┐
            │  3) BEYİN v2 — Qwen2.5-3B-Instruct (LoRA / GGUF) │
            │  • Öncelik: GGUF → Ollama (Q8_0→Q4_K_M) → PEFT   │
            │  • Deterministik (temp=0, repeat_penalty=1.0)    │
            │  • Q8_0 (varsayılan): chrF++ 75.46 | BLEU 61.07  │
            └─────────────────────────┬────────────────────────┘
                                      │
                                      ▼
                     [Günümüz Modern Türkçesi Çevirisi]
```

---

## 📊 Doğrulanmış Benchmark ve Performans Sonuçları

Aşağıdaki tüm ölçümler repodaki gerçek değerlendirme dosyalarından alınmıştır.

### Beyin v2 — 399 Örneklik Temiz Validasyon (`beyin_val_v2_clean.jsonl`)

| Motor / Kuantizasyon | Kaynak Dosya | chrF++ | BLEU | Toplam Süre | Hız |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Transformers / PEFT (4-bit NF4)** | `benchmark_v2_clean.json` | `70.44` | `52.94` | `1033.68 sn` | ~`2590.7 ms/örnek` |
| **Ollama `Q4_K_M` (`rp=1.0`)** | `benchmark_q4_rp10.json` | `74.62` | `60.01` | `104.29 sn` | **`261.4 ms/örnek`** |
| **Ollama `Q8_0` (`rp=1.0`, varsayılan)** | `benchmark_q8_rp10.json` | **`75.46`** | **`61.07`** | `132.68 sn` | **`332.5 ms/örnek`** (**7.8x hızlanma**) |

* **RAG Katkısı (Temiz Set, PEFT v2):** RAG'sız `benchmark_v2_clean_norag.json` (`chrF++ 68.15` / `BLEU 50.92`) → RAG'lı `benchmark_v2_clean.json` (`chrF++ 70.44` / `BLEU 52.94`, **`+2.29 chrF++` / `+2.02 BLEU`**).
* **OCR Gürültülü Set Kazanımı (`beyin_val_v2_noisy.jsonl`, 399 örnek):** Beyin v1 `benchmark_v1_noisy.json` (`chrF++ 45.56` / `BLEU 20.09`) → Beyin v2 + RAG `benchmark_v2_noisy.json` (`chrF++ 51.35` / `BLEU 25.98`, **`+5.79 chrF++` / `+5.89 BLEU`**).

### Göz (TrOCR) ve Uçtan Uca Hız

| Ölçüm | Önceki | v1.0.0 | Sonuç |
| :--- | :---: | :---: | :---: |
| **Göz (TrOCR) — 8 galeri satırı** | `11.04 sn` (`FP32`, seq, `use_cache=False`) | **`2.82 sn`** (`FP16`, `batch_size=8`, `use_cache=True`) | **3.92x hızlanma**, **`8/8` birebir eşleşme** (`CER %10.71`, sıfır kayıp) |
| **Uçtan uca 2 satırlı gazete kupürü** | `17.94 sn` | **`4.25 sn`** *(sıcak çağrı, `Otomatik` mod)* | **4.22x hızlanma** |
| **Göz (TrOCR) — Genel doğrulama** | — | `%87.83` harf / `%60.15` kelime doğruluğu | `CER: %12.17` • `WER: %39.85` • `Eval Loss: 0.6524` |
| **Fuzzy RAG (`test_sozluk_rag.py`)** | `36` yanlış pozitif (`rapidfuzz ≥ 88`) | **`10`** tetiklenme / 399 modern Türkçe cümle | **`0.150 ms/cümle`** |

> **Veri Kaynakları Notu:**
> - **Göz (OCR) verileri (`Goz_Egitim_Seti/`, 8.016 satır):** Sentetik değildir; Hugging Face üzerindeki gerçek matbu arşiv veri setlerinden (`OttomanNLP/Akis-Ottoman-Dataset` ve `asparius/ottoman-ocr-8k`) derlenmiştir.
> - **`sentetik_veri_uretimi.py`:** OCR görselleri üretmek için değil, **yalnızca Beyin (çeviri) modeli** için gerçek Osmanlıca satırların modern Türkçe çeviri çiftlerini oluşturmak amacıyla kullanılmıştır.

---

## ⚙️ Sistem ve Donanım Gereksinimleri

| Çalışma Modu | Donanım | Bellek (VRAM / RAM) | Not |
| :--- | :--- | :---: | :--- |
| **Önerilen (GPU + Ollama Q8_0)** | NVIDIA CUDA Destekli GPU | **≥ 6 GB VRAM** | Göz FP16 + Ollama `nuvis-beyin-v2-q8` (`~3.1 GB` Q8_0 GGUF) |
| **Dengeli (GPU + Ollama Q4_K_M)** | NVIDIA CUDA Destekli GPU | **≥ 4 GB VRAM** | Göz FP16 + Ollama `nuvis-beyin-v2` (`~1.8 GB` Q4_K_M GGUF) |
| **Yedek (Transformers/PEFT)** | NVIDIA GPU veya CPU | **≥ 4 GB VRAM** / **≥ 12 GB RAM** | GGUF ve Ollama yoksa otomatik 4-bit NF4 LoRA fallback |

* **Disk Alanı:** Göz modeli (`~1.5 GB`), Beyin adaptör/GGUF ağırlıkları (`~125 MB` – `3.1 GB`) ve temel bağımlılıklar için en az **10 GB** boş alan önerilir.

---

## 💻 Sıfırdan Kurulum ve Çalıştırma

### 1. Depoyu Klonlayın ve Sanal Ortam Kurun
```bash
git clone https://github.com/kycn-creator/nuvis.git
cd nuvis

python -m venv venv
.\venv\Scripts\activate      # Linux/macOS: source venv/bin/activate
pip install -r requirements.txt
```

### 2. Model Dosyalarını İndirin (Hugging Face)
Model ağırlıkları boyutları nedeniyle Git deposunda tutulmaz; tüm üretim ağırlıkları Hugging Face üzerinde [`EnsarKycn/nuvis-v1-models`](https://huggingface.co/EnsarKycn/nuvis-v1-models) deposunda barındırılır. Tek satırla doğrudan `models/` klasörüne indirebilirsiniz:

```bash
python -c "from huggingface_hub import snapshot_download; snapshot_download('EnsarKycn/nuvis-v1-models', local_dir='models')"
```

İndirme sonrası yerel klasör yapısı:

```
nuvis/
└── models/
    ├── ocr/                           # Göz (TrOCR) — config.json, model.safetensors, processor
    ├── gguf/
    │   ├── nuvis-beyin-q8_0.gguf      # Önerilen Beyin v2 Q8_0 GGUF (~3.1 GB)
    │   └── nuvis-beyin-q4_k_m.gguf    # Hafif Beyin v2 Q4_K_M GGUF (~1.8 GB)
    └── lora/                          # Beyin v2 PEFT/LoRA adaptörü (Transformers fallback)
```

* **Eksik Model Uyarısı:** `python app.py` çalıştırıldığında `models/ocr` (veya Transformers fallback modunda `models/lora`) eksikse terminalde yukarıdaki `EnsarKycn/nuvis-v1-models` indirme komutu gösterilir.
* **Kendi GGUF'ini Üretmek:** `models/lora` adaptörünü baz modelle birleştirmek için [merge_beyin_v2.py](merge_beyin_v2.py) betiğini kullanabilirsiniz (`python merge_beyin_v2.py --help`).

### 3. Önerilen Hızlı Kurulum (Ollama — Q8_0 / Q4_K_M)
[Ollama](https://ollama.com/) kuruluysa taşınabilir göreli yollu şablonları kullanarak modeli doğrudan kaydedin:

```bash
# Önerilen (Q8_0 — en yüksek kalite, varsayılan öncelik)
ollama create nuvis-beyin-v2-q8 -f Modelfile.q8.example

# Alternatif (Q4_K_M — daha düşük VRAM, en hızlı)
ollama create nuvis-beyin-v2 -f Modelfile.q4.example
```

> Not: `Modelfile.q8.example` ve `Modelfile.q4.example` dosyaları göreli yol (`./models/gguf/...`) kullanır ve üretim ayarlarını (`temperature 0`, `repeat_penalty 1.0`, `num_ctx 2048`) içerir.

### 4. Uygulamayı Başlatın
```bash
python app.py
```

Açılış terminalinde aktif Göz ayarları (`dtype`, `use_cache`, `batch_size`) ve seçilen Beyin motoru (`GGUF`, `Ollama` veya `Transformers/PEFT`) gösterilir. Tarayıcınızdan **`http://localhost:8000`** adresini açabilirsiniz.

---

## 🔧 Ortam Değişkenleri

| Değişken | Varsayılan | Açıklama |
| :--- | :--- | :--- |
| `NUVIS_BEYIN_BACKEND` | `auto` | Motor seçimi: `auto` (`GGUF → Ollama → Transformers/PEFT`), `gguf`, `ollama` veya `transformers` |
| `NUVIS_OLLAMA_MODEL` | `nuvis-beyin-v2-q8` *(yoksa `nuvis-beyin-v2`)* | Kullanılacak Ollama model adını manuel belirler |
| `NUVIS_OLLAMA_URL` | `http://127.0.0.1:11434` | Ollama sunucu adresi |
| `NUVIS_GGUF_PATH` | `models/gguf/nuvis-beyin-q8_0.gguf` *(yoksa `nuvis-beyin-q4_k_m.gguf`)* | Doğrudan `llama-cpp-python` ile yüklenecek GGUF dosya yolu |
| `NUVIS_REPEAT_PENALTY` | `1.0` | GGUF / Ollama tekrar cezası (`1.0` benchmark'ta en yüksek skoru verdi) |
| `NUVIS_GOZ_BATCH_SIZE` | `8` | Çok satırlı belgelerde TrOCR toplu okuma (batch) boyutu |

---

## 🖥️ Arayüz Özellikleri (`v1.0.0`)

* **1. Görselden Oku ve Çevir:** Matbu Osmanlıca gazete veya kitap görselini sürükleyip bırakın ya da `Ctrl + V` ile yapıştırın; **`v2` (çok sütunlu / otomatik düzeltme)** veya **`v1` (klasik)** dilimleyiciyi seçin; okunan her satırı yerinde düzenleyip yalnızca çeviriyi yeniden çalıştırın.
* **2. Metin Çevirisi:** Latin harfli Osmanlıca metinleri Sözlük RAG + Beyin v2 hattıyla doğrudan modern Türkçeye aktarın.
* **3. Osmanlıca Sözlük:** 9.965 maddelik deterministik (LLM'siz) sözlük araması; tam, diyakritik-normalize, ek-soyulmuş ve yakın öneri sonuçları.
* **Hızlı Deneme Örnekleri:** Eğitimde hiç görülmemiş doğrulama satırlarıyla tek tıkla uçtan uca test yapın.

---

## ✅ Testleri Çalıştırma

```bash
python test_dilimleyici_v2.py
python test_sozluk_rag.py
```

---

## 📂 Dizin Yapısı

```
├── models/                        # (Git dışında) HF EnsarKycn/nuvis-v1-models ağırlıkları
│   ├── ocr/                       # Göz (TrOCR) üretim modeli
│   ├── gguf/                      # Beyin v2 Q8_0 ve Q4_K_M GGUF dosyaları
│   └── lora/                      # Beyin v2 PEFT/LoRA adaptörü
├── app.py                         # Nüvis v1.0.0 ana başlatıcı
├── nuvis_arayuz.py                # FastAPI + Uvicorn web arayüzü, hibrit Beyin & OCR API
├── dilimleyici_v2.py              # Eğrilik düzeltme, çok sütunlu ve auto yatay bant dilimleyici
├── sozluk_rag.py                  # OsmanlicaSozlukRAG + standart kütüphaneli SymSpell Fuzzy RAG
├── merge_beyin_v2.py              # Beyin v2 LoRA adaptör birleştirme betiği (FP16/BF16, CPU)
├── merge_lora.py                  # Genel parametrik LoRA birleştirme betiği
├── benchmark_beyin.py             # chrF++ / BLEU değerlendirme betiği (PEFT & Ollama)
├── Modelfile.q8.example           # Taşınabilir Ollama Q8_0 şablonu (göreli yol)
├── Modelfile.q4.example           # Taşınabilir Ollama Q4_K_M şablonu (göreli yol)
├── test_dilimleyici_v2.py         # Dilimleyici v2 birim testleri
├── test_sozluk_rag.py             # Sözlük RAG, hız ve yanlış-pozitif denetim testleri
├── osmanlica_turkce_sozluk.json   # 9.965 maddelik Osmanlıca-Türkçe sözlük
├── assets/logo.png                # Nüvis marka logosu
├── goz_ocr_egitimi.py             # TrOCR OCR eğitim betiği
├── beyin_lora_egitimi_v2.py       # Qwen2.5 QLoRA v2 eğitim betiği
├── veri_hazirla_v2.py             # Beyin v2 veri hazırlama (OCR gürültüsü + RAG)
├── sentetik_veri_uretimi.py       # Beyin çeviri çiftleri için metin üretim betiği
├── requirements.txt               # Python bağımlılıkları
├── LICENSE                        # MIT Lisansı
└── .gitignore                     # Git dışında tutulan ağırlık/geçici dosya kuralları
```

---

## ⚖️ Lisans, Atıflar ve Kullanım Koşulları

### Kaynak Kod Lisansı
Bu depodaki tüm uygulama, eğitim, değerlendirme ve yardımcı betiklerin kaynak kodları [MIT Lisansı](LICENSE) (`Copyright (c) 2026 Nüvis`) kapsamında açık kaynak olarak lisanslanmıştır.

### Model Ağırlıkları Lisans Ayrımı (`EnsarKycn/nuvis-v1-models`)
Paylaşılan eğitilmiş model ağırlıkları kaynak kod lisansından **ayrıdır** ve türetildikleri taban modellerin kendi lisans koşullarına tabidir:

| Model Bileşeni | Klasör | Taban Model | Lisans | Kullanım Kapsamı |
| :--- | :--- | :--- | :--- | :--- |
| **Göz (OCR)** | `models/ocr/` | [`microsoft/trocr-base-stage1`](https://huggingface.co/microsoft/trocr-base-stage1) | **MIT Lisansı** | Genel kullanım (taban model lisansı kapsamında) |
| **Beyin v2 (Çeviri)** | `models/gguf/`, `models/lora/` | [`Qwen/Qwen2.5-3B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct) | **Qwen Research License Agreement** | Yalnızca **araştırma ve ticari olmayan** kullanım |

> **Built with Qwen:** Nüvis Beyin v2 modeli, [`Qwen/Qwen2.5-3B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct) taban modeli üzerine QLoRA ile ince ayar yapılarak ve GGUF (`Q8_0` / `Q4_K_M`) biçiminde niceleme uygulanarak oluşturulmuştur. Ticari kullanım için Qwen'in resmî lisans koşullarının ayrıca incelenmesi gerekir.

### Veri Setleri ve Sözlük Atıfları
* **Göz (OCR) Eğitim Verisi (`Goz_Egitim_Seti/`, 8.016 gerçek matbu satır):**
  * [`OttomanNLP/Akis-Ottoman-Dataset`](https://huggingface.co/datasets/OttomanNLP/Akis-Ottoman-Dataset)
  * [`asparius/ottoman-ocr-8k`](https://huggingface.co/datasets/asparius/ottoman-ocr-8k)
* **Beyin Çeviri Çiftleri:** Yukarıdaki gerçek Osmanlıca satırlardan `sentetik_veri_uretimi.py` (Gemini API) ile üretilen paralel çeviri çiftleri ve `veri_hazirla_v2.py` ile eklenen OCR gürültüsü + sözlük RAG bağlamı.
* **Osmanlıca–Türkçe Sözlük (`osmanlica_turkce_sozluk.json`, 9.965 madde):** [`TurkOpenDataOrg/Ottoman2Turkish_dictionary`](https://huggingface.co/datasets/TurkOpenDataOrg/Ottoman2Turkish_dictionary) veri setinden (`split="train"`) çıkarılıp tekilleştirilmiştir.

### Sorumluluk Reddi
Bu proje ve paylaşılan model ağırlıkları yalnızca **akademik, araştırma ve ticari olmayan** amaçlarla **"olduğu gibi" (as-is)** sunulmaktadır. Tarihî belge okumaları ve modern Türkçe çeviriler için doğruluk garantisi verilmez. Üçüncü taraf taban model ve veri setlerinin lisans koşullarına uymak kullanıcının sorumluluğundadır.
