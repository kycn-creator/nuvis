<div align="center">

<img src="assets/logo.png" alt="Nüvis Logo" width="150" style="border-radius:32px;" />

# Nüvis
### Matbu Osmanlıca Belgeler İçin Yapay Zekâ Okuma ve Çeviri Platformu

[![Version](https://img.shields.io/badge/version-1.0.0-E85D4A.svg?style=flat-square)](https://github.com/kycn-creator/Cevdet-Translate)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg?style=flat-square)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12-blueviolet?style=flat-square&logo=python)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-009688?style=flat-square&logo=fastapi)](https://fastapi.tiangolo.com)
[![TrOCR](https://img.shields.io/badge/OCR-TrOCR--Stage1-orange?style=flat-square)](https://huggingface.co/microsoft/trocr-base-stage1)
[![Qwen2.5](https://img.shields.io/badge/LLM-Qwen2.5--3B--Instruct%20(QLoRA)-brightgreen?style=flat-square)](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct)

</div>

---

## 🏛️ Nüvis Nedir?

Adını Osmanlı saray tarihçisi ve yazıcısı **Vakanüvis** geleneğinden alan **Nüvis**, matbu Osmanlıca gazete, dergi ve kitap sayfalarını görselden okuyup bağlamına uygun şekilde günümüz modern Türkçesine çeviren iki aşamalı bir yapay zekâ platformudur.

Sistem, görme ve anlama görevlerini iki uzman modele ayırır:
1. **Göz (OCR):** Yatay aynalama (horizontal mirroring) tekniğiyle eğitilmiş, matbu Osmanlıca satırları Latin alfabesine aktaran `microsoft/trocr-base-stage1` modeli.
2. **Beyin (Çeviri & Anlamlandırma):** 17.066 tarihî çeviri kaydı ve 9.965 maddelik sözlükle eğitilmiş `Qwen2.5-3B-Instruct` 4-bit NF4 QLoRA modeli.

---

## 🏗️ Mimari Şema

```
                             [Matbu Osmanlıca Belge]
                                        │
                                        ▼
                  ┌───────────────────────────────────────────┐
                  │   OpenCV Akıllı Satır Dilimleyici         │
                  │   (Yatay Projeksiyon + Morfolojik Filtre) │
                  └─────────────────────┬─────────────────────┘
                                        │  Satır Görselleri
                                        ▼
                  ┌───────────────────────────────────────────┐
                  │   GÖZ — TrOCR OCR Modeli                  │
                  │   • ViT Encoder + TrOCR Decoder           │
                  │   • Yatay Aynalama (Mirroring) Hizalaması │
                  │   • 225.7M Parametre                      │
                  │   • Harf Doğruluğu: %87.83 (CER: %12.17)  │
                  └─────────────────────┬─────────────────────┘
                                        │  Latin Transkripsiyon
                                        ▼
                  ┌───────────────────────────────────────────┐
                  │   BEYİN — Qwen2.5 QLoRA                   │
                  │   • Qwen2.5-3B-Instruct (4-Bit NF4 LoRA)  │
                  │   • 17.066 Eğitim / 897 Doğrulama Kaydı   │
                  │   • 9.965 Maddelik Osmanlıca Sözlük       │
                  │   • Doğrulama Token Doğruluğu: %85.02     │
                  └─────────────────────┬─────────────────────┘
                                        │
                                        ▼
                       [Günümüz Modern Türkçesi Çevirisi]
```

---

## 🚀 Başarı Metrikleri

| Bileşen | Mimari / Yöntem | Doğruluk | Hata / Kayıp (Loss) |
| :--- | :--- | :---: | :---: |
| **Göz (OCR)** | `microsoft/trocr-base-stage1` + Yatay Aynalama | **%87.83 Harf Doğruluğu** | CER: %12.17 &bull; Eval Loss: 0.6524 |
| **Beyin (Çeviri)** | `Qwen2.5-3B-Instruct` (4-Bit NF4 QLoRA) | **%85.02 Token Doğruluğu** | Eval Loss: 0.7590 &bull; Train Loss: 0.6784 |

---

## ⚙️ Sistem ve Donanım Gereksinimleri

| Çalışma Modu | Donanım | Bellek (VRAM / RAM) | Not |
| :--- | :--- | :---: | :--- |
| **Önerilen (GPU)** | NVIDIA CUDA Destekli GPU | **≥ 4 GB VRAM** (~3.5 GB kullanım) | 4-bit NF4 QLoRA ile hızlı okuma ve çeviri |
| **Yedek (CPU)** | Modern Çok Çekirdekli CPU | **≥ 12 GB RAM** | CUDA GPU yoksa otomatik CPU moduna geçer (daha yavaş çalışır) |

* **Disk Alanı:** Eğitilmiş Göz (~1.5 GB) ve Beyin (~125 MB) ağırlıkları + temel Qwen2.5 modeli için en az **10 GB** boş alan önerilir.
* **Otomatik Model İndirme:** `python app.py` ilk kez çalıştırıldığında, yerel diskte eksik olan eğitilmiş model ağırlıkları (`Capa_Goz_TrOCR/final_model` ve `Capa_Beyin_Qwen25_LoRA/final_adapter`) bu deponun **GitHub Releases (`v1.0.0`)** sekmesinden otomatik olarak indirilir ve çıkarılır.

---

## 💻 Hızlı Başlangıç

### 1. Depoyu Klonlayın
```bash
git clone https://github.com/kycn-creator/Cevdet-Translate.git
cd Cevdet-Translate
```

### 2. Sanal Ortamı Kurun ve Bağımlılıkları Yükleyin
```bash
python -m venv venv
.\venv\Scripts\activate

pip install -r requirements.txt
```

### 3. Web Arayüzünü Başlatın
```bash
python app.py
```

> **İlk Çalıştırma Notu:** Model ağırlıkları yerel klasörde yoksa otomatik olarak GitHub Releases (`v1.0.0`) üzerinden indirilir. İndirme tamamlandığında tarayıcınızdan **`http://localhost:8000`** adresini açabilirsiniz.

---

## 🖥️ Arayüz Özellikleri (v1.0.0)

* **1. Görselden Oku ve Çevir:** Matbu Osmanlıca gazete veya kitap sayfasını sürükleyip bırakın ya da `Ctrl + V` ile yapıştırın; Nüvis satırları ayırır, okur ve günümüz Türkçesine çevirir.
* **2. Metin Çevirisi:** Transkripsiyon veya eski Türkçe metinleri doğrudan modern Türkçeye aktarın.
* **3. Osmanlıca Sözlük:** 9.965 maddelik sözlük taraması ve yapay zekâ destekli bağlamsal kelime açıklaması.
* **Hızlı Deneme Örnekleri:** Modelin eğitimde hiç görmediği doğrulama satırlarını tek tıkla test edin.

---

## 📂 Dizin Yapısı

```
├── app.py                         # Nüvis v1.0.0 ana başlatıcı
├── capa_arayuz.py                 # FastAPI + Uvicorn web arayüzü ve API
├── assets/
│   └── logo.png                   # Nüvis marka logosu
├── osmanlica_turkce_sozluk.json   # 9.965 maddelik Osmanlıca-Türkçe sözlük
├── sentetik_veri_uretimi.py       # 8.000 satırlık sentetik veri üretim betiği
├── veri_birlestirme.py            # Train / Validation veri seti bölücü
├── goz_ocr_egitimi.py             # TrOCR OCR eğitim betiği
├── beyin_lora_egitimi.py          # Qwen2.5 QLoRA eğitim betiği
├── beyin_train.jsonl              # Beyin eğitim seti (17.066 kayıt)
├── beyin_val.jsonl                # Beyin doğrulama seti (897 kayıt)
├── Goz_Egitim_Seti/               # Göz eğitim seti (8.016 satır görseli ve jsonl)
├── requirements.txt               # Python bağımlılıkları
├── LICENSE                        # MIT Lisansı
└── .gitignore                     # Git tarafından göz ardı edilecek dosyalar
```

---

## ⚖️ Lisans

Bu proje [MIT Lisansı](LICENSE) kapsamında açık kaynak olarak lisanslanmıştır.
