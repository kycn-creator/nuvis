# -*- coding: utf-8 -*-
"""
Nüvis — Ortak Osmanlıca Sözlük RAG Modülü (`sozluk_rag.py`)
===========================================================
Hem Beyin v2 eğitim verisi hazırlığında (`veri_hazirla_v2.py`) hem de
çıkarım katmanında (`nuvis_arayuz.py`) birebir aynı normalizasyon ve
sözlük erişimi mantığını sağlamak için ortaklaştırılmıştır.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from rapidfuzz import fuzz, process

DEFAULT_DICT_PATH = Path(__file__).resolve().parent / "osmanlica_turkce_sozluk.json"

_DIACRITIC_TRANS = str.maketrans(
    {
        "â": "a",
        "î": "i",
        "û": "u",
        "ê": "e",
        "ô": "o",
        "ä": "a",
        "ï": "i",
        "á": "a",
        "à": "a",
        "é": "e",
        "í": "i",
        "ó": "o",
        "ú": "u",
    }
)

_TOKEN_SPLIT_RE = re.compile(r"[A-Za-zÇĞİÖŞÜçğıöşüÂÎÛÊÔâîûêô'\u2019]+")
_NON_ALPHA_RE = re.compile(r"[^a-zçğıöşü]+")
_WS_RE = re.compile(r"\s+")

# Sıklıkla sözlük aramasında gürültü oluşturan işlevsel/bağlaç/zamir kelimeler
_RAW_STOPWORDS = {
    "bir", "ve", "bu", "şu", "o", "ile", "için", "gibi", "daha", "kadar",
    "olan", "olarak", "oldu", "olur", "olup", "olsa", "olsun", "olmaz",
    "olduğu", "olduğunu", "olduğundan", "etdi", "etti", "eden", "edilen",
    "yapılan", "bulunan", "fakat", "ancak", "lakin", "ama", "sonra", "önce",
    "böyle", "şöyle", "öyle", "bütün", "hiç", "çok", "az", "pek", "hem",
    "bile", "sanki", "değil", "var", "yok", "vardır", "yoktur", "artık",
    "şimdi", "bazen", "zaten", "hatta", "çünkü", "yahut", "veya", "ya",
    "nasıl", "neden", "niçin", "hangi", "kim", "kime", "kimi", "kimin",
    "kendi", "kendisi", "kendisine", "onlar", "onların", "onları", "bunlar",
    "bunları", "şunlar", "biz", "siz", "bizim", "sizin", "benim", "senin",
    "onun", "bunun", "şunun", "bunu", "şunu", "buna", "şuna", "bunda",
    "onda", "bundan", "ondan", "bana", "sana", "bize", "size", "diye",
    "dedi", "derler", "geldi", "gitti", "yaptı", "aldı", "verdi", "üzerine",
    "üzere", "doğru", "karşı", "göre", "beri", "dolayı", "rağmen", "yalnız",
    "sadece", "ayrıca", "burada", "orada", "şurada", "nerede", "nereye",
    "oradan", "buradan", "zaman", "taraf", "tarafından", "şekilde", "halde",
    "idi", "imiş", "ise", "içinde", "arasında", "önünde", "arkasında",
    "altında", "üstünde", "sonunda", "başka", "diğer", "büyük", "küçük",
    "yeni", "eski", "güzel", "biri", "birisi", "herkes", "kimse", "şey",
    "şeyler", "aynı", "evet", "hayır", "belki", "yine", "tekrar", "hemen",
    "henüz", "her", "tüm", "bazı", "birkaç", "böylece",
    "de", "da", "ki", "mi", "mı", "mu", "mü", "eğer",
    "efendi", "bey", "paşa", "hanım", "ağa",
}

# En uzundan en kısaya sıralı yaygın Türkçe/Osmanlıca çekim ve izafet ekleri
_COMMON_SUFFIXES: tuple[str, ...] = tuple(
    sorted(
        {
            "larından", "lerinden", "larına", "lerine", "larını", "lerini",
            "larıyla", "leriyle", "ları", "leri", "larda", "lerde",
            "lardan", "lerden", "ların", "lerin", "lar", "ler",
            "ımız", "imiz", "umuz", "ümüz", "ınız", "iniz", "unuz", "ünüz",
            "sının", "sinin", "sunun", "sünün", "sına", "sine", "sını", "sini",
            "sında", "sinde", "sından", "sinden",
            "yla", "yle", "ıyla", "iyle",
            "dan", "den", "tan", "ten", "nda", "nde", "ndan", "nden",
            "nın", "nin", "nun", "nün", "ına", "ine", "ını", "ini", "unu", "ünü",
            "da", "de", "ta", "te", "na", "ne", "la", "le", "ca", "ce", "ça", "çe",
            "lık", "lik", "luk", "lük", "lı", "li", "lu", "lü",
            "sız", "siz", "suz", "süz",
            "si", "sı", "su", "sü", "ni", "nı", "nu", "nü",
            "in", "ın", "un", "ün", "i", "ı", "u", "ü", "a", "e",
        },
        key=len,
        reverse=True,
    )
)


def turkish_lower(text: str) -> str:
    """Türkçe büyük/küçük harf kurallarına (İ->i, I->ı) uygun küçük harfe çevirir."""
    return text.replace("İ", "i").replace("I", "ı").lower()


def normalize_ottoman_token(token: str) -> str:
    """Kelimeyi küçültür, şapka/diyakritikleri sadeleştirir ve noktalama işaretlerini temizler."""
    lowered = turkish_lower(token).translate(_DIACRITIC_TRANS)
    # Kesme işareti sonrası ek ayrımı için yalnızca tekil parçalar temizlenir
    return _NON_ALPHA_RE.sub("", lowered)


TURKISH_STOPWORDS: frozenset[str] = frozenset(
    norm for w in _RAW_STOPWORDS if (norm := normalize_ottoman_token(w))
)

# Çeviri RAG bağlamına girdiğinde modeli gereksiz eşanlamlı sadeleştirmeye iten,
# günümüz Türkçesinde zaten doğrudan yaşayan kelimeler (kolayca genişletilebilir).
# NOT: Bu küme YALNIZCA RAG çeviri ipuçlarında uygulanır; doğrudan sözlük aramasını etkilemez.
_RAW_RAG_SKIP_MODERN_WORDS = {
    # Benchmark hata analizinden tespit edilenler
    "manevi", "manevî", "hücre", "mahsus", "mahsûs",
    "tımarhane", "timarhane", "tasdik", "tasdîk",
    "nihayet", "resul", "âlem", "alem", "zâlim", "zalim",
    # Günümüz Türkçesinde yaygın kullanılan diğer ortak kelimeler
    "vatan", "millet", "hukuk", "şeref", "devlet", "hayat", "kalem",
    "haber", "asker", "hakikat", "adalet", "memleket", "mesele", "sebep",
    "netice", "kuvvet", "kanun", "hareket", "resmi", "milli", "siyasi",
    "tarih", "tarihi", "sanat", "şüphe", "şahit", "şehit", "meclis",
    "memur", "merkez", "merhamet", "mesafe", "meslek", "meşhur", "meşgul",
    "mevcut", "mevsim", "meydan", "müdür", "mühendis", "mühim", "mükemmel",
    "müşteri", "rahat", "rica", "ruh", "rüya", "sabır", "sahip", "sahne",
    "sakin", "samimi", "sayfa", "selam", "sene", "serbest", "seviye",
    "seyahat", "sıfat", "sohbet", "sürat", "tabiat", "tabii", "tahmin",
    "takip", "talep", "tamir", "tarif", "tatil", "tavır", "tavsiye",
    "tayin", "tebessüm", "tebrik", "tedavi", "tehdit", "tehlike", "teklif",
    "telaş", "temas", "temin", "temsil", "tercih", "tercüme", "tereddüt",
    "tesadüf", "teselli", "tesir", "teslim", "tespit", "teşekkür", "teşhis",
    "teşvik", "ticaret", "tuhaf", "ufuk", "ümit", "vakit", "vasıta",
    "vicdan", "vücut", "yemin", "zafer", "zahmet", "zarar", "zayıf",
    "zemin", "zengin", "zevk", "zihin", "zulüm",
    # 399 modern Türkçe hedef cümle yanlış-pozitif denetiminden eklenenler
    "halbuki", "hâlbuki", "evvel", "evvelki", "ziyaret", "ihtiyaç", "ihtiyac",
    "tertip", "tertib", "cevap", "cevab", "miktar", "mikdar",
    "mescit", "mescid", "ciddiyet", "ciddiyyet", "medeniyet", "medeniyyet",
    "mahkumiyet", "mahkûmiyet", "muayene", "mesut", "küstah", "tespih",
    "insan", "sabah", "beyaz", "hazır", "kavga", "masal", "telefon",
    "cehennem", "hayal", "mezar", "ateş", "cinayet", "çaylak", "maskara",
    "hisset", "hissetti", "benzer", "vilayet", "eyalet", "misafir",
    "taraftar", "tedarik", "hazret", "rezil", "garip", "nasip", "galip",
    "ispat", "harap", "düşman", "köprü", "cephe", "ankara", "istanbul",
    "anadolu", "türkiye", "osmanlı",
}

RAG_SKIP_MODERN_WORDS: frozenset[str] = frozenset(
    norm for w in _RAW_RAG_SKIP_MODERN_WORDS if (norm := normalize_ottoman_token(w))
)


_VOWELS: frozenset[str] = frozenset("aeıioöuü")

# Osmanlıca matbu/OCR nokta ve şekil karışmaları + Türkçe ötümlüleşme çiftleri
_OTTOMAN_CONFUSABLE_PAIRS: frozenset[tuple[str, str]] = frozenset(
    (a, b) if a <= b else (b, a)
    for a, b in (
        ("b", "p"), ("b", "t"), ("b", "n"), ("t", "n"), ("t", "s"),
        ("c", "ç"), ("c", "h"), ("ç", "h"),
        ("d", "z"), ("d", "t"), ("r", "z"),
        ("s", "ş"), ("s", "z"),
        ("k", "g"), ("k", "ğ"), ("g", "ğ"), ("k", "h"),
        ("f", "v"), ("f", "k"),
    )
)
_FINAL_DEVOICE_PAIRS: frozenset[tuple[str, str]] = frozenset(
    (a, b) if a <= b else (b, a)
    for a, b in (("b", "p"), ("d", "t"), ("c", "ç"))
)

_CHAR_BITS: dict[str, int] = {
    ch: (1 << idx) for idx, ch in enumerate("abcçdefgğhıijklmnoöprsştuüvyz")
}

# Bulanık arama öncesi tek-adımlı güvenli çok-harfli Türkçe çekim ekleri
# (1 harfli kör soyma yapmaz: 'ziyarete->ziyare', 'mustafa->mustaf' gibi bozuk gövde üretmez)
_FUZZY_SUFFIXES: tuple[str, ...] = tuple(
    sorted(
        {
            "larından", "lerinden", "larına", "lerine", "larını", "lerini",
            "larıyla", "leriyle", "ları", "leri", "larda", "lerde",
            "lardan", "lerden", "ların", "lerin", "lar", "ler",
            "ımız", "imiz", "umuz", "ümüz", "ınız", "iniz", "unuz", "ünüz",
            "sının", "sinin", "sunun", "sünün", "sına", "sine", "sını", "sini",
            "sında", "sinde", "sından", "sinden",
            "yla", "yle", "ıyla", "iyle", "uyla", "üyle",
            "ndan", "nden", "dan", "den", "tan", "ten",
            "nın", "nin", "nun", "nün",
            "ına", "ine", "una", "üne", "ını", "ini", "unu", "ünü",
            "nda", "nde", "da", "de",
            "lık", "lik", "luk", "lük", "sız", "siz", "suz", "süz",
            "in", "ın", "un", "ün",
        },
        key=len,
        reverse=True,
    )
)


def _word_char_mask(word: str) -> int:
    mask = 0
    for ch in word:
        mask |= _CHAR_BITS.get(ch, 0)
    return mask


def damerau_levenshtein_distance(a: str, b: str, max_dist: int = 2) -> int:
    """Bitişik yer değiştirme destekli (OSA) ve erken kesmeli Damerau-Levenshtein mesafesi."""
    la, lb = len(a), len(b)
    if abs(la - lb) > max_dist:
        return max_dist + 1
    if a == b:
        return 0
    prev2: list[int] | None = None
    prev1 = list(range(lb + 1))
    for i in range(1, la + 1):
        ca = a[i - 1]
        cur = [i] + [0] * lb
        row_min = i
        for j in range(1, lb + 1):
            cb = b[j - 1]
            cost = 0 if ca == cb else 1
            val = min(prev1[j] + 1, cur[j - 1] + 1, prev1[j - 1] + cost)
            if prev2 is not None and i > 1 and j > 1 and ca == b[j - 2] and a[i - 2] == cb:
                val = min(val, prev2[j - 2] + 1)
            cur[j] = val
            if val < row_min:
                row_min = val
        if row_min > max_dist:
            return max_dist + 1
        prev2 = prev1
        prev1 = cur
    return prev1[lb]


def _is_plausible_single_edit(a: str, b: str) -> bool:
    """5-6 karakterli gövdelerde tek düzenlemenin Osmanlıca/OCR kaynaklı olup olmadığını doğrular."""
    la, lb = len(a), len(b)
    if la == lb:
        diffs = [(ca, cb) for ca, cb in zip(a, b) if ca != cb]
        if len(diffs) == 1:
            ca, cb = diffs[0]
            if ca in _VOWELS and cb in _VOWELS:
                return True
            pair = (ca, cb) if ca <= cb else (cb, ca)
            return pair in _OTTOMAN_CONFUSABLE_PAIRS
        return len(diffs) == 2  # bitişik harf yer değiştirmesi (DL=1)
    longer, shorter = (a, b) if la > lb else (b, a)
    i = 0
    while i < len(shorter) and longer[i] == shorter[i]:
        i += 1
    extra = longer[i]
    # İkiz ünsüz / şedde düşmesi veya eklenmesi (ör. taaruz/taarruz, teşebüs/teşebbüs)
    if (i > 0 and longer[i - 1] == extra) or (i + 1 < len(longer) and longer[i + 1] == extra):
        return True
    # Ünlü düşmesi veya eklenmesi
    return extra in _VOWELS


def generate_stem_candidates(norm_token: str, min_stem_len: int = 4) -> list[str]:
    """Tam kelime + en fazla 2 adımlı temel ek soyma adaylarını döndürür."""
    candidates: list[str] = []
    if not norm_token:
        return candidates
    candidates.append(norm_token)

    frontier = [norm_token]
    seen = {norm_token}
    for _round in range(2):
        next_frontier: list[str] = []
        for word in frontier:
            for suf in _COMMON_SUFFIXES:
                if word.endswith(suf) and len(word) - len(suf) >= min_stem_len:
                    stem = word[: -len(suf)]
                    if stem not in seen:
                        seen.add(stem)
                        candidates.append(stem)
                        next_frontier.append(stem)
        frontier = next_frontier
        if not frontier:
            break
    return candidates


_SPLIT_G_RE = re.compile(r"([A-Za-zÇĞİÖŞÜçğıöşüÂÎÛÊÔâîûêô]+)\s+(ğ[a-zçğıöşüâîûêô]*)")
_SPLIT_S_RE = re.compile(r"([A-Za-zÇĞİÖŞÜçğıöşüÂÎÛÊÔâîûêô]+)\s+(ş[a-zçğıöşüâîûêô]*)")
_SPLIT_I_RE = re.compile(r"([A-Za-zÇĞİÖŞÜçğıöşüÂÎÛÊÔâîûêô]+)\s+(ı[a-zçğıöşüâîûêô]*)")
_SH_CONSONANT_RE = re.compile(r"^ş[bcçdfgğhjklmnprsştvyz]")

_SH_SHORT_SUFFIXES = frozenset({"şı", "şi", "şa", "şe", "şın", "şin", "şım", "şim"})
_PROTECTED_LEFT_BEFORE_SH = frozenset(
    {
        "ve", "bir", "bu", "şu", "o", "her", "hiç", "çok", "az", "en",
        "ile", "için", "gibi", "daha", "kadar", "olan", "veya", "ya",
        "da", "de", "ne", "ki", "hem", "ama", "fakat",
    }
)
_REAL_I_START_WORDS = frozenset(
    {
        "ırmak", "ırmağı", "ırmağın", "ırmağa", "ırmaklar", "ırmakları",
        "ışık", "ışığı", "ışığın", "ışığa", "ışıklı", "ışıklar", "ışıkları",
        "ışılda", "ışıldar", "ışıldayan", "ışın", "ışını", "ışınlar",
        "ılık", "ılıca", "ıslak", "ıslat", "ıslah", "ıslahat", "ıslık",
        "ıssız", "ıstırap", "ıstılah", "ıspanak", "ısmarla", "ısrar", "ısrarlı",
        "ızdırap", "ızgara", "ısı", "ısısı", "ısınma", "ısıtma",
        "ırk", "ırkı", "ırkçı", "ırz", "ırzı", "ırak", "ıtır", "ıtri",
        "ıskarta", "ıstakoz", "ılgın",
    }
)
_SAFE_LEFT_BEFORE_I = frozenset(
    {
        "ve", "bir", "bu", "şu", "o", "çok", "az", "en", "her", "hiç",
        "ile", "için", "gibi", "daha", "kadar", "olan", "veya", "ya",
        "da", "de", "ne", "ki", "hem", "ama", "fakat",
        "sıcak", "soğuk", "parlak", "tatlı", "acı", "güzel", "büyük", "küçük",
        "uzun", "kısa", "ince", "kalın", "yeni", "eski", "kuru", "yaş",
        "dar", "geniş", "derin", "yüksek", "alçak", "kötü", "iyi",
        "güneş", "ay", "su", "hava", "ateş", "elektrik", "renkli", "hafif",
        "beyaz", "sarı", "kırmızı", "yeşil", "mavi", "kara", "siyah",
        "iki", "üç", "dört", "beş", "on", "yüz", "bin",
        "iç", "dış", "üst", "alt", "ön", "arka", "sağ", "sol",
        "tüm", "bütün", "bazı", "birkaç", "başka", "diğer", "aynı", "kendi",
        "böyle", "şöyle", "öyle", "oldukça",
    }
)


def repair_pdf_split_spaces(text: str) -> str:
    """PDF kazımasından kalan bozuk ' ı', ' ş' ve ' ğ' boşluklarını gerçek kelimeleri koruyarak birleştirir."""
    fixed = text
    for _ in range(3):
        prev = fixed
        # Türkçe'de 'ğ' ile başlayan kelime olmadığı için ' ğ...' her zaman ek/kök bölünmesidir
        fixed = _SPLIT_G_RE.sub(r"\1\2", fixed)

        def _merge_sh(m: re.Match[str]) -> str:
            left, right = m.group(1), m.group(2)
            low_l = turkish_lower(left)
            low_r = turkish_lower(right)
            if (
                low_r == "ş"
                or _SH_CONSONANT_RE.match(low_r)
                or len(left) == 1
                or (low_r in _SH_SHORT_SUFFIXES and low_l not in _PROTECTED_LEFT_BEFORE_SH)
            ):
                return f"{left}{right}"
            return m.group(0)

        fixed = _SPLIT_S_RE.sub(_merge_sh, fixed)

        def _merge_dotless_i(m: re.Match[str]) -> str:
            left, right = m.group(1), m.group(2)
            low_l = turkish_lower(left)
            low_r = turkish_lower(right)
            if low_r in _REAL_I_START_WORDS and low_l in _SAFE_LEFT_BEFORE_I:
                return m.group(0)
            return f"{left}{right}"

        fixed = _SPLIT_I_RE.sub(_merge_dotless_i, fixed)
        if fixed == prev:
            break
    return fixed


def is_trivial_self_gloss(norm_key: str, cleaned_meaning: str) -> bool:
    """Günümüz Türkçesiyle birebir veya tek harf farkla aynı kalan kendini tekrar eden maddeleri eler."""
    if not norm_key or len(norm_key) < 3:
        return False
    words = [normalize_ottoman_token(w) for w in _TOKEN_SPLIT_RE.findall(cleaned_meaning)]
    words = [w for w in words if w]
    if not words:
        return True
    if len(words) == 1:
        w0 = words[0]
        if w0 == norm_key or (len(norm_key) >= 4 and fuzz.ratio(norm_key, w0) >= 80.0):
            return True
    if len(words) <= 2:
        for w in words:
            if w == norm_key or (len(norm_key) >= 5 and fuzz.ratio(norm_key, w) >= 88.0):
                return True
    return False


def clean_meaning(meaning: str, max_len: int = 120) -> str:
    """Sözlük anlamını tek satıra sadeleştirir, PDF boşluk kırıklarını onarır ve gerekirse kısaltır."""
    collapsed = repair_pdf_split_spaces(_WS_RE.sub(" ", str(meaning)).strip())
    if len(collapsed) <= max_len:
        return collapsed
    cut = collapsed[: max_len - 3].rsplit(" ", 1)[0].rstrip(" ,;.")
    if not cut:
        cut = collapsed[: max_len - 3]
    return f"{cut}..."


class OsmanlicaSozlukRAG:
    """osmanlica_turkce_sozluk.json üzerinden tam ve rapidfuzz destekli bulanık sözlük erişimi."""

    def __init__(
        self,
        dict_path: Path | str = DEFAULT_DICT_PATH,
        fuzzy_threshold: int = 82,
        min_word_len: int = 4,
        max_entries: int = 5,
        enable_fuzzy: bool = True,
    ) -> None:
        self.dict_path = Path(dict_path)
        self.fuzzy_threshold = int(fuzzy_threshold)
        self.min_word_len = int(min_word_len)
        self.max_entries = int(max_entries)
        self.enable_fuzzy = bool(enable_fuzzy)

        self.exact_index: dict[str, tuple[str, str]] = {}
        self.multi_index: dict[str, tuple[str, str]] = {}
        self.fuzzy_keys_by_len: dict[int, list[str]] = {}
        self._del1_index: dict[str, list[str]] = {}
        self._fuzzy_by_first_len: dict[tuple[str, int], list[tuple[str, int]]] = {}
        self._fuzzy_cache: dict[str, tuple[str, float] | None] = {}

        # Doğrudan sözlük araması için filtresiz tam indeksler (RAG_SKIP_MODERN_WORDS etkilemez)
        self.full_entries: list[tuple[str, str, str]] = []
        self.full_exact_lower: dict[str, tuple[str, str]] = {}
        self.full_norm_index: dict[str, tuple[str, str]] = {}
        self.full_norm_keys: list[str] = []

        self._load_dictionary()

    def _load_dictionary(self) -> None:
        if not self.dict_path.is_file():
            raise FileNotFoundError(f"Sözlük dosyası bulunamadı: {self.dict_path}")

        raw_data = json.loads(self.dict_path.read_text(encoding="utf-8"))
        items: list[tuple[str, str]] = []
        if isinstance(raw_data, dict):
            items = [(str(k).strip(), str(v).strip()) for k, v in raw_data.items()]
        elif isinstance(raw_data, list):
            for row in raw_data:
                if isinstance(row, dict):
                    k = row.get("kelime") or row.get("word") or row.get("osmanlica")
                    v = row.get("anlam") or row.get("meaning") or row.get("turkce")
                    if k and v:
                        items.append((str(k).strip(), str(v).strip()))

        for orig_key, raw_meaning in items:
            if not orig_key or not raw_meaning:
                continue
            cleaned_mean = clean_meaning(raw_meaning)
            if not cleaned_mean:
                continue

            parts = [
                normalize_ottoman_token(tok)
                for tok in _TOKEN_SPLIT_RE.findall(orig_key.replace("-", " "))
            ]
            parts = [p for p in parts if p]
            if not parts:
                continue

            full_norm_k = " ".join(parts)
            self.full_entries.append((orig_key, full_norm_k, cleaned_mean))
            low_orig = turkish_lower(orig_key)
            if low_orig not in self.full_exact_lower:
                self.full_exact_lower[low_orig] = (orig_key, cleaned_mean)
            if full_norm_k not in self.full_norm_index:
                self.full_norm_index[full_norm_k] = (orig_key, cleaned_mean)

            if len(parts) == 1:
                norm_k = parts[0]
                if len(norm_k) < 2 or norm_k in TURKISH_STOPWORDS:
                    continue
                if norm_k in RAG_SKIP_MODERN_WORDS:
                    continue
                if is_trivial_self_gloss(norm_k, cleaned_mean):
                    continue
                if norm_k not in self.exact_index:
                    self.exact_index[norm_k] = (orig_key, cleaned_mean)
            else:
                # Tamlama ve çok kelimeli maddeler için normalize edilmiş öbek anahtarı
                phrase_key = " ".join(parts)
                if phrase_key not in self.multi_index:
                    self.multi_index[phrase_key] = (orig_key, cleaned_mean)

        self.full_norm_keys = list(self.full_norm_index.keys())
        min_fuzzy_len = max(self.min_word_len, 5)
        for key in self.exact_index:
            if len(key) >= self.min_word_len:
                self.fuzzy_keys_by_len.setdefault(len(key), []).append(key)
            if len(key) >= min_fuzzy_len and key not in TURKISH_STOPWORDS and key not in RAG_SKIP_MODERN_WORDS:
                self._fuzzy_by_first_len.setdefault((key[0], len(key)), []).append(
                    (key, _word_char_mask(key))
                )
                self._del1_index.setdefault(key, []).append(key)
                seen_del: set[str] = set()
                for i in range(len(key)):
                    deleted = key[:i] + key[i + 1 :]
                    if deleted not in seen_del:
                        seen_del.add(deleted)
                        self._del1_index.setdefault(deleted, []).append(key)

    def _extract_tokens(self, text: str) -> list[str]:
        """Metindeki kelimeleri ve tireli izafet parçalarını normalize edilmiş sırayla çıkarır."""
        tokens: list[str] = []
        for raw_tok in _TOKEN_SPLIT_RE.findall(text):
            # Kesme işareti varsa kök tarafı da ayrıca aday olarak değerlendir
            base_part = re.split(r"['\u2019]", raw_tok, maxsplit=1)[0]
            norm_base = normalize_ottoman_token(base_part)
            norm_full = normalize_ottoman_token(raw_tok)
            if norm_base:
                tokens.append(norm_base)
            if norm_full and norm_full != norm_base:
                tokens.append(norm_full)
        return tokens

    def _fuzzy_match(self, candidate: str) -> tuple[str, float] | None:
        """
        Saf Python standart kütüphanesiyle SymSpell 1-silme indeksi + (ilk_harf, uzunluk)
        bitmask kovası üzerinde sıkı eşikli Damerau-Levenshtein yedek eşleştirmesi.
        """
        min_fuzzy_len = max(self.min_word_len, 5)
        clen = len(candidate)
        if clen < min_fuzzy_len or candidate in TURKISH_STOPWORDS or candidate in RAG_SKIP_MODERN_WORDS:
            return None
        if candidate in self._fuzzy_cache:
            return self._fuzzy_cache[candidate]

        min_sim_d1 = max(0.82, self.fuzzy_threshold / 100.0)
        min_sim_d2 = max(0.80, (self.fuzzy_threshold - 2) / 100.0)

        # 1) Mesafe 1 (SymSpell 1-silme komşuluğu, O(L))
        seen_keys: set[str] = set()
        d1_pool: list[str] = []
        for key in self._del1_index.get(candidate, ()):
            if key not in seen_keys:
                seen_keys.add(key)
                d1_pool.append(key)
        for i in range(clen):
            deleted = candidate[:i] + candidate[i + 1 :]
            for key in self._del1_index.get(deleted, ()):
                if key not in seen_keys:
                    seen_keys.add(key)
                    d1_pool.append(key)

        best_d1: tuple[str, float, tuple[float, int, int]] | None = None
        for key in d1_pool:
            if key == candidate or key in RAG_SKIP_MODERN_WORDS:
                continue
            # Modern isim -> Osmanlıca '-î' nisbet eki yanlış eşleşmesini (ör. insan->insânî) engelle
            if key.endswith("i") and key[:-1] == candidate:
                continue
            klen = len(key)
            max_len = max(clen, klen)
            if key[0] != candidate[0]:
                if max_len <= 6:
                    continue
                fpair = (key[0], candidate[0]) if key[0] <= candidate[0] else (candidate[0], key[0])
                if fpair not in _OTTOMAN_CONFUSABLE_PAIRS:
                    continue
            if damerau_levenshtein_distance(candidate, key, 1) != 1:
                continue
            sim = 1.0 - (1.0 / max_len)
            if max_len == 5:
                # 5 harf vs 5 harf: yalnızca son harf ötümsüzleşme/ötümlüleşme (ör. bitap->bitab)
                if candidate[:-1] != key[:-1]:
                    continue
                epair = (
                    (candidate[-1], key[-1])
                    if candidate[-1] <= key[-1]
                    else (key[-1], candidate[-1])
                )
                if epair not in _FINAL_DEVOICE_PAIRS:
                    continue
            elif clen <= 6:
                if sim < min_sim_d1 or not _is_plausible_single_edit(candidate, key):
                    continue
            else:
                if sim < min_sim_d1:
                    continue

            rank = (sim, 1 if key[0] == candidate[0] else 0, klen)
            if best_d1 is None or rank > best_d1[2]:
                best_d1 = (key, round(sim * 100.0, 2), rank)

        if best_d1 is not None:
            res = (best_d1[0], best_d1[1])
            self._fuzzy_cache[candidate] = res
            return res

        # 2) Mesafe 2 (yalnızca 7+ karakterli gövdeler ve birebir aynı ilk harf)
        if clen >= 7:
            cmask = _word_char_mask(candidate)
            best_d2: tuple[str, float, tuple[float, int]] | None = None
            for tlen in range(max(7, clen - 2), clen + 3):
                max_len = max(clen, tlen)
                sim = 1.0 - (2.0 / max_len)
                if sim < min_sim_d2:
                    continue
                for key, kmask in self._fuzzy_by_first_len.get((candidate[0], tlen), ()):
                    if (cmask ^ kmask).bit_count() > 4:
                        continue
                    if key.endswith("i") and key[:-1] == candidate:
                        continue
                    if damerau_levenshtein_distance(candidate, key, 2) != 2:
                        continue
                    rank2 = (sim, tlen)
                    if best_d2 is None or rank2 > best_d2[2]:
                        best_d2 = (key, round(sim * 100.0, 2), rank2)
            if best_d2 is not None:
                res = (best_d2[0], best_d2[1])
                self._fuzzy_cache[candidate] = res
                return res

        self._fuzzy_cache[candidate] = None
        return None

    def _fuzzy_match_token(self, tok: str) -> tuple[str, float, str] | None:
        """Önce tam token, sonra tek-adımlı güvenli çok-harfli çekim eki soyarak fuzzy eşleştirir."""
        min_fuzzy_len = max(self.min_word_len, 5)
        if len(tok) < min_fuzzy_len or tok in TURKISH_STOPWORDS or tok in RAG_SKIP_MODERN_WORDS:
            return None

        direct = self._fuzzy_match(tok)
        if direct is not None:
            return direct[0], direct[1], tok

        best: tuple[str, float, str, tuple[float, int]] | None = None
        for suf in _FUZZY_SUFFIXES:
            if not tok.endswith(suf):
                continue
            stem = tok[: -len(suf)]
            if len(stem) < min_fuzzy_len or stem in TURKISH_STOPWORDS or stem in RAG_SKIP_MODERN_WORDS:
                continue
            if len(stem) == 5 and len(suf) < 3:
                continue
            hit = self._fuzzy_match(stem)
            if hit is not None:
                rank = (hit[1], len(stem))
                if best is None or rank > best[3]:
                    best = (hit[0], hit[1], stem, rank)
        if best is None:
            return None
        return best[0], best[1], best[2]

    def retrieve(
        self,
        text: str,
        max_entries: int | None = None,
        enable_fuzzy: bool | None = None,
    ) -> list[dict[str, Any]]:
        """Çeviri RAG bağlamı için modern kelimeleri dışlayarak en alakalı Osmanlıca maddeleri getirir."""
        clean_text = (text or "").strip()
        if not clean_text:
            return []

        cap = self.max_entries if max_entries is None else max(1, int(max_entries))
        use_fuzzy = self.enable_fuzzy if enable_fuzzy is None else bool(enable_fuzzy)
        tokens = self._extract_tokens(clean_text)
        if not tokens:
            return []

        results_by_norm: dict[str, dict[str, Any]] = {}
        order_counter = 0

        # 1) Çok kelimeli tamlama / öbek tam eşleşmeleri (2-4 token penceresi)
        n_tok = len(tokens)
        for win in (4, 3, 2):
            if n_tok < win:
                continue
            for i in range(n_tok - win + 1):
                phrase = " ".join(tokens[i : i + win])
                if phrase in self.multi_index:
                    orig_k, meaning = self.multi_index[phrase]
                    if phrase not in results_by_norm:
                        results_by_norm[phrase] = {
                            "norm_key": phrase,
                            "word": orig_k,
                            "meaning": meaning,
                            "match_type": "exact",
                            "score": 100.0,
                            "order": order_counter,
                        }
                        order_counter += 1

        # 2) Tek kelimede önce tam/ek-soyulmuş eşleşme, yoksa sıkı eşikli fuzzy yedek katmanı
        for tok in tokens:
            if len(tok) < 3 or tok in TURKISH_STOPWORDS or tok in RAG_SKIP_MODERN_WORDS:
                continue

            stems = generate_stem_candidates(tok, min_stem_len=self.min_word_len)
            exact_hit: str | None = None
            skip_fuzzy_modern = False
            for cand in stems:
                if cand in TURKISH_STOPWORDS or cand in RAG_SKIP_MODERN_WORDS:
                    skip_fuzzy_modern = True
                    continue
                if cand in self.exact_index:
                    exact_hit = cand
                    break

            if exact_hit is not None:
                orig_k, meaning = self.exact_index[exact_hit]
                existing = results_by_norm.get(exact_hit)
                if existing is None or existing["match_type"] != "exact":
                    results_by_norm[exact_hit] = {
                        "norm_key": exact_hit,
                        "word": orig_k,
                        "meaning": meaning,
                        "match_type": "exact",
                        "score": 100.0,
                        "order": order_counter if existing is None else existing["order"],
                    }
                    if existing is None:
                        order_counter += 1
                continue

            if not use_fuzzy or skip_fuzzy_modern:
                continue

            best_fuzzy = self._fuzzy_match_token(tok)
            if best_fuzzy is not None:
                matched_key, score, _matched_stem = best_fuzzy
                orig_k, meaning = self.exact_index[matched_key]
                existing = results_by_norm.get(matched_key)
                if existing is None or (existing["match_type"] == "fuzzy" and score > existing["score"]):
                    results_by_norm[matched_key] = {
                        "norm_key": matched_key,
                        "word": orig_k,
                        "meaning": meaning,
                        "match_type": "fuzzy",
                        "score": round(score, 2),
                        "source_token": tok,
                        "order": order_counter if existing is None else existing["order"],
                    }
                    if existing is None:
                        order_counter += 1

        ranked = sorted(
            results_by_norm.values(),
            key=lambda r: (
                0 if r["match_type"] == "exact" else 1,
                -float(r["score"]),
                -len(str(r["norm_key"])),
                int(r["order"]),
            ),
        )
        return ranked[:cap]

    @staticmethod
    def format_entries(hits: list[dict[str, Any]]) -> str:
        """Önceden çıkarılmış RAG kayıtlarını 'Referans Sözlük:' bloğuna biçimlendirir."""
        if not hits:
            return ""
        lines = ["Referans Sözlük:"]
        for item in hits:
            lines.append(f"- {item['word']}: {item['meaning']}")
        return "\n".join(lines)

    def format_reference_block(
        self,
        text: str,
        max_entries: int | None = None,
        enable_fuzzy: bool | None = None,
    ) -> str:
        """Eşleşen maddeleri standart 'Referans Sözlük:' bloğu olarak döndürür; eşleşme yoksa '' verir."""
        return self.format_entries(
            self.retrieve(text, max_entries=max_entries, enable_fuzzy=enable_fuzzy)
        )

    format_rag_context = format_reference_block

    def lookup(self, word: str) -> dict[str, Any] | None:
        """
        Doğrudan deterministik sözlük araması (RAG_SKIP_MODERN_WORDS filtresinden ETKİLENMEZ).
        Arama sırası: (1) tam eşleşme, (2) şapka/diyakritik normalize, (3) Türkçe ek soyma / gövde.
        """
        clean_q = (word or "").strip()
        if not clean_q:
            return None

        low_q = turkish_lower(clean_q)
        if low_q in self.full_exact_lower:
            orig_k, meaning = self.full_exact_lower[low_q]
            return {"word": orig_k, "meaning": meaning, "match_type": "exact"}

        parts = [
            normalize_ottoman_token(tok)
            for tok in _TOKEN_SPLIT_RE.findall(clean_q.replace("-", " "))
        ]
        parts = [p for p in parts if p]
        if not parts:
            return None

        norm_q = " ".join(parts)
        if norm_q in self.full_norm_index:
            orig_k, meaning = self.full_norm_index[norm_q]
            return {"word": orig_k, "meaning": meaning, "match_type": "normalized"}

        if len(parts) == 1:
            for cand in generate_stem_candidates(parts[0], min_stem_len=3)[1:]:
                if cand in self.full_norm_index:
                    orig_k, meaning = self.full_norm_index[cand]
                    return {"word": orig_k, "meaning": meaning, "match_type": "stem"}

        return None

    def search_dictionary(self, query: str, limit: int = 5) -> dict[str, Any]:
        """
        Arayüzün sözlük sekmesi için deterministik, LLM'siz sözlük araması.
        Sıra: (1) tam, (2) diyakritik normalize, (3) ek soyma/gövde, (4) yakın önek/alt-dize + öneriler.
        """
        clean_q = (query or "").strip()
        cap = max(1, int(limit))
        if not clean_q:
            return {
                "query": clean_q,
                "found": False,
                "exact_match": None,
                "matched_word": None,
                "match_type": None,
                "matches": [],
                "suggestions": [],
            }

        primary = self.lookup(clean_q)
        primary_word = primary["word"] if primary else None

        norm_parts = [
            normalize_ottoman_token(tok)
            for tok in _TOKEN_SPLIT_RE.findall(clean_q.replace("-", " "))
        ]
        norm_q = " ".join(p for p in norm_parts if p)
        low_q = turkish_lower(clean_q)

        prefix_matches: list[dict[str, str]] = []
        key_sub_matches: list[dict[str, str]] = []
        meaning_sub_matches: list[dict[str, str]] = []
        seen_words: set[str] = {primary_word} if primary_word else set()

        for orig_k, norm_k, meaning in self.full_entries:
            if orig_k in seen_words:
                continue
            low_k = turkish_lower(orig_k)
            low_m = turkish_lower(meaning)
            if (norm_q and norm_k.startswith(norm_q)) or low_k.startswith(low_q):
                prefix_matches.append({"word": orig_k, "meaning": meaning})
                seen_words.add(orig_k)
            elif (norm_q and norm_q in norm_k) or low_q in low_k:
                key_sub_matches.append({"word": orig_k, "meaning": meaning})
                seen_words.add(orig_k)
            elif len(low_q) >= 3 and low_q in low_m and len(meaning_sub_matches) < cap:
                meaning_sub_matches.append({"word": orig_k, "meaning": meaning})
                seen_words.add(orig_k)

        related = (prefix_matches + key_sub_matches + meaning_sub_matches)[:cap]

        suggestions: list[dict[str, str]] = []
        if primary is None:
            sug_seen: set[str] = set()
            for item in (prefix_matches + key_sub_matches)[:cap]:
                if item["word"] not in sug_seen:
                    suggestions.append(item)
                    sug_seen.add(item["word"])
            if len(suggestions) < cap and norm_q and len(norm_q) >= 3:
                fuzzy_hits = process.extract(
                    norm_q,
                    self.full_norm_keys,
                    scorer=fuzz.ratio,
                    score_cutoff=70,
                    limit=cap * 2,
                )
                for matched_norm, _score, _idx in fuzzy_hits:
                    orig_k, meaning = self.full_norm_index[str(matched_norm)]
                    if orig_k not in sug_seen:
                        suggestions.append({"word": orig_k, "meaning": meaning})
                        sug_seen.add(orig_k)
                        if len(suggestions) >= cap:
                            break

        return {
            "query": clean_q,
            "found": primary is not None,
            "exact_match": primary["meaning"] if primary else None,
            "matched_word": primary_word,
            "match_type": primary["match_type"] if primary else None,
            "matches": related,
            "suggestions": suggestions[:cap],
        }


def build_user_prompt(ottoman_text: str, reference_block: str = "") -> str:
    """Referans sözlük bloğu varsa üste ekleyerek standart kullanıcı istemini oluşturur."""
    clean_text = ottoman_text.strip()
    clean_ref = reference_block.strip()
    if clean_ref:
        return f"{clean_ref}\n\nLatin Osmanlıca Metin: {clean_text}"
    return f"Latin Osmanlıca Metin: {clean_text}"
