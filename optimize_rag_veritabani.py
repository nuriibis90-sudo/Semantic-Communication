# ============================================================
# SEMCOM RAG VERİTABANI OPTİMİZASYONU (SIFIR HALÜSİNASYON)
# Sel ve bağımsız Trafik Kazası kavramları kaldırıldı.
# Gerçek veri kümesi: ENKAZ (DEPREM), YANGIN, TIBBİ (YARALI/AFETZEDE), SAĞLAM
# ============================================================

import sys
import json
import time
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import torch
import faiss
import numpy as np
from transformers import CLIPProcessor, CLIPModel

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"🚀 [OPTIMIZASYON] Donanım: {device.upper()}")

# ── 1. Arındırılmış & Optimize Edilmiş Temel Afet Kavram Uzayı ────────
AFET_KAVRAM_UZAYI_OPTIMIZE = [
    # ── ENKAZ & DEPREM ──────────────────────────────────────────
    {
        "kod": "KRITIK_KAZAZEDE",
        "prompt": "trapped person survivor or injured victim under concrete earthquake rubble debris void space",
        "tr_baslik": "ENKAZ ALTINDA CANLI KAZAZEDE",
        "en_rapor": "CRITICAL: Trapped human survivor detected under concrete rubble void space.",
        "mudahale": "ACİL (Kod Kırmızı) — Hidrolik kesici, medikal ekip ve AKUT yönlendirilmeli.",
        "renk": "#ef4444", "kategori": "ENKAZ",
    },
    {
        "kod": "ARAMA_KURTARMA",
        "prompt": "search and rescue team operating on collapsed building rubble debris field emergency personnel",
        "tr_baslik": "AKTİF ARAMA-KURTARMA OPERASYONU",
        "en_rapor": "ACTIVE OPS: Search and rescue personnel operating on structural debris field.",
        "mudahale": "YÜKSEK (Kod Turuncu) — Lojistik destek ve iş makinesi koordinasyonu.",
        "renk": "#f97316", "kategori": "ENKAZ",
    },
    {
        "kod": "TAM_YIKIM_PANCAKE",
        "prompt": "heavily destroyed collapsed multi-story concrete building pancake collapse rubble pile destruction",
        "tr_baslik": "AĞIR YIKIM / KATMANLI ÇÖKME (PANCAKE)",
        "en_rapor": "SEVERE DAMAGE: Total structural collapse with heavy concrete slab accumulation.",
        "mudahale": "YÜKSEK (Kod Kırmızı) — Sismik/akustik dinleme ve ağır kurtarma.",
        "renk": "#ef4444", "kategori": "ENKAZ",
    },
    {
        "kod": "KISMI_HASAR_SOKAK",
        "prompt": "partially damaged building facade cracked walls crushed vehicles under rubble blocking street",
        "tr_baslik": "KISMİ YAPISAL HASAR VE ENKAZLA KAPANMIŞ SOKAK",
        "en_rapor": "MODERATE DAMAGE: Partially collapsed structure and debris obstructing street access.",
        "mudahale": "ORTA (Kod Sarı) — Yol açma çalışması ve bina güvenlik şeridi.",
        "renk": "#eab308", "kategori": "ENKAZ",
    },
    {
        "kod": "KUSBAKISI_YIKIM",
        "prompt": "aerial drone view of destroyed earthquake buildings and rubble widespread urban disaster sector",
        "tr_baslik": "KUŞBAKIŞI GENİŞ ÇAPLI AFET ALANI",
        "en_rapor": "AERIAL ASSESSMENT: Widespread multi-building structural damage across sector.",
        "mudahale": "STRATEJİK (Kod Kırmızı) — Çoklu ekip sevkiyatı ve bölgesel yönetim.",
        "renk": "#ef4444", "kategori": "ENKAZ",
    },
    # ── YANGIN ──────────────────────────────────────────────────
    {
        "kod": "BINA_YANGINI",
        "prompt": "building structural fire heavy black smoke and flames coming from structure urban fire emergency",
        "tr_baslik": "BİNA YANGINI / KENTSEL İTFAİYE ACİL",
        "en_rapor": "FIRE CRITICAL: Active structural fire with heavy smoke and flame development.",
        "mudahale": "ACİL (Kod Kırmızı) — İtfaiye, arama ve tahliye ekibi yönlendirilmeli.",
        "renk": "#ea580c", "kategori": "YANGIN",
    },
    {
        "kod": "ORMAN_YANGINI",
        "prompt": "wildfire forest fire burning trees and brush spreading vegetation fire in rural area",
        "tr_baslik": "ORMAN / KIRMIZI KUŞAK YANGINI",
        "en_rapor": "WILDFIRE CRITICAL: Rapidly spreading vegetation wildfire. Evacuation assessment required.",
        "mudahale": "STRATEJİK (Kod Kırmızı) — Hava söndürme desteği ve kırsal tahliye koordinasyonu.",
        "renk": "#c2410c", "kategori": "YANGIN",
    },
    # ── TIBBİ ACİL VE YARALI ─────────────────────────────────────
    {
        "kod": "AGIR_TIBBI_ACIL",
        "prompt": "severe medical emergency bleeding injured person on ground or stretcher needing urgent ambulance help",
        "tr_baslik": "AĞIR TIBBİ ACİL — KRİTİK YARALANMA",
        "en_rapor": "MEDICAL CRITICAL: Severely injured person requiring immediate ambulance and trauma team.",
        "mudahale": "ACİL (Kod Kırmızı) — Ambulans, acil cerrahi ekip ve travma ünitesi gönderilmeli.",
        "renk": "#dc2626", "kategori": "TIBBI",
    },
    {
        "kod": "AMPÜTASYON_KANAMA",
        "prompt": "amputation severed limb heavy uncontrolled bleeding trauma wound emergency survivor",
        "tr_baslik": "AMPÜTASYON / KONTROLSÜZ KANAMA",
        "en_rapor": "TRAUMA CRITICAL: Severe hemorrhage or traumatic limb injury. Immediate surgical response.",
        "mudahale": "ACİL (Kod Kırmızı) — Turnike, kan ürünleri ve acil cerrahi ekip. Hayati tehlike.",
        "renk": "#b91c1c", "kategori": "TIBBI",
    },
    {
        "kod": "AFETZEDE_TAHLIYE",
        "prompt": "earthquake survivor victim evacuation paramedic first aid assistance injured civilian",
        "tr_baslik": "KAZAZEDE İLK YARDIM VE TAHLİYE",
        "en_rapor": "MEDICAL URGENT: Disaster victim evacuation and field medical triage in progress.",
        "mudahale": "YÜKSEK (Kod Turuncu) — Sahra hastanesi, UMKE ve nakil koordinasyonu.",
        "renk": "#f97316", "kategori": "TIBBI",
    },
    # ── GÜVENLİ VE NORMAL ───────────────────────────────────────
    {
        "kod": "SAGLAM_GUVENLI",
        "prompt": "intact undamaged modern residential building and clear open asphalt paved street no rubble no danger",
        "tr_baslik": "HASARSIZ YAPI / GÜVENLİ VE AÇIK BÖLGE",
        "en_rapor": "NORMAL: Structure is intact and transportation artery is clear. No emergency detected.",
        "mudahale": "DÜŞÜK (Kod Yeşil) — Müdahale gerekmiyor, ulaşım koridoru açık.",
        "renk": "#22c55e", "kategori": "GUVENLI",
    },
]

# ── 2. CLIP Modelini Yükle ────────────────────────────────────
print("⏳ CLIP modeli yükleniyor...")
clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device).eval()
clip_proc  = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

# Metin Vektörleştirme
prompts = [k["prompt"] for k in AFET_KAVRAM_UZAYI_OPTIMIZE]
inputs = clip_proc(text=[p[:77] for p in prompts], return_tensors="pt", padding=True, truncation=True).to(device)
with torch.no_grad():
    text_out = clip_model.text_model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"])
    pooled = text_out.pooler_output if hasattr(text_out, "pooler_output") else text_out[1]
    feat = clip_model.text_projection(pooled)
kavram_vektorleri = feat.detach().cpu().numpy().astype("float32")
kavram_vektorleri = kavram_vektorleri / np.maximum(np.linalg.norm(kavram_vektorleri, axis=1, keepdims=True), 1e-10)

# ── 3. Mevcut 4693 Görsel Vektörünü Hafızadan Oku ──────────────
RAG_DIR   = Path("./rag_veritabani")
INDEX_YOL = RAG_DIR / "afet_454_faiss.index"
META_YOL  = RAG_DIR / "afet_454_metadata.json"
NPY_YOL   = RAG_DIR / "afet_454_vektorler.npy"

eski_vektorler = np.load(str(NPY_YOL))
with open(META_YOL, "r", encoding="utf-8") as f:
    eski_metadata = json.load(f)

# Eski kavram çapalarını çıkar, sadece gerçek görsel vektörlerini al
gercek_vektorler = eski_vektorler[14:]  # 4693 adet
gercek_meta = [m for m in eski_metadata if m.get("kaynak_tipi") == "GERCEK_GORSEL"]

assert len(gercek_vektorler) == len(gercek_meta), "Vektör ve metadata sayısı eşleşmiyor!"
print(f"📊 Mevcut {len(gercek_vektorler)} görsel vektörü hafızaya alındı.")

# ── 4. Yeniden Etiketleme (Sıfır Halüsinasyon Matrisi) ─────────
# Matris çarpımı ile 4693 görseli 11 arındırılmış kavrama yeniden ata
benzerlik_matrisi = np.matmul(gercek_vektorler, kavram_vektorleri.T)
en_iyi_indeksler  = np.argmax(benzerlik_matrisi, axis=1)
en_iyi_skorlar    = np.max(benzerlik_matrisi, axis=1)

yeni_metadata = []
yeni_vektorler = []

# A) Yeni 11 Temel Kavram Çapasını Ekle
for i, item in enumerate(AFET_KAVRAM_UZAYI_OPTIMIZE):
    v = kavram_vektorleri[i : i + 1]
    yeni_vektorler.append(v)
    yeni_metadata.append({
        "rag_id": f"RAG-KAVRAM-{i+1:02d}",
        "kaynak_tipi": "KAVRAM_ANCHOR",
        "dosya_adi": "kavramsal_referans",
        **item,
    })

# B) 4693 Gerçek Görseli Güncellenmiş Etiketlerle Ekle
for j, eski_m in enumerate(gercek_meta):
    k_idx  = int(en_iyi_indeksler[j])
    k_skor = float(en_iyi_skorlar[j])
    kavram = AFET_KAVRAM_UZAYI_OPTIMIZE[k_idx]
    sira_no = len(yeni_metadata) + 1

    guncel_kayit = dict(eski_m)
    guncel_kayit.update({
        "rag_id":        f"RAG-IMG-{sira_no:04d}",
        "kod":           kavram["kod"],
        "prompt":        kavram["prompt"],
        "tr_baslik":     kavram["tr_baslik"],
        "en_rapor":      kavram["en_rapor"],
        "mudahale":      kavram["mudahale"],
        "renk":          kavram["renk"],
        "kategori":      kavram["kategori"],
        "otomatik_skor": round(k_skor, 4),
    })
    yeni_metadata.append(guncel_kayit)

yeni_vektorler.append(gercek_vektorler)
tum_vektorler_np = np.vstack(yeni_vektorler).astype("float32")
faiss.normalize_L2(tum_vektorler_np)

# ── 5. FAISS İndeksini Oluştur ve Diske Yaz ───────────────────
faiss_dim = 512
yeni_index = faiss.IndexFlatIP(faiss_dim)
yeni_index.add(tum_vektorler_np)

faiss.write_index(yeni_index, str(INDEX_YOL))
np.save(str(NPY_YOL), tum_vektorler_np)
with open(META_YOL, "w", encoding="utf-8") as f:
    json.dump(yeni_metadata, f, ensure_ascii=False, indent=2)

print("\n" + "="*60)
print(f"🎉 OPTİMİZASYON TAMAMLANDI!")
print(f"📦 Toplam Kayıt: {yeni_index.ntotal} (11 Kavram Çapası + {len(gercek_meta)} Gerçek Görsel)")
print("="*60)

from collections import Counter
dagilim = Counter(k["kategori"] for k in yeni_metadata)
print("\n📊 GÜNCEL KATEGORİ DAĞILIMI (Sel ve Trafik Filtrelendi):")
for kat, adet in dagilim.items():
    print(f"   • {kat:<12}: {adet} kayıt")
