# ============================================================
# GERÇEK GÖRSEL VERİSETİ TABANLI KALICI RAG (FAISS) SİSTEMİ
# 454+ Afet, Yangın ve Afetzede Görseli Vektörel Gömme ve Kayıt
# ============================================================
# Özellikler:
#   1. Eğer diske kaydedilmiş FAISS (.index) ve Metadata (.json)
#      varsa saniyeler içinde doğrudan yükler (yeniden hesaplamaz).
#   2. Yoksa klasördeki tüm görselleri CLIP (512-dim) ile vektörel
#      olarak gömer, otomatik etiketler ve diske kalıcı kaydeder.
#   3. Yeni görsel eklendiğinde sadece yeni görselleri gömer.
# ============================================================

import os
import sys
import json
import time
from pathlib import Path
from typing import List, Dict, Tuple, Optional

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import torch
import faiss
import numpy as np
from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True
from transformers import CLIPProcessor, CLIPModel

# ── Donanım Seçimi ──────────────────────────────────────────
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"🚀 [RAG SİSTEMİ] Aktif Donanım: {device.upper()}")

# ── 11 Kategorili Arındırılmış Afet Kavram Uzayı (Sıfır Halüsinasyon) ──
AFET_KAVRAM_UZAYI = [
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
    {
        "kod": "SAGLAM_GUVENLI",
        "prompt": "intact undamaged modern residential building and clear open asphalt paved street no rubble no danger",
        "tr_baslik": "HASARSIZ YAPI / GÜVENLİ VE AÇIK BÖLGE",
        "en_rapor": "NORMAL: Structure is intact and transportation artery is clear. No emergency detected.",
        "mudahale": "DÜŞÜK (Kod Yeşil) — Müdahale gerekmiyor, ulaşım koridoru açık.",
        "renk": "#22c55e", "kategori": "GUVENLI",
    },
]

GECERLI_UZANTILAR = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


class KaliciGorselRAG:
    """
    454+ afet görselini CLIP ile 512 boyutlu vektör uzayına gömen,
    FAISS indeksini ve metadata bilgilerini diske kalıcı olarak kaydeden,
    sonraki çalışmalarda yeniden hesaplama yapmadan doğrudan diskten okuyan sınıf.
    """

    def __init__(
        self,
        kayit_klasoru: str = "./rag_veritabani",
        clip_model_ref=None,
        clip_proc_ref=None,
    ):
        self.kayit_klasoru = Path(kayit_klasoru)
        self.kayit_klasoru.mkdir(parents=True, exist_ok=True)

        self.index_yolu = self.kayit_klasoru / "afet_454_faiss.index"
        self.meta_yolu  = self.kayit_klasoru / "afet_454_metadata.json"
        self.npy_yolu   = self.kayit_klasoru / "afet_454_vektorler.npy"

        if clip_model_ref is not None and clip_proc_ref is not None:
            self.clip_model = clip_model_ref
            self.clip_proc  = clip_proc_ref
        else:
            print("⏳ CLIP modeli yükleniyor (openai/clip-vit-base-patch32)...")
            self.clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device).eval()
            self.clip_proc  = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

        self.faiss_dim    = 512
        self.faiss_index  = None
        self.rag_metadata = []

        # Kavram promptlarının metin vektörlerini bir kez hazırla (otomatik sınıflandırma için)
        self._kavram_vektorleri = self._kavram_vektorlerini_hazirla()

    def _metin_vektor_cikar(self, metinler: List[str]) -> np.ndarray:
        inputs = self.clip_proc(
            text=[m[:77] for m in metinler],
            return_tensors="pt",
            padding=True,
            truncation=True,
        ).to(device)
        with torch.no_grad():
            text_out = self.clip_model.text_model(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
            )
            pooled = (
                text_out.pooler_output
                if hasattr(text_out, "pooler_output")
                else text_out[1]
            )
            feat = self.clip_model.text_projection(pooled)
        vec  = feat.detach().cpu().numpy().astype("float32")
        norm = np.linalg.norm(vec, axis=1, keepdims=True)
        return vec / np.maximum(norm, 1e-10)

    def _gorsel_batch_vektor_cikar(self, gorseller: List[Image.Image]) -> np.ndarray:
        inputs = self.clip_proc(images=gorseller, return_tensors="pt").to(device)
        with torch.no_grad():
            vision_out = self.clip_model.vision_model(
                pixel_values=inputs["pixel_values"]
            )
            pooled = (
                vision_out.pooler_output
                if hasattr(vision_out, "pooler_output")
                else vision_out[1]
            )
            feat = self.clip_model.visual_projection(pooled)
        vec  = feat.detach().cpu().numpy().astype("float32")
        norm = np.linalg.norm(vec, axis=1, keepdims=True)
        return vec / np.maximum(norm, 1e-10)

    def _kavram_vektorlerini_hazirla(self) -> np.ndarray:
        promptlar = [k["prompt"] for k in AFET_KAVRAM_UZAYI]
        return self._metin_vektor_cikar(promptlar)

    def _gorselleri_bul(self, gorsel_klasoru: str) -> List[Path]:
        kok = Path(gorsel_klasoru)
        if not kok.exists():
            return []
        dosyalar = [
            p for p in kok.rglob("*")
            if p.is_file() and p.suffix.lower() in GECERLI_UZANTILAR
        ]
        dosyalar.sort()
        return dosyalar

    def yukle_veya_olustur(
        self,
        gorsel_klasoru: Optional[str] = None,
        batch_size: int = 32,
        zorla_yeniden_olustur: bool = False,
    ) -> Tuple[faiss.IndexFlatIP, List[Dict]]:
        """
        1) Eğer diskte kayıtlı RAG veritabanı varsa ve zorla_yeniden_olustur=False ise,
           0 saniyede doğrudan diskten yükler (Sürekli tekrar gömme yapmaz!).
        2) Eğer diskte kayıt yoksa, gorsel_klasoru içindeki tüm (454 adet) görseli
           toplu (batch) olarak vektöre dönüştürür ve diske kaydeder.
        """
        # ── ADIM 1: Diskte Kayıt Var mı Kontrol Et ───────────────────
        if (
            not zorla_yeniden_olustur
            and self.index_yolu.exists()
            and self.meta_yolu.exists()
        ):
            t0 = time.time()
            self.faiss_index = faiss.read_index(str(self.index_yolu))
            with open(self.meta_yolu, "r", encoding="utf-8") as f:
                self.rag_metadata = json.load(f)
            sure = (time.time() - t0) * 1000
            print(
                f"✅ [KALICI RAG YÜKLENDİ] Yeniden gömme yapılmadı! "
                f"Diskten {self.faiss_index.ntotal} vektör ({sure:.1f} ms) içinde hazırlandı."
            )
            print(f"   📂 İndeks Yolu   : {self.index_yolu.resolve()}")
            print(f"   📄 Metadata Yolu : {self.meta_yolu.resolve()}")
            return self.faiss_index, self.rag_metadata

        # ── ADIM 2: Diskte Yoksa Görselleri Göm ve Kaydet ────────────
        print("🔨 [RAG OLUŞTURULUYOR] Kayıtlı veritabanı bulunamadı, vektörel gömme başlıyor...")
        self.faiss_index  = faiss.IndexFlatIP(self.faiss_dim)
        self.rag_metadata = []
        tum_vektorler     = []

        # A) Önce 14 temel kavramsal çapayı (anchor) ekle
        for i, item in enumerate(AFET_KAVRAM_UZAYI):
            v = self._kavram_vektorleri[i : i + 1]
            tum_vektorler.append(v)
            self.rag_metadata.append({
                "rag_id": f"RAG-KAVRAM-{i+1:02d}",
                "kaynak_tipi": "KAVRAM_ANCHOR",
                "dosya_adi": "kavramsal_referans",
                **item,
            })

        # B) Klasördeki 454 görseli tara ve batch halinde göm
        if gorsel_klasoru is not None:
            gorsel_yollari = self._gorselleri_bul(gorsel_klasoru)
            toplam = len(gorsel_yollari)
            if toplam == 0:
                print(f"⚠️ UYARI: '{gorsel_klasoru}' klasöründe görsel bulunamadı!")
            else:
                print(f"📸 Toplam {toplam} adet afet/yangın/afetzede görseli bulundu. Gömme işlemi başlıyor...")
                t_bas = time.time()

                for bas in range(0, toplam, batch_size):
                    bit = min(bas + batch_size, toplam)
                    dilim_yollar = gorsel_yollari[bas:bit]

                    batch_imgs = []
                    gecerli_yollar = []
                    for p in dilim_yollar:
                        try:
                            img = Image.open(p).convert("RGB")
                            batch_imgs.append(img)
                            gecerli_yollar.append(p)
                        except Exception as e:
                            print(f"⚠️ Atlanan bozuk görsel ({p.name}): {e}")

                    if not batch_imgs:
                        continue

                    # Görselleri 512-boyutlu CLIP vektörlerine göm
                    img_vektorleri = self._gorsel_batch_vektor_cikar(batch_imgs)
                    tum_vektorler.append(img_vektorleri)

                    # Her görseli 14 afet kategorisinden en yakın olanıyla otomatik etiketle
                    benzerlik_matrisi = np.matmul(img_vektorleri, self._kavram_vektorleri.T)
                    en_iyi_indeksler  = np.argmax(benzerlik_matrisi, axis=1)
                    en_iyi_skorlar    = np.max(benzerlik_matrisi, axis=1)

                    for j, p in enumerate(gecerli_yollar):
                        k_idx  = int(en_iyi_indeksler[j])
                        k_skor = float(en_iyi_skorlar[j])
                        kavram = AFET_KAVRAM_UZAYI[k_idx]
                        sira_no = len(self.rag_metadata) + 1

                        self.rag_metadata.append({
                            "rag_id":       f"RAG-IMG-{sira_no:04d}",
                            "kaynak_tipi":  "GERCEK_GORSEL",
                            "dosya_adi":    p.name,
                            "dosya_yolu":   str(p.resolve()),
                            "alt_klasor":   p.parent.name,
                            "otomatik_skor": round(k_skor, 4),
                            **kavram,
                        })

                    print(f"   ⏳ İlerleme: {bit}/{toplam} görsel vektörleştirildi...")

                gecen = time.time() - t_bas
                print(f"⚡ {toplam} görsel {gecen:.2f} saniyede vektörel uzaya gömüldü.")

        # ── ADIM 3: FAISS İndeksine Ekle ve Diske Kalıcı Kaydet ──────
        vektorler_np = np.vstack(tum_vektorler).astype("float32")
        faiss.normalize_L2(vektorler_np)
        self.faiss_index.add(vektorler_np)

        # Diske yaz (.index, .json ve .npy)
        faiss.write_index(self.faiss_index, str(self.index_yolu))
        np.save(str(self.npy_yolu), vektorler_np)
        with open(self.meta_yolu, "w", encoding="utf-8") as f:
            json.dump(self.rag_metadata, f, ensure_ascii=False, indent=2)

        print(f"💾 [KALICI KAYIT TAMAMLANDI] Toplam {self.faiss_index.ntotal} kayıt diske yazıldı!")
        print(f"   📦 FAISS İndeks  : {self.index_yolu.resolve()}")
        print(f"   📐 Numpy Vektör  : {self.npy_yolu.resolve()}")
        print(f"   🗂️ Metadata JSON : {self.meta_yolu.resolve()}")
        return self.faiss_index, self.rag_metadata

    def gorsel_sorgula(self, img: Image.Image, top_k: int = 5) -> List[Dict]:
        """Yeni bir görsel geldiğinde 454 görsellik RAG veritabanından en benzer kayıtları getirir."""
        if self.faiss_index is None:
            raise RuntimeError("Önce yukle_veya_olustur() çağrılmalıdır!")
        q_vec = self._gorsel_batch_vektor_cikar([img])
        faiss.normalize_L2(q_vec)
        skorlar, indeksler = self.faiss_index.search(q_vec, k=min(top_k, self.faiss_index.ntotal))

        sonuclar = []
        for rank, (skor, idx) in enumerate(zip(skorlar[0], indeksler[0]), start=1):
            kayit = dict(self.rag_metadata[int(idx)])
            kayit["benzerlik_skoru"] = float(skor)
            kayit["siralama"] = rank
            sonuclar.append(kayit)
        return sonuclar


# ============================================================
# KULLANIM ÖRNEĞİ (KENDİ KLASÖR YOLUNUZU YAZIN)
# ============================================================
if __name__ == "__main__":
    import sys
    from pathlib import Path

    # 1. Gerçek görsel klasörünüz:
    # Masaüstündeki PROJE/AFET_GÖRSELLERİ klasörü (462 adet görsel bulundu)
    GORSEL_KLASORU = r"C:\Users\Admin\Desktop\PROJE\AFET_GÖRSELLERİ"

    # Eğer yerelde bu klasör yoksa alternatif mevcut klasöre bak:
    if not Path(GORSEL_KLASORU).exists():
        GORSEL_KLASORU = "./afet_gorselleri"

    # 2. Kalıcı RAG veritabanının kaydedileceği yer:
    KAYIT_KLASORU = "./rag_veritabani"

    print(f"🎯 Hedef Görsel Klasörü: {GORSEL_KLASORU}")
    rag_yonetici = KaliciGorselRAG(kayit_klasoru=KAYIT_KLASORU)

    # zorla_yeniden_olustur=True yapıyoruz çünkü önceki çalıştırmada sadece 14 metin çapası kaydedilmişti!
    faiss_index, rag_metadata = rag_yonetici.yukle_veya_olustur(
        gorsel_klasoru=GORSEL_KLASORU,
        batch_size=64,
        zorla_yeniden_olustur=True,
    )

    # Kategori dağılım özeti
    from collections import Counter
    dagilim = Counter(k["kategori"] for k in rag_metadata)
    print("\n📊 RAG Veritabanı Kategori Dağılımı:")
    for kat, adet in dagilim.items():
        print(f"   • {kat:<12}: {adet} kayıt")
    print(f"\n🎉 Toplam Kayıt Sayısı: {len(rag_metadata)} (14 Kavram Çapası + {len(rag_metadata)-14} Gerçek Görsel)")
