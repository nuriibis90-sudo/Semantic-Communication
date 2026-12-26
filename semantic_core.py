# ============================================================
# SEMANTIC CORE — encoder.py ve decoder.py'nin ORTAK modülü
#   • Korumalı Başlık + Ham Payload TCP çerçeveleme (4B başlık + 4B yük)
#   • RF Kanal Emülatörü (channel.py) entegrasyonu (yalnızca ham yük bozulur)
#   • RAG + CLIP analizi (similarity_score), VLM (BLIP) özetleyici
#   • Eşik kapılı paketleme, Cliff Effect yönetimi, canlı semantik metrikler
# Modeller LAZY yüklenir; Windows ve Linux Mint (Python 3.10–3.12+) uyumludur.
# ============================================================
from __future__ import annotations

import os
import io
import re
import gc
import json
import time
import base64
import socket
import struct
import hashlib
import threading
from pathlib import Path
from typing import Dict, Any, Optional, Tuple, Callable
from collections import Counter

import numpy as np
from PIL import Image

import channel

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

# ── Sabitler ─────────────────────────────────────────────────
MOD_TEXT = "TEXT_ONLY_SUMMARY"
MOD_IMAGE = "IMAGE_FALLBACK"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 5050
DEFAULT_THRESHOLD = 70.0
MAX_FRAME_BYTES = 512 * 1024 * 1024  # sağlıksız başlıklara karşı üst sınır
MAX_RAW_SIDE = 512                   # IMAGE_FALLBACK ham RGB için en uzun kenar sınırı (px)
MAX_RAW_PIXELS = 64 * 1024 * 1024    # decoder tarafı bellek koruması (sağlıksız başlık)

BASE_DIR = Path(__file__).resolve().parent
RAG_DIR = BASE_DIR / "rag_veritabani"
INDEX_YOL = RAG_DIR / "afet_454_faiss.index"
META_YOL = RAG_DIR / "afet_454_metadata.json"
CIKTI_DIR = BASE_DIR / "alinan_gorseller"
CLIP_ID = "openai/clip-vit-base-patch32"
BLIP_ID = "Salesforce/blip-image-captioning-base"


# ══════════════════════════════════════════════════════════════
# 1) AĞ PROTOKOLÜ: KORUMALI JSON BAŞLIK + HAM (GÜRÜLTÜLÜ) PAYLOAD
#    Tel formatı: [4B header_len][header_json_utf8][4B payload_len][raw_payload]
#    Uzunluk önekleri ve JSON başlığı ASLA RF kanalından geçmez.
# ══════════════════════════════════════════════════════════════
def recv_exact(sock: socket.socket, n: int) -> bytes:
    if n <= 0:
        return b""
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(min(65536, n - len(buf)))
        if not chunk:
            raise ConnectionError("Bağlantı beklenenden önce kapandı.")
        buf.extend(chunk)
    return bytes(buf)


def send_frame(sock: socket.socket, payload: bytes) -> int:
    """Tekli 4-bayt uzunluk önekli çerçeve gönderir (ACK mesajları için)."""
    sock.sendall(struct.pack(">I", len(payload)) + payload)
    return 4 + len(payload)


def recv_frame(sock: socket.socket) -> bytes:
    n = struct.unpack(">I", recv_exact(sock, 4))[0]
    if n > MAX_FRAME_BYTES:
        raise ValueError(f"Çerçeve çok büyük: {n} bayt")
    return recv_exact(sock, n)


def send_packet(sock: socket.socket, header: Dict[str, Any], payload_bytes: bytes) -> Tuple[int, int]:
    """Korumalı JSON başlığı + kanaldan geçmiş ham yük baytlarını tek seferde gönderir."""
    header_bytes = json.dumps(header, ensure_ascii=False).encode("utf-8")
    wire = (
        struct.pack(">I", len(header_bytes))
        + header_bytes
        + struct.pack(">I", len(payload_bytes))
        + payload_bytes
    )
    sock.sendall(wire)
    return len(header_bytes), len(payload_bytes)


def recv_packet(sock: socket.socket) -> Tuple[Dict[str, Any], bytes, int]:
    """(header_dict, payload_bytes, header_byte_len) döndürür."""
    header_bytes = recv_frame(sock)
    payload_bytes = recv_frame(sock)
    header = json.loads(header_bytes.decode("utf-8"))
    return header, payload_bytes, len(header_bytes)


def transmit_packet(
    header: Dict[str, Any],
    payload_bytes: bytes,
    host: str,
    port: int,
    connect_timeout: float = 10.0,
    ack_timeout: float = 180.0,
) -> Dict[str, Any]:
    """Encoder tarafı: korumalı başlık + gürültülü ham yükü yollar, ACK JSON'unu döndürür."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.settimeout(connect_timeout)
    try:
        sock.connect((host, int(port)))
        sock.settimeout(ack_timeout)  # decoder ilk pakette CLIP yüklüyor olabilir
        send_packet(sock, header, payload_bytes)
        return json.loads(recv_frame(sock).decode("utf-8"))
    finally:
        try:
            sock.close()
        except Exception:
            pass


# ══════════════════════════════════════════════════════════════
# 2) LAZY MODEL YÜKLEYİCİLER VE VEKTÖR YARDIMCILARI
# ══════════════════════════════════════════════════════════════
_lock = threading.RLock()
_clip: Dict[str, Any] = {}
_rag: Dict[str, Any] = {}
_enc: Dict[str, Any] = {}
_blip: Dict[str, Any] = {}


def _torch():
    import torch
    return torch


def get_clip() -> Dict[str, Any]:
    with _lock:
        if _clip:
            return _clip
        torch = _torch()
        from transformers import CLIPProcessor, CLIPModel
        device = "cuda" if torch.cuda.is_available() else "cpu"
        try:
            model = CLIPModel.from_pretrained(CLIP_ID, local_files_only=True).to(device).eval()
            proc = CLIPProcessor.from_pretrained(CLIP_ID, local_files_only=True)
        except Exception:
            model = CLIPModel.from_pretrained(CLIP_ID).to(device).eval()
            proc = CLIPProcessor.from_pretrained(CLIP_ID)
        _clip.update(torch=torch, device=device, model=model, proc=proc)
        return _clip


def get_rag_meta() -> Dict[str, Any]:
    """Yalnızca metadata (decoder için yeterli, FAISS gerekmez)."""
    with _lock:
        if _rag:
            return _rag
        if not META_YOL.exists():
            raise FileNotFoundError(f"RAG metadata bulunamadı: {META_YOL}")
        with open(META_YOL, "r", encoding="utf-8") as f:
            meta = json.load(f)
        _rag.update(meta=meta, pos={m.get("rag_id"): i for i, m in enumerate(meta)})
        return _rag


def clip_text_vec(texts) -> np.ndarray:
    """L2-normalize CLIP metin gömmeleri, şekil (N, 512)."""
    c = get_clip()
    if isinstance(texts, str):
        texts = [texts]
    inp = c["proc"](
        text=list(texts), return_tensors="pt", padding=True, truncation=True, max_length=77
    ).to(c["device"])
    with c["torch"].no_grad():
        out = c["model"].text_model(input_ids=inp["input_ids"], attention_mask=inp["attention_mask"])
        pooled = out.pooler_output if hasattr(out, "pooler_output") else out[1]
        feat = c["model"].text_projection(pooled)
    v = feat.detach().cpu().numpy().astype("float32")
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-10)


def clip_image_vec(img: Image.Image) -> np.ndarray:
    c = get_clip()
    inp = c["proc"](images=img, return_tensors="pt").to(c["device"])
    with c["torch"].no_grad():
        out = c["model"].vision_model(pixel_values=inp["pixel_values"])
        pooled = out.pooler_output if hasattr(out, "pooler_output") else out[1]
        feat = c["model"].visual_projection(pooled)
    v = feat.detach().cpu().numpy().astype("float32")
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-10)


def cosine_pct(a: np.ndarray, b: np.ndarray) -> float:
    a = a.flatten() / (np.linalg.norm(a) + 1e-10)
    b = b.flatten() / (np.linalg.norm(b) + 1e-10)
    return float(np.clip(np.dot(a, b) * 100.0, 0.0, 100.0))


def encode_vec_b64(vec: np.ndarray) -> str:
    arr = np.asarray(vec, dtype=np.float32).flatten()
    return base64.b64encode(arr.tobytes()).decode("ascii")


def psnr_db(clean: bytes, noisy: bytes) -> Optional[float]:
    """8-bit PSNR (dB). Bayt dizileri birebir aynıysa None (= sonsuz / kayıpsız)."""
    n = min(len(clean), len(noisy))
    if n == 0:
        return None
    a = np.frombuffer(clean, dtype=np.uint8, count=n).astype(np.float64)
    b = np.frombuffer(noisy, dtype=np.uint8, count=n).astype(np.float64)
    mse = float(np.mean((a - b) ** 2))
    if mse == 0.0:
        return None
    return round(float(10.0 * np.log10(255.0 ** 2 / mse)), 2)


def decode_vec_b64(b64_str: str) -> np.ndarray:
    arr = np.frombuffer(base64.b64decode(b64_str), dtype=np.float32).copy()
    return arr / max(float(np.linalg.norm(arr)), 1e-10)


# ── Encoder'a özgü: FAISS + sınıf matrisleri ─────────────────
AFET_SINIFLARI = [
    {"kat": "ENKAZ",  "prompt": "collapsed building concrete rubble pile earthquake destruction broken walls"},
    {"kat": "ENKAZ",  "prompt": "active search and rescue team operating on demolished building debris"},
    {"kat": "ENKAZ",  "prompt": "pancake building collapse heavy concrete slabs crushed structure"},
    {"kat": "ENKAZ",  "prompt": "damaged street blocked by fallen masonry rubble and crushed cars"},
    {"kat": "ENKAZ",  "prompt": "aerial view of destroyed city buildings and widespread earthquake rubble"},
    {"kat": "TIBBI",  "prompt": "severely injured bleeding person lying on stretcher emergency paramedic"},
    {"kat": "TIBBI",  "prompt": "traumatic amputation heavy bleeding wound medical emergency"},
    {"kat": "TIBBI",  "prompt": "injured disaster victim receiving urgent first aid on rubble"},
    {"kat": "YANGIN", "prompt": "active building fire with bright orange flames and thick black smoke"},
    {"kat": "YANGIN", "prompt": "wildfire forest fire burning trees flames and heavy smoke"},
]
NORMALITE_SINIFLARI = [
    {"kod": "SAGLAM_MODERN_BINA",   "prompt": "intact undamaged modern building facade with unbroken glass windows clean courtyard and clear sky"},
    {"kod": "NORMAL_PEYZAJ_KAMPUS", "prompt": "peaceful courtyard plaza or park with green trees benches clean stone pavement and intact architecture"},
    {"kod": "SAGLAM_SOKAK_SEHIR",   "prompt": "normal undamaged city street with intact buildings parked cars clean road and everyday urban life"},
    {"kod": "NORMAL_IC_MEKAN",      "prompt": "clean undamaged indoor room hallway office or building interior in normal condition"},
]
OOD_TUZAK_SINIFLARI = [
    {"kod": "SOYUT_DIJITAL_AG",    "prompt": "abstract glowing neon lines digital network nodes bokeh lights cyber futuristic graphic wallpaper"},
    {"kod": "FRAKTAL_3D_RENDER",   "prompt": "3d render computer generated abstract fractal art glowing particles optical fiber"},
    {"kod": "ELEKTRONIK_DEVRE",    "prompt": "electronic circuit board PCB microchip motherboard hardware component"},
    {"kod": "EKRAN_BELGE_SEMA",    "prompt": "screenshot text document diagram chart desktop screen interface"},
    {"kod": "GUNLUK_NESNE_PORTRE", "prompt": "close up portrait selfie animal pet cat dog food everyday object"},
]
YAPISAL_BUTUNLUK_PROMPTLARI = [
    "an intact undamaged building with unbroken glass windows clean pavement trees benches and peaceful surroundings",
    "normal everyday architecture standing upright in pristine condition with zero rubble and no structural damage",
    "safe clean urban environment campus courtyard or normal building exterior",
    "demolished collapsed building with broken concrete rubble pile shattered walls dust and earthquake destruction",
    "active fire emergency with burning flames heavy black smoke or severely injured bleeding casualty",
    "catastrophic structural failure pancake collapse debris blocking street and rescue operation",
]


def get_encoder_ctx() -> Dict[str, Any]:
    with _lock:
        if _enc:
            return _enc
        import faiss
        c = get_clip()
        if not INDEX_YOL.exists() or not META_YOL.exists():
            raise FileNotFoundError(f"RAG veritabanı bulunamadı: {RAG_DIR}")
        index = faiss.read_index(str(INDEX_YOL))
        meta = get_rag_meta()["meta"]
        tum = (
            [x["prompt"] for x in AFET_SINIFLARI]
            + [x["prompt"] for x in NORMALITE_SINIFLARI]
            + [x["prompt"] for x in OOD_TUZAK_SINIFLARI]
        )
        _enc.update(
            index=index,
            meta=meta,
            prompt_matrisi=clip_text_vec(tum),
            yapisal_matris=clip_text_vec(YAPISAL_BUTUNLUK_PROMPTLARI),
            logit_scale=float(c["model"].logit_scale.exp().item()),
        )
        return _enc


# ══════════════════════════════════════════════════════════════
# 3) VLM ÖZETLEYİCİ (BLIP) — sessiz geri düşüş YOK
# ══════════════════════════════════════════════════════════════
YASAKLI_HALUSINASYONLAR = [
    "flood", "flooding", "submerged", "underwater", "lake", "river",
    "puddle", "pool", "water", "swimming", "traffic accident", "car crash",
]


def _halusinasyon_filtrele(metin: str) -> str:
    temiz = metin
    for y in YASAKLI_HALUSINASYONLAR:
        pat = rf"\b{y}\b"
        if re.search(pat, temiz, flags=re.IGNORECASE):
            temiz = re.sub(pat, "reflective surface / rubble debris", temiz, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", temiz).strip(" ,.-")


def _get_blip() -> Dict[str, Any]:
    with _lock:
        if _blip:
            return _blip
        torch = _torch()
        from transformers import BlipProcessor, BlipForConditionalGeneration
        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if device == "cuda" else torch.float32
        try:
            proc = BlipProcessor.from_pretrained(BLIP_ID, local_files_only=True)
            model = BlipForConditionalGeneration.from_pretrained(BLIP_ID, torch_dtype=dtype, local_files_only=True)
        except Exception:
            proc = BlipProcessor.from_pretrained(BLIP_ID)
            model = BlipForConditionalGeneration.from_pretrained(BLIP_ID, torch_dtype=dtype)
        _blip.update(torch=torch, device=device, dtype=dtype, proc=proc, model=model.to(device).eval())
        return _blip


def vlm_summarize(img: Image.Image, rag_kayit: Dict[str, Any]) -> Dict[str, str]:
    """Kısa, göreve odaklı özet: [KATEGORİ] RAG raporu + VLM sahne betimlemesi."""
    b = _get_blip()
    try:
        inp = b["proc"](images=img, text="a photography of", return_tensors="pt").to(b["device"], b["dtype"])
        with b["torch"].inference_mode():
            out = b["model"].generate(**inp, max_new_tokens=30, num_beams=3)
        cap = b["proc"].decode(out[0], skip_special_tokens=True).strip()
        cap = re.sub(r"^a photography of\s*", "", cap, flags=re.IGNORECASE)
    finally:
        gc.collect()
        if b["torch"].cuda.is_available():
            b["torch"].cuda.empty_cache()
    cap = _halusinasyon_filtrele(cap)
    kat = rag_kayit.get("kategori", "BELIRSIZ")
    rapor = rag_kayit.get("en_rapor", "Emergency scene detected.")
    ozet = _halusinasyon_filtrele(f"[{kat}] {rapor} Scene: {cap}.") + "."
    return {"ozet": ozet, "vlm_betim": cap}


# ══════════════════════════════════════════════════════════════
# 4) ENCODER: RAG BENZERLİK SKORU + EŞİK KAPILI + KANAL BOZUCULU PAKETLEME
# ══════════════════════════════════════════════════════════════
def decide_mode(rag_similarity_score: float, threshold: float) -> str:
    """TEK karar noktası (katı if/else): skor >= eşik -> metin, skor < eşik -> görsel."""
    if rag_similarity_score >= threshold:
        return MOD_TEXT
    return MOD_IMAGE


def analyze_image(img_path: str) -> Dict[str, Any]:
    """RAG Top-10 + CLIP analizi. rag_similarity_score 0-100 (güven skoru T_tx)."""
    if not os.path.exists(img_path):
        raise FileNotFoundError(f"Görsel bulunamadı -> {img_path}")
    e = get_encoder_ctx()
    meta = e["meta"]
    img = Image.open(img_path).convert("RGB")
    ham_bayt = os.path.getsize(img_path)

    img_vec = clip_image_vec(img)
    k = min(10, e["index"].ntotal)
    skorlar, idx = e["index"].search(img_vec, k=k)
    top1 = float(skorlar[0][0])
    top3 = float(np.mean(skorlar[0][:3]))
    en_yakin = meta[int(idx[0][0])]

    kats = [meta[int(i)].get("kategori", "BELIRSIZ") for i in idx[0]]
    baskin_kat, baskin_adet = Counter(kats).most_common(1)[0]
    kume_uzlasisi = baskin_adet / float(k)

    ls = e["logit_scale"]
    yl = np.matmul(img_vec, e["yapisal_matris"].T)[0] * ls
    ye = np.exp(yl - np.max(yl))
    yp = ye / np.sum(ye)
    saglamlik, yikim = float(np.sum(yp[:3])), float(np.sum(yp[3:]))

    lg = np.matmul(img_vec, e["prompt_matrisi"].T)[0] * ls
    ex = np.exp(lg - np.max(lg))
    probs = ex / np.sum(ex)
    n_a, n_n = len(AFET_SINIFLARI), len(NORMALITE_SINIFLARI)
    a_p, n_p, o_p = probs[:n_a], probs[n_a:n_a + n_n], probs[n_a + n_n:]

    makro = {"ENKAZ": 0.0, "YANGIN": 0.0, "TIBBI": 0.0}
    for i, s in enumerate(AFET_SINIFLARI):
        makro[s["kat"]] += float(a_p[i])
    en_iyi_afet = max(makro, key=makro.get)
    conf_afet = float(makro[en_iyi_afet])
    t_afet, t_norm, t_ood = float(np.sum(a_p)), float(np.sum(n_p)), float(np.sum(o_p))

    soyut_ood = (t_ood > 0.35) or (t_ood > t_afet and t_ood > t_norm)
    celiski = baskin_kat == "ENKAZ" and en_iyi_afet != "ENKAZ" and top3 < 0.72
    normal_yapi = (not soyut_ood) and (
        (saglamlik >= 0.50) or (t_norm >= 0.30) or (celiski and yikim < 0.70)
    )

    if soyut_ood:
        T = float(np.clip(t_afet * 4.0, 0.50, 4.80))
    elif normal_yapi:
        T = float(np.clip(5.0 + yikim * 9.5, 5.20, 14.50))
    else:
        uyum = baskin_kat == en_iyi_afet
        kal = float(np.clip(top3 * (1.05 if kume_uzlasisi >= 0.8 else 0.95), 0.0, 1.0))
        ham = 100.0 * (0.60 * kal + 0.40 * conf_afet)
        if uyum and top1 >= 0.78 and yikim >= 0.60:
            T = float(np.clip(ham * 1.08, 0.0, 99.5))
        elif not uyum:
            T = float(np.clip(ham * 0.85, 42.0, 78.0))
        else:
            T = float(np.clip(ham, 0.0, 99.5))

    return {
        "img_path": img_path,
        "img": img,
        "img_vec": img_vec,
        "ham_bayt": ham_bayt,
        "rag_similarity_score": T,
        "rag_top1_sim": top1,
        "rag_top3_sim": top3,
        "rag_kayit": en_yakin,
        "baskin_rag_kat": baskin_kat,
        "kume_uzlasisi": kume_uzlasisi,
    }


def clip_image_text_score(img_vec: np.ndarray, metin: str) -> Tuple[float, float]:
    """(ham kosinüs, CLIPScore[0-100] = 100*min(1, 2.5*max(cos,0)))."""
    t = clip_text_vec(metin)[0]
    cos = float(np.dot(img_vec.flatten(), t))
    return cos, 100.0 * min(1.0, 2.5 * max(cos, 0.0))


def build_packet(
    analysis: Dict[str, Any],
    threshold: float,
    summary_info: Optional[Dict[str, Any]] = None,
    channel_cfg: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, Any], bytes, Dict[str, Any]]:
    """Eşik kapılı paketleme + YALNIZCA ham yük üzerinde RF kanal emülasyonu.

    Döner: (protected_header_dict, corrupted_payload_bytes, encoder_local_info)
      • skor >= eşik : ham yük = UTF-8 metin özeti baytları (görsel baytları ASLA okunmaz/gönderilmez)
      • skor <  eşik : ham yük = orijinal görsel baytları
    """
    skor = analysis["rag_similarity_score"]
    kayit = analysis["rag_kayit"]
    mod = decide_mode(skor, threshold)

    cfg = channel_cfg or {}
    ch_mode = cfg.get("mode", channel.DEFAULT_CHANNEL_MODE)
    ch_snr = float(cfg.get("snr_db", channel.DEFAULT_SNR_DB))
    ch_k = float(cfg.get("k_factor_db", channel.DEFAULT_K_FACTOR_DB))
    ch_blk = int(cfg.get("block_size", channel.DEFAULT_BLOCK_SIZE))

    ortak = {
        "transmission_mode": mod,
        "dosya_adi": Path(analysis["img_path"]).name,
        "original_image_bytes": analysis["ham_bayt"],
        "rag_similarity_score": round(skor, 2),
        "threshold": round(float(threshold), 2),
        "rag_top1_sim": round(analysis["rag_top1_sim"] * 100.0, 2),
        "rag_top3_sim": round(analysis["rag_top3_sim"] * 100.0, 2),
        # Korumalı testbench referans vektörü: Alıcının gürültülü metin/görsel ile
        # canlı (live) CLIPScore / kosinüs bozulmasını hesaplayabilmesi için
        "tx_img_vec_b64": encode_vec_b64(analysis["img_vec"]),
    }

    if mod == MOD_TEXT:
        info = summary_info or vlm_summarize(analysis["img"], kayit)
        clean_summary = info["ozet"]
        raw_payload = clean_summary.encode("utf-8")
        noisy_payload, ch_stats = channel.apply_rf_channel(
            raw_payload, mode=ch_mode, snr_db=ch_snr, k_factor_db=ch_k, block_size=ch_blk
        )
        clean_cos, clean_clipscore = clip_image_text_score(analysis["img_vec"], clean_summary)
        header = {
            **ortak,
            "payload_type": "TEXT",
            "payload_length": len(noisy_payload),
            "rag_id": kayit.get("rag_id"),
            "kategori": kayit.get("kategori"),
            "etiket": kayit.get("tr_baslik"),
            "mudahale": kayit.get("mudahale"),
            "clean_img_text_cos": round(clean_cos, 4),
            "clean_img_text_clipscore": round(clean_clipscore, 2),
            "channel_stats": ch_stats,
        }
        enc = {"summary": clean_summary, "vlm_betim": info.get("vlm_betim"), "channel_stats": ch_stats}
    else:
        # IMAGE_FALLBACK: SIKIŞTIRILMAMIŞ ham RGB piksel baytları kanaldan geçer.
        # (JPEG/PNG başlığı olmadığı için bit hataları yalnızca piksel değerlerini bozar -> zarif bozulma.)
        rgb = analysis["img"].convert("RGB")
        orig_w, orig_h = rgb.size
        longest = max(orig_w, orig_h)
        resized = longest > MAX_RAW_SIDE
        if resized:  # en-boy oranı korunarak yalnızca en uzun kenar > 512 ise küçültülür
            s = MAX_RAW_SIDE / float(longest)
            rgb = rgb.resize((max(1, round(orig_w * s)), max(1, round(orig_h * s))), Image.Resampling.LANCZOS)
        tx_w, tx_h = rgb.size
        raw_payload = rgb.tobytes()
        noisy_payload, ch_stats = channel.apply_rf_channel(
            raw_payload, mode=ch_mode, snr_db=ch_snr, k_factor_db=ch_k, block_size=ch_blk
        )
        # Referans gömme: ÇEKİLEN (gönderilen çözünürlükteki) temiz görsel -> Bypass'ta ~%100,
        # ölçülen düşüş yalnızca kanaldan gelir (yeniden boyutlandırmadan değil).
        ref_vec = clip_image_vec(rgb) if resized else analysis["img_vec"]
        header = {
            **ortak,
            "payload_type": "IMAGE",
            "payload_length": len(noisy_payload),
            "img_encoding": "RAW_RGB",
            "img_width": tx_w,
            "img_height": tx_h,
            "orijinal_cozunurluk": [orig_w, orig_h],
            "resized_for_channel": resized,
            "sha256": hashlib.sha256(raw_payload).hexdigest(),
            "tx_img_vec_b64": encode_vec_b64(ref_vec),
            # Test-tezgâhı ölçümü: emülatör temiz/gürültülü bayt çiftini bildiği için PSNR'ı o hesaplar.
            "psnr_db": psnr_db(raw_payload, noisy_payload),
            "channel_stats": ch_stats,
        }
        enc = {"summary": None, "channel_stats": ch_stats, "psnr_db": header["psnr_db"], "tx_size": (tx_w, tx_h)}

    return header, noisy_payload, enc


# ══════════════════════════════════════════════════════════════
# 5) DECODER: DOĞRULAMA + GÜRÜLTÜYE DAYANIKLI ÇÖZÜM + CLIFF EFFECT
# ══════════════════════════════════════════════════════════════
def _default_channel_stats(payload_len: int) -> Dict[str, Any]:
    return {
        "mode": "Bypass",
        "snr_db": channel.DEFAULT_SNR_DB,
        "k_factor_db": channel.DEFAULT_K_FACTOR_DB,
        "block_size": channel.DEFAULT_BLOCK_SIZE,
        "bit_errors": 0,
        "total_bits": payload_len * 8,
        "ber": 0.0,
    }


def validate_packet(header: Dict[str, Any], payload_bytes: bytes) -> str:
    """Başlık ↔ mod ↔ skor/eşik tutarlılığını zorunlu kılar. Döner: 'TEXT' | 'IMAGE'."""
    pt, mod = header.get("payload_type"), header.get("transmission_mode")
    skor, esik = header.get("rag_similarity_score"), header.get("threshold")

    if pt == "TEXT":
        if mod != MOD_TEXT:
            raise ValueError(f"payload_type=TEXT ile transmission_mode={mod!r} uyumsuz.")
        if header.get("image_b64"):
            raise ValueError("TEXT paketinde görsel verisi bulunamaz — protokol ihlali.")
    elif pt == "IMAGE":
        if mod != MOD_IMAGE:
            raise ValueError(f"payload_type=IMAGE ile transmission_mode={mod!r} uyumsuz.")
        if header.get("img_encoding") == "RAW_RGB":
            w, h = header.get("img_width"), header.get("img_height")
            if not (isinstance(w, int) and isinstance(h, int) and w > 0 and h > 0 and w * h <= MAX_RAW_PIXELS):
                raise ValueError(f"RAW_RGB başlığı geçersiz boyut: {w!r}x{h!r}")
    else:
        raise ValueError(f"Bilinmeyen payload_type: {pt!r} (TEXT / IMAGE bekleniyordu)")

    if skor is not None and esik is not None:
        if pt == "TEXT" and not (float(skor) >= float(esik)):
            raise ValueError(f"TEXT paketi skor ({skor}) < eşik ({esik}) iken gönderilmiş.")
        if pt == "IMAGE" and float(skor) >= float(esik):
            raise ValueError(f"IMAGE paketi skor ({skor}) >= eşik ({esik}) iken gönderilmiş.")

    expected_len = header.get("payload_length")
    if expected_len is not None and int(expected_len) != len(payload_bytes):
        raise ValueError(f"Payload uzunluk uyuşmazlığı: beklenen {expected_len}, alınan {len(payload_bytes)}")
    return pt


def bandwidth_metrics(orijinal_bayt: float, iletilen_bayt: float) -> Dict[str, Any]:
    o, t = max(float(orijinal_bayt), 1.0), max(float(iletilen_bayt), 1.0)
    return {
        "orijinal_bayt": int(o),
        "iletilen_bayt": int(t),
        "orijinal_bit": int(o * 8),
        "iletilen_bit": int(t * 8),
        "sikistirma_orani": round(o / t, 2),
        "bant_tasarrufu_yuzde": round((1.0 - t / o) * 100.0, 2),
    }


def _process_raw_rgb(header: Dict[str, Any], payload_bytes: bytes, ortak: Dict[str, Any],
                     ch_stats: Dict[str, Any]) -> Dict[str, Any]:
    """Gürültülü ham RGB baytlarından görseli HER ZAMAN yeniden kurar (Cliff Effect yok).
    Bit hataları yalnızca R/G/B piksel değerlerini bozar; başlık (boyut) korumalıdır."""
    w, h = int(header["img_width"]), int(header["img_height"])
    expected = w * h * 3
    adjusted = len(payload_bytes) != expected
    buf = payload_bytes[:expected] if len(payload_bytes) >= expected else payload_bytes + bytes(expected - len(payload_bytes))

    im = Image.frombytes("RGB", (w, h), buf)
    CIKTI_DIR.mkdir(exist_ok=True)
    ad = Path(header.get("dosya_adi") or "gorsel")
    yol = (CIKTI_DIR / f"rx_{int(time.time() * 1000)}_{ad.stem}.png").resolve()  # PNG = kayıpsız kayıt
    im.save(yol, format="PNG")

    sha_ok = (hashlib.sha256(payload_bytes).hexdigest() == header["sha256"]) if header.get("sha256") else None
    bit_errs = int(ch_stats.get("bit_errors", 0))

    # Canlı semantik benzerlik: Tx temiz referans gömmesi ↔ ALINAN GÜRÜLTÜLÜ görselin CLIP gömmesi
    if header.get("tx_img_vec_b64"):
        sem = round(cosine_pct(decode_vec_b64(header["tx_img_vec_b64"]), clip_image_vec(im)[0]), 2)
    else:
        sem = 100.0 if (sha_ok is True) else 0.0

    durum = ("IMAGE_FALLBACK ÇÖZÜLDÜ (Ham Piksel — kayıpsız)" if bit_errs == 0
             else "IMAGE_FALLBACK ÇÖZÜLDÜ (Gürültülü Ham Piksel)")
    return {
        **ortak,
        "durum": durum,
        "decode_failed": False,
        "decode_error": None,
        "image_path": str(yol),
        "summary": None,
        "rx_cozunurluk": [w, h],
        "sha_ok": sha_ok,
        "length_adjusted": adjusted,
        "psnr_db": header.get("psnr_db"),
        "semantic_similarity": sem,
        "ref_caption_cosine": None,
    }


def process_packet(header: Dict[str, Any], payload_bytes: bytes) -> Dict[str, Any]:
    """Decoder tek giriş noktası.
    • TEXT  : UTF-8 (errors='replace') ile çözer, gürültülü metin üzerinden canlı CLIPScore hesaplar.
    • IMAGE : PIL decode + load() dener; bozuksa Cliff Effect bayrağı döner, ASLA çökmez.
    """
    pt = validate_packet(header, payload_bytes)
    rx_len = len(payload_bytes)
    bw = bandwidth_metrics(header.get("original_image_bytes", rx_len), rx_len)
    ch_stats = header.get("channel_stats") or _default_channel_stats(rx_len)

    ortak = {
        "payload_type": pt,
        "transmission_mode": header["transmission_mode"],
        "dosya_adi": header.get("dosya_adi"),
        "rag_similarity_score": header.get("rag_similarity_score"),
        "threshold": header.get("threshold"),
        "channel_stats": ch_stats,
        **bw,
    }

    if pt == "TEXT":
        # Gürültüye dayanıklı UTF-8 çözümü: bit hataları karakterleri bozar ama uygulamayı çökertmez
        noisy_summary = payload_bytes.decode("utf-8", errors="replace")
        rx_tvec = clip_text_vec(noisy_summary)[0]

        if header.get("tx_img_vec_b64"):
            tx_ivec = decode_vec_b64(header["tx_img_vec_b64"])
            live_cos = float(np.dot(tx_ivec, rx_tvec))
            live_clipscore = round(100.0 * min(1.0, 2.5 * max(live_cos, 0.0)), 2)
        else:
            live_cos = float(header.get("clean_img_text_cos", 0.0))
            live_clipscore = float(header.get("clean_img_text_clipscore", 0.0))

        rag = get_rag_meta()
        pos = rag["pos"].get(header.get("rag_id"))
        ref = rag["meta"][pos].get("en_rapor") if pos is not None else None
        ref_cos = cosine_pct(rx_tvec, clip_text_vec(ref)[0]) if ref else None

        bit_errs = int(ch_stats.get("bit_errors", 0))
        durum = (
            "TEXT_ONLY_SUMMARY ÇÖZÜLDÜ — piksel iletilmedi (kayıpsız)"
            if bit_errs == 0
            else f"TEXT_ONLY_SUMMARY ÇÖZÜLDÜ — gürültülü metin ({bit_errs} bit hatası)"
        )
        return {
            **ortak,
            "durum": durum,
            "decode_failed": False,
            "decode_error": None,
            "image_path": None,
            "summary": noisy_summary,
            "kategori": header.get("kategori"),
            "etiket": header.get("etiket"),
            "mudahale": header.get("mudahale"),
            "rag_id": header.get("rag_id"),
            "rag_kayit_bulundu": pos is not None,
            "img_text_cos": round(live_cos, 4),
            "semantic_similarity": live_clipscore,
            "clean_clipscore": header.get("clean_img_text_clipscore"),
            "ref_caption_cosine": None if ref_cos is None else round(ref_cos, 2),
        }

    if header.get("img_encoding") == "RAW_RGB":
        return _process_raw_rgb(header, payload_bytes, ortak, ch_stats)

    # ── (Eski/uyumluluk) Sıkıştırılmış dosya baytları: Cliff Effect Korumalı Görsel Çözümü ──
    try:
        with Image.open(io.BytesIO(payload_bytes)) as im:
            im.load()
            boyut = list(im.size)
            im_rgb = im.convert("RGB")
    except Exception as exc:
        return {
            **ortak,
            "durum": "GÖRSEL ÇÖZÜLEMEDİ (Cliff Effect — Bozuk Paket)",
            "decode_failed": True,
            "decode_error": f"{type(exc).__name__}: {exc}",
            "image_path": None,
            "summary": None,
            "rx_cozunurluk": None,
            "sha_ok": False,
            "semantic_similarity": 0.0,
            "ref_caption_cosine": None,
        }

    CIKTI_DIR.mkdir(exist_ok=True)
    ad = Path(header.get("dosya_adi") or "gorsel.png")
    yol = (CIKTI_DIR / f"rx_{int(time.time() * 1000)}_{ad.stem}{ad.suffix or '.png'}").resolve()
    with open(yol, "wb") as f:
        f.write(payload_bytes)

    sha_ok = (hashlib.sha256(payload_bytes).hexdigest() == header["sha256"]) if header.get("sha256") else None
    coz_ok = boyut == list(header.get("orijinal_cozunurluk", boyut))
    kayipsiz = coz_ok and (sha_ok is True)

    if kayipsiz:
        sem_sim = 100.0
        durum = "IMAGE_FALLBACK ÇÖZÜLDÜ — kayıpsız (piksel birebir)"
    elif header.get("tx_img_vec_b64"):
        tx_ivec = decode_vec_b64(header["tx_img_vec_b64"])
        rx_ivec = clip_image_vec(im_rgb)
        sem_sim = round(cosine_pct(tx_ivec, rx_ivec), 2)
        durum = "IMAGE_FALLBACK ÇÖZÜLDÜ — gürültülü görsel (kısmi bozulma)"
    else:
        sem_sim = 100.0 if coz_ok else 0.0
        durum = "IMAGE_FALLBACK ÇÖZÜLDÜ — bit hatalı"

    return {
        **ortak,
        "durum": durum,
        "decode_failed": False,
        "decode_error": None,
        "image_path": str(yol),
        "summary": None,
        "rx_cozunurluk": boyut,
        "sha_ok": sha_ok,
        "semantic_similarity": sem_sim,
        "ref_caption_cosine": None,
    }


def handle_connection(conn: socket.socket) -> Dict[str, Any]:
    """Bir bağlantıdaki paketi okur, işler ve ACK: OK yollar (Cliff Effect dahil)."""
    conn.settimeout(60.0)
    header, payload_bytes, header_len = recv_packet(conn)
    received = len(payload_bytes)
    try:
        sonuc = process_packet(header, payload_bytes)
    except Exception as e:
        send_frame(
            conn,
            json.dumps(
                {"ack": "ERROR", "error": f"{type(e).__name__}: {e}", "received_bytes": received}
            ).encode("utf-8"),
        )
        raise

    send_frame(
        conn,
        json.dumps(
            {
                "ack": "OK",
                "received_bytes": received,
                "header_bytes": header_len,
                "framed_bytes": 8 + header_len + received,
                "payload_type": sonuc["payload_type"],
                "transmission_mode": sonuc["transmission_mode"],
                "decode_failed": sonuc["decode_failed"],
                "semantic_similarity": sonuc["semantic_similarity"],
                "bandwidth_saving": sonuc["bant_tasarrufu_yuzde"],
                "channel_stats": sonuc["channel_stats"],
            }
        ).encode("utf-8"),
    )
    sonuc["received_bytes"] = received
    sonuc["header_bytes"] = header_len
    return sonuc


def serve_forever(
    host: str,
    port: int,
    on_result: Callable[[Optional[Dict[str, Any]], Optional[str], Any], None],
    stop: threading.Event,
    on_status: Callable[[str], None],
) -> None:
    """Decoder arka plan dinleyicisi (GUI thread'ini bloklamaz)."""
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        srv.bind((host, int(port)))
        srv.listen(5)
    except OSError as e:
        on_status(f"ERROR: {host}:{port} dinlenemedi — {e}")
        srv.close()
        return
    srv.settimeout(0.5)
    on_status(f"LISTENING: {host}:{port}")
    try:
        while not stop.is_set():
            try:
                conn, addr = srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            try:
                on_result(handle_connection(conn), None, addr)
            except Exception as e:
                on_result(None, f"{type(e).__name__}: {e}", addr)
            finally:
                try:
                    conn.close()
                except Exception:
                    pass
    finally:
        srv.close()
        on_status("STOPPED")
