# ============================================================
# DECODER (Rx) — Bağımsız GUI Uygulaması / TCP Sunucu
#   • Korumalı Başlık + Gürültülü Ham Payload Alıcısı (0.0.0.0:5050)
#   • Kanal & BER Kartı, Gürültüye Dayanıklı UTF-8 Çözümü, Canlı CLIPScore
#   • Görsel Cliff Effect Koruması (Bozuk JPEG/PNG akışında çökmez)
#   • Windows ve Linux Mint (Python 3.10–3.12+) tam uyumlu
# Çalıştır:  python decoder.py [--host 0.0.0.0] [--port 5050]
# ============================================================
from __future__ import annotations

import sys
import queue
import argparse
import threading
import tkinter as tk

from PIL import Image, ImageTk

import channel
import semantic_core as core

BG, FG, CARD, BORDER = "#0f172a", "#e2e8f0", "#1e293b", "#334155"
MUTED = "#94a3b8"
C_TEXT, C_IMG, C_ERR, C_ACCENT = "#22c55e", "#f59e0b", "#ef4444", "#38bdf8"
CLIFF_BG, CLIFF_FG = "#450a0a", "#fecaca"

FONT_UI = "Segoe UI" if sys.platform.startswith("win") else "DejaVu Sans"
FONT_MONO = "Consolas" if sys.platform.startswith("win") else "DejaVu Sans Mono"


class DecoderApp:
    def __init__(self, root: tk.Tk, host: str, port: int):
        self.root, self.host, self.port = root, host, port
        self.q: "queue.Queue" = queue.Queue()
        self.stop = threading.Event()
        self._tk_img = None
        self.n_rx = 0

        root.title("Semantic Communication — DECODER (Rx)")
        root.configure(bg=BG)
        root.geometry("780x880")
        root.minsize(680, 740)
        self._build()

        # Arka plan TCP dinleyicisi + CLIP/RAG ön-yükleme (GUI asla donmaz)
        threading.Thread(
            target=core.serve_forever,
            daemon=True,
            args=(
                host,
                port,
                lambda s, h, a: self.q.put(("rx", s, h, a)),
                self.stop,
                lambda t: self.q.put(("status", t, None, None)),
            ),
        ).start()
        threading.Thread(target=self._preload, daemon=True).start()
        root.protocol("WM_DELETE_WINDOW", self._close)
        root.after(100, self._poll)

    # ── UI Yapı Taşları ────────────────────────────────────────
    def _card(self, parent, title, big=13, wrap=330):
        f = tk.Frame(parent, bg=CARD, highlightbackground=BORDER, highlightthickness=1)
        tk.Label(f, text=title, bg=CARD, fg=MUTED, font=(FONT_UI, 9)).pack(anchor="w", padx=8, pady=(5, 0))
        v = tk.Label(f, text="—", bg=CARD, fg=FG, font=(FONT_UI, big, "bold"), wraplength=wrap, justify="left")
        v.pack(anchor="w", padx=8, pady=(0, 6))
        return f, v

    def _build(self):
        r = self.root
        tk.Label(r, text="📥 DECODER (Rx)", bg=BG, fg=FG, font=(FONT_UI, 14, "bold")).pack(
            anchor="w", padx=12, pady=(8, 2)
        )

        # Dinleme Durumu Göstergesi
        top = tk.Frame(r, bg=BG)
        top.pack(fill="x", padx=12, pady=(0, 4))
        tk.Label(top, text="Listen IP / Port:", bg=BG, fg=MUTED, font=(FONT_UI, 9)).pack(side="left")
        tk.Label(top, text=f"{self.host}:{self.port}", bg=BG, fg=FG, font=(FONT_MONO, 10, "bold")).pack(
            side="left", padx=6
        )
        self.lbl_listen = tk.Label(top, text="● başlatılıyor…", bg=BG, fg=C_IMG, font=(FONT_UI, 9, "bold"))
        self.lbl_listen.pack(side="left", padx=10)

        # Üst Durum Kartları
        row = tk.Frame(r, bg=BG)
        row.pack(fill="x", padx=12, pady=4)
        k1, self.d_tip = self._card(row, "Gelen Payload Tipi", big=13, wrap=200)
        k1.pack(side="left", fill="both", expand=True, padx=(0, 4))
        k2, self.d_mod = self._card(row, "İletim Modu", big=11, wrap=240)
        k2.pack(side="left", fill="both", expand=True, padx=4)
        k3, self.d_skor = self._card(row, "RAG Skoru / Eşik", big=13, wrap=200)
        k3.pack(side="left", fill="both", expand=True, padx=(4, 0))

        # Ana İçerik Alanı: TEXT özeti | Sağlam Görsel | Cliff Effect Kırmızı Uyarı Banner'ı
        self.body = tk.Frame(r, bg=BG)
        self.body.pack(fill="x", padx=12, pady=4)

        self.img_frame = tk.Frame(self.body, bg=CARD, highlightbackground=BORDER, highlightthickness=1)
        self.lbl_img = tk.Label(self.img_frame, bg=CARD)
        self.lbl_img.pack(pady=4, padx=4)

        self.cliff_frame = tk.Frame(self.body, bg=CLIFF_BG, highlightbackground=C_ERR, highlightthickness=2)
        self.lbl_cliff_title = tk.Label(
            self.cliff_frame,
            text="GÖRSEL ÇÖZÜLEMEDİ (Cliff Effect — Bozuk Paket)",
            bg=CLIFF_BG,
            fg="#ffffff",
            font=(FONT_UI, 13, "bold"),
            pady=8,
        )
        self.lbl_cliff_title.pack(fill="x", padx=12, pady=(14, 2))
        self.lbl_cliff_detail = tk.Label(
            self.cliff_frame,
            text="",
            bg=CLIFF_BG,
            fg=CLIFF_FG,
            font=(FONT_UI, 10),
            wraplength=700,
            justify="center",
        )
        self.lbl_cliff_detail.pack(fill="x", padx=12, pady=(0, 16))

        self.txt_frame = tk.Frame(self.body, bg=BG)
        tk.Label(
            self.txt_frame, text="Alınan Semantik Özet (UTF-8 / Gürültüye Dayanıklı)",
            bg=BG, fg=FG, font=(FONT_UI, 10, "bold"),
        ).pack(anchor="w")
        self.txt = tk.Text(
            self.txt_frame, height=7, wrap="word", bg=CARD, fg=FG, relief="flat",
            font=(FONT_UI, 11), state="disabled", padx=8, pady=8,
            highlightbackground=BORDER, highlightthickness=1,
        )
        self.txt.pack(fill="x", pady=2)

        self.lbl_empty = tk.Label(
            self.body, text="Paket bekleniyor…", bg=CARD, fg=MUTED, height=9,
            font=(FONT_UI, 10), highlightbackground=BORDER, highlightthickness=1,
        )
        self.lbl_empty.pack(fill="x")

        # Alt Bilgi Şeridi
        self.info = tk.Label(
            r, text="", bg=BG, fg=MUTED, anchor="w", justify="left", wraplength=740, font=(FONT_UI, 9)
        )
        self.info.pack(fill="x", padx=12, pady=2)

        # RF Kanal & BER Kartı (Tam Genişlik)
        ch_wrap = tk.Frame(r, bg=BG)
        ch_wrap.pack(fill="x", padx=12, pady=(4, 2))
        self.m_ch = self._card(ch_wrap, "RF Channel & Realized BER (USRP Fiziksel Katman)", big=12, wrap=720)
        self.m_ch[0].pack(fill="x")

        # 2x2 Hedef Odaklı Semantik & Bant Genişliği Metrik Kartları
        grid = tk.Frame(r, bg=BG)
        grid.pack(fill="x", padx=12, pady=4)
        self.m_sem = self._card(grid, "Semantic Similarity (Live CLIPScore)", wrap=340)
        self.m_ref = self._card(grid, "Summary ↔ RAG Reference (Live Cosine)", wrap=340)
        self.m_ref_title = self.m_ref[0].winfo_children()[0]  # başlık etiketi (moda göre değişir)
        self.m_bw = self._card(grid, "Bandwidth Savings", wrap=340)
        self.m_cr = self._card(grid, "Compression (Bytes / Bits / Ratio)", wrap=340)
        for i, (f, _v) in enumerate((self.m_sem, self.m_ref, self.m_bw, self.m_cr)):
            f.grid(in_=grid, row=i // 2, column=i % 2, sticky="nsew", padx=3, pady=3)
        grid.columnconfigure((0, 1), weight=1, uniform="m")

        # Alt Durum Çubuğu
        self.status = tk.Label(
            r, text="Hazır.", bg=CARD, fg=MUTED, anchor="w", padx=10, pady=5, font=(FONT_UI, 9)
        )
        self.status.pack(side="bottom", fill="x")

    # ── Canvas / Görünüm Temizleyicileri ───────────────────────
    def _clear_image(self):
        self.lbl_img.configure(image="", text="")
        self._tk_img = None  # eski görsel referansı tamamen silinir
        self.img_frame.pack_forget()

    def _clear_cliff(self):
        self.cliff_frame.pack_forget()

    def _clear_text(self):
        self.txt.configure(state="normal")
        self.txt.delete("1.0", "end")
        self.txt.configure(state="disabled")
        self.txt_frame.pack_forget()

    @staticmethod
    def _format_channel_card(ch: dict) -> tuple[str, str]:
        mode = ch.get("mode", "Bypass")
        snr = ch.get("snr_db")
        snr = float(snr) if snr is not None else 0.0
        k_db = float(ch.get("k_factor_db") if ch.get("k_factor_db") is not None else 3.0)
        blk = int(ch.get("block_size", 64))
        errs = int(ch.get("bit_errors", 0))
        tot = int(ch.get("total_bits", 0))
        ber_pct = float(ch.get("ber", 0.0)) * 100.0

        if mode == "Bypass":
            cfg_txt = "Mod: Bypass (Kayıpsız Doğrudan Hat)"
        elif mode == channel.MODE_GNURADIO:
            extra = f"  |  {ch['gr_transfer_s']:.1f} sn" if ch.get("gr_transfer_s") is not None else ""
            cfg_txt = f"Mod: GNU Radio (ZMQ SDR)  |  gürültü: GRC noise_volt (canlı){extra}"
        elif mode == "AWGN":
            cfg_txt = f"Mod: AWGN  |  SNR (Eb/N0): {snr:+.1f} dB"
        elif mode == "Rayleigh":
            cfg_txt = f"Mod: Rayleigh (NLoS)  |  SNR: {snr:+.1f} dB  |  Blok: {blk} bit"
        else:
            cfg_txt = f"Mod: Rician (LoS, K={k_db:.1f} dB)  |  SNR: {snr:+.1f} dB  |  Blok: {blk} bit"

        ber_txt = f"Gerçekleşen BER: %{ber_pct:.4f}  ({errs:,} / {tot:,} bit hatası)"
        col = C_TEXT if errs == 0 else (C_IMG if ber_pct < 2.0 else C_ERR)
        return f"{cfg_txt}   —   {ber_txt}", col

    # ── Payload Tabanlı Katı Görselleştirme ────────────────────
    def _render(self, m: dict, addr):
        self.n_rx += 1
        is_text = m["payload_type"] == "TEXT"
        decode_failed = bool(m.get("decode_failed", False))

        hdr_col = C_TEXT if is_text else (C_ERR if decode_failed else C_IMG)
        self.d_tip.configure(text=m["payload_type"], fg=hdr_col)
        self.d_mod.configure(text=m["transmission_mode"], fg=hdr_col)
        self.d_skor.configure(text=f"%{m['rag_similarity_score']} / %{m['threshold']}")
        self.lbl_empty.pack_forget()

        # Kanal & BER Kartı (her modda ve Cliff Effect durumunda da güncellenir)
        ch = m.get("channel_stats") or {}
        ch_text, ch_col = self._format_channel_card(ch)
        self.m_ch[1].configure(text=ch_text, fg=ch_col)

        if is_text:
            # KATI KURAL: TEXT modunda görsel ve Cliff banner tamamen gizlenir
            self._clear_image()
            self._clear_cliff()
            self.m_ref_title.configure(text="Summary ↔ RAG Reference (Live Cosine)")
            self.txt_frame.pack(fill="x")
            self.txt.configure(state="normal")
            self.txt.delete("1.0", "end")
            self.txt.insert("1.0", m["summary"])
            self.txt.configure(state="disabled")

            clean_cs = m.get("clean_clipscore")
            bit_errs = int(ch.get("bit_errors", 0))
            sem_line = f"%{m['semantic_similarity']:.2f}  (cos {m['img_text_cos']:.3f})"
            if bit_errs > 0 and clean_cs is not None:
                sem_line += f"\nTemiz Tx: %{float(clean_cs):.2f}"
            self.m_sem[1].configure(text=sem_line, fg=C_TEXT if m["semantic_similarity"] >= 50 else C_IMG)
            self.m_ref[1].configure(
                text="N/A" if m["ref_caption_cosine"] is None else f"%{m['ref_caption_cosine']:.2f}",
                fg=FG,
            )
            self.info.configure(
                text=f"[{m.get('kategori')}] {m.get('etiket')}  |  Müdahale: {m.get('mudahale')}",
                fg=MUTED,
            )
        else:
            # IMAGE_FALLBACK modu: ya sağlam/gürültülü görsel ya da Cliff Effect!
            self._clear_text()
            img_obj = None
            ui_err = m.get("decode_error")
            if not decode_failed and m.get("image_path"):
                try:
                    with Image.open(m["image_path"]) as raw_im:
                        raw_im.load()
                        img_obj = raw_im.convert("RGB")
                except Exception as exc:
                    decode_failed = True
                    ui_err = f"{type(exc).__name__}: {exc}"

            if decode_failed or img_obj is None:
                # CLIFF EFFECT: Önceki görseli temizle, kırmızı uyarı banner'ını göster
                self._clear_image()
                self.cliff_frame.pack(fill="x", pady=4)
                errs = int(ch.get("bit_errors", 0))
                tot = int(ch.get("total_bits", 0))
                ber_pct = float(ch.get("ber", 0.0)) * 100.0
                self.lbl_cliff_detail.configure(
                    text=(
                        f"Kanal bit hataları ({errs:,}/{tot:,} bit — BER %{ber_pct:.2f}) sıkıştırılmış görsel başlığını/akışını bozdu.\n"
                        f"Çözücü Hatası: {ui_err or 'Bozuk görüntü verisi'}"
                    )
                )
                self.m_sem[1].configure(text="0% (Decode Failed)", fg=C_ERR)
                self.m_ref[1].configure(text="N/A (Görsel Modu)", fg=MUTED)
                self.info.configure(
                    text="⚠️ Cliff Effect: Geleneksel görsel iletimi düşük SNR altında tamamen çöktü (ACK: OK gönderildi).",
                    fg=C_ERR,
                )
            else:
                self._clear_cliff()
                self.img_frame.pack(fill="x")
                # NEAREST: küçültürken gürültüyü ortalayıp gizlemesin (bozulma gerçekçi görünsün)
                img_obj.thumbnail((720, 290), Image.Resampling.NEAREST)
                self._tk_img = ImageTk.PhotoImage(img_obj)
                self.lbl_img.configure(image=self._tk_img)

                if m.get("sha_ok"):
                    self.m_sem[1].configure(text="%100 (Piksel Birebir)", fg=C_TEXT)
                else:
                    sim = m["semantic_similarity"]
                    self.m_sem[1].configure(
                        text=f"%{sim:.2f}  (Canlı CLIPScore — gürültülü görsel)",
                        fg=C_TEXT if sim >= 80 else (C_IMG if sim >= 50 else C_ERR),
                    )
                self.m_ref_title.configure(text="PSNR (dB) — Gürültülü ↔ Temiz Piksel")
                if "psnr_db" in m and m["psnr_db"] is None:
                    self.m_ref[1].configure(text="∞ (kayıpsız)", fg=C_TEXT)
                elif m.get("psnr_db") is not None:
                    psnr = m["psnr_db"]
                    self.m_ref[1].configure(
                        text=f"{psnr:.2f} dB", fg=C_TEXT if psnr >= 30 else (C_IMG if psnr >= 15 else C_ERR)
                    )
                else:
                    self.m_ref[1].configure(text="N/A", fg=MUTED)
                coz = m.get("rx_cozunurluk") or [0, 0]
                ber_i = float(ch.get("ber", 0.0)) * 100.0
                adj = "  |  ⚠ payload uzunluğu düzeltildi" if m.get("length_adjusted") else ""
                self.info.configure(
                    text=f"{m['durum']}  |  {coz[0]}x{coz[1]}  |  BER: %{ber_i:.2f}{adj}", fg=MUTED
                )

        self.m_bw[1].configure(text=f"%{m['bant_tasarrufu_yuzde']:.2f}", fg=FG)
        self.m_cr[1].configure(
            text=(
                f"{m['orijinal_bayt']:,} → {m['iletilen_bayt']:,} B\n"
                f"{m['orijinal_bit']:,} → {m['iletilen_bit']:,} bit  ({m['sikistirma_orani']}x)"
            ),
            fg=FG,
        )

        ber_pct = float(ch.get("ber", 0.0)) * 100.0
        self.status.configure(
            fg=C_ERR if decode_failed else FG,
            text=(
                f"#{self.n_rx} {addr[0]}:{addr[1]} → {m['transmission_mode']} | "
                f"ACK: OK ({m['received_bytes']} B yük) | "
                f"{ch.get('mode', 'Bypass')} BER: %{ber_pct:.2f} ({ch.get('bit_errors', 0)}/{ch.get('total_bits', 0)} bit)"
            ),
        )

    # ── Arka Plan Ön-Yükleme ve Kuyruk ─────────────────────────
    def _preload(self):
        try:
            self.q.put(("status", "Modeller yükleniyor (CLIP + RAG)…", None, None))
            core.get_clip()
            core.get_rag_meta()
            self.q.put(("preloaded", None, None, None))
        except Exception as e:
            self.q.put(("status", f"ERROR: model yüklenemedi — {e}", None, None))

    def _poll(self):
        try:
            while True:
                kind, a, b, c = self.q.get_nowait()
                if kind == "status":
                    ok = a.startswith("LISTENING")
                    err = a.startswith("ERROR")
                    if ok or err or a == "STOPPED":
                        self.lbl_listen.configure(
                            text="● " + a, fg=C_TEXT if ok else (C_ERR if err else C_IMG)
                        )
                    self.status.configure(text=a, fg=C_ERR if err else MUTED)
                elif kind == "preloaded":
                    self.status.configure(text="Modeller hazır — paket bekleniyor.", fg=MUTED)
                elif kind == "rx":
                    if b:
                        self.status.configure(
                            text=f"❌ {c[0]}:{c[1]} paketi reddedildi (ACK: ERROR): {b}", fg=C_ERR
                        )
                    else:
                        self._render(a, c)
        except queue.Empty:
            pass
        self.root.after(100, self._poll)

    def _close(self):
        self.stop.set()
        self.root.destroy()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Semantic Decoder (Rx) with RF Channel Metrics & Cliff Effect Guard")
    ap.add_argument("--host", default="0.0.0.0", help="Dinlenecek arayüz (varsayılan 0.0.0.0 = tüm arayüzler)")
    ap.add_argument("--port", type=int, default=core.DEFAULT_PORT, help="Dinlenecek TCP portu (varsayılan 5050)")
    a = ap.parse_args()

    root = tk.Tk()
    DecoderApp(root, a.host, a.port)
    root.mainloop()
