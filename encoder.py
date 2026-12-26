# ============================================================
# ENCODER (Tx) — Bağımsız GUI Uygulaması / TCP İstemci
#   • RAG + CLIP Benzerlik Analizi ve Eşik Kapısı (Varsayılan %70.0)
#   • RF Kanal Emülatörü (USRP Simülasyonu: Bypass / AWGN / Rayleigh / Rician)
#   • Windows ve Linux Mint (Python 3.10–3.12+) tam uyumlu
# Çalıştır:  python encoder.py [--host 127.0.0.1] [--port 5050]
# ============================================================
from __future__ import annotations

import sys
import queue
import argparse
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

from PIL import ImageTk

import channel
import semantic_core as core

BG, FG, CARD, BORDER = "#0f172a", "#e2e8f0", "#1e293b", "#334155"
MUTED, DIM = "#94a3b8", "#64748b"
C_TEXT, C_IMG, C_ERR, C_ACCENT = "#22c55e", "#f59e0b", "#ef4444", "#38bdf8"

FONT_UI = "Segoe UI" if sys.platform.startswith("win") else "DejaVu Sans"
FONT_MONO = "Consolas" if sys.platform.startswith("win") else "DejaVu Sans Mono"


class EncoderApp:
    def __init__(self, root: tk.Tk, default_host: str = core.DEFAULT_HOST, default_port: int = core.DEFAULT_PORT):
        self.root = root
        self.default_host = default_host
        self.default_port = default_port
        self.q: "queue.Queue" = queue.Queue()
        self.analysis = None
        self.summary_info = None  # VLM özeti önbelleği (slider değişiminde yeniden üretilmez)
        self._tk_img = None

        root.title("Semantic Communication — ENCODER (Tx)")
        root.configure(bg=BG)
        root.geometry("760x880")
        root.minsize(660, 740)
        self._configure_styles()
        self._build()
        self._on_channel_mode_change()

        root.after(100, self._poll)
        threading.Thread(target=self._preload, daemon=True).start()

    def _configure_styles(self):
        self.root.option_add("*TCombobox*Listbox*Background", CARD)
        self.root.option_add("*TCombobox*Listbox*Foreground", FG)
        self.root.option_add("*TCombobox*Listbox*selectBackground", "#2563eb")
        self.root.option_add("*TCombobox*Listbox*selectForeground", "#ffffff")

        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure(
            "Dark.TCombobox",
            fieldbackground=CARD,
            background=BORDER,
            foreground=FG,
            arrowcolor=FG,
            bordercolor=BORDER,
            lightcolor=CARD,
            darkcolor=CARD,
            padding=4,
        )
        style.map(
            "Dark.TCombobox",
            fieldbackground=[("readonly", CARD), ("disabled", "#131c2e")],
            foreground=[("readonly", FG), ("disabled", DIM)],
            background=[("readonly", BORDER), ("disabled", "#131c2e")],
            arrowcolor=[("readonly", FG), ("disabled", DIM)],
        )

    def _card(self, parent, title, val_size=14):
        f = tk.Frame(parent, bg=CARD, highlightbackground=BORDER, highlightthickness=1)
        tk.Label(f, text=title, bg=CARD, fg=MUTED, font=(FONT_UI, 9)).pack(anchor="w", padx=8, pady=(5, 0))
        v = tk.Label(f, text="—", bg=CARD, fg=FG, font=(FONT_UI, val_size, "bold"))
        v.pack(anchor="w", padx=8, pady=(0, 5))
        return f, v

    def _build(self):
        r = self.root

        # ── Üst Başlık + Hedef IP / Port + Görsel Seç ──────────
        hdr = tk.Frame(r, bg=BG)
        hdr.pack(fill="x", padx=12, pady=(8, 4))
        tk.Label(hdr, text="📤 ENCODER (Tx)", bg=BG, fg=FG, font=(FONT_UI, 14, "bold")).pack(side="left")

        net = tk.Frame(r, bg=BG)
        net.pack(fill="x", padx=12, pady=(0, 4))
        tk.Label(net, text="Target IP:", bg=BG, fg=MUTED, font=(FONT_UI, 9)).pack(side="left")
        self.e_ip = tk.Entry(
            net, width=15, bg=CARD, fg=FG, insertbackground=FG, relief="flat",
            font=(FONT_MONO, 10), highlightbackground=BORDER, highlightthickness=1,
        )
        self.e_ip.insert(0, self.default_host)
        self.e_ip.pack(side="left", padx=(4, 10), ipady=2)

        tk.Label(net, text="Port:", bg=BG, fg=MUTED, font=(FONT_UI, 9)).pack(side="left")
        self.e_port = tk.Entry(
            net, width=7, bg=CARD, fg=FG, insertbackground=FG, relief="flat",
            font=(FONT_MONO, 10), highlightbackground=BORDER, highlightthickness=1,
        )
        self.e_port.insert(0, str(self.default_port))
        self.e_port.pack(side="left", padx=(4, 12), ipady=2)

        self.btn_open = tk.Button(
            net, text="🖼  Görsel Yükle", command=self._pick,
            bg="#3b82f6", fg="white", activebackground="#2563eb", activeforeground="white",
            relief="flat", font=(FONT_UI, 9, "bold"), padx=10, pady=3, cursor="hand2",
        )
        self.btn_open.pack(side="right")

        # ── Görsel Önizleme ────────────────────────────────────
        self.img_box = tk.Frame(r, bg=CARD, highlightbackground=BORDER, highlightthickness=1, height=205)
        self.img_box.pack(fill="x", padx=12, pady=4)
        self.img_box.pack_propagate(False)
        self.lbl_img = tk.Label(self.img_box, text="(görsel yüklenmedi)", bg=CARD, fg=DIM, font=(FONT_UI, 10))
        self.lbl_img.pack(expand=True, fill="both")

        # ── RAG Skor + Aktif Mod Kartları ──────────────────────
        row = tk.Frame(r, bg=BG)
        row.pack(fill="x", padx=12, pady=3)
        k1, self.v_score = self._card(row, "RAG Similarity Score")
        k1.pack(side="left", fill="both", expand=True, padx=(0, 4))
        k2, self.v_mode = self._card(row, "Active Mode", val_size=12)
        k2.pack(side="left", fill="both", expand=True, padx=(4, 0))

        # ── RAG Benzerlik Eşiği Slider (Varsayılan %70.0) ──────
        thr_frame = tk.Frame(r, bg=BG)
        thr_frame.pack(fill="x", padx=12, pady=(4, 2))
        thr_hdr = tk.Frame(thr_frame, bg=BG)
        thr_hdr.pack(fill="x")
        tk.Label(thr_hdr, text="RAG Similarity Threshold (%)", bg=BG, fg=FG, font=(FONT_UI, 9, "bold")).pack(side="left")
        self.lbl_thr_val = tk.Label(thr_hdr, text=f"%{core.DEFAULT_THRESHOLD:.1f}", bg=BG, fg=C_ACCENT, font=(FONT_MONO, 10, "bold"))
        self.lbl_thr_val.pack(side="right")

        self.thr = tk.DoubleVar(value=core.DEFAULT_THRESHOLD)
        tk.Scale(
            thr_frame, from_=0.0, to=100.0, resolution=0.5, orient="horizontal",
            variable=self.thr, showvalue=False, command=self._on_threshold_change,
            bg=BG, fg=FG, highlightthickness=0, troughcolor=CARD, activebackground=C_ACCENT,
        ).pack(fill="x")

        # ── RF Kanal Emülatörü (USRP Simülasyonu) Paneli ───────
        rf = tk.Frame(r, bg=CARD, highlightbackground=BORDER, highlightthickness=1)
        rf.pack(fill="x", padx=12, pady=5)

        rf_title_row = tk.Frame(rf, bg=CARD)
        rf_title_row.pack(fill="x", padx=10, pady=(6, 4))
        tk.Label(
            rf_title_row, text="📡 RF Kanal Emülatörü (USRP Simülasyonu)",
            bg=CARD, fg=C_ACCENT, font=(FONT_UI, 10, "bold"),
        ).pack(side="left")
        self.lbl_rf_summary = tk.Label(
            rf_title_row, text="Bypass (Kayıpsız)", bg=CARD, fg=MUTED, font=(FONT_MONO, 9)
        )
        self.lbl_rf_summary.pack(side="right")

        # Satır 1: Kanal Modu dropdown + Fading Blok Boyutu dropdown
        rf_row1 = tk.Frame(rf, bg=CARD)
        rf_row1.pack(fill="x", padx=10, pady=(0, 4))

        tk.Label(rf_row1, text="Kanal Modu:", bg=CARD, fg=FG, font=(FONT_UI, 9)).pack(side="left")
        self.ch_mode_var = tk.StringVar(value=channel.DEFAULT_CHANNEL_MODE)
        self.cb_mode = ttk.Combobox(
            rf_row1, textvariable=self.ch_mode_var, values=list(channel.CHANNEL_MODES),
            state="readonly", width=19, style="Dark.TCombobox", font=(FONT_UI, 9),
        )
        self.cb_mode.pack(side="left", padx=(6, 18))
        self.cb_mode.bind("<<ComboboxSelected>>", self._on_channel_mode_change)

        self.lbl_blk_title = tk.Label(rf_row1, text="Fading Blok Boyutu (bit):", bg=CARD, fg=DIM, font=(FONT_UI, 9))
        self.lbl_blk_title.pack(side="left")
        self.blk_var = tk.StringVar(value=str(channel.DEFAULT_BLOCK_SIZE))
        self.cb_blk = ttk.Combobox(
            rf_row1, textvariable=self.blk_var, values=[str(b) for b in channel.BLOCK_SIZES],
            state="disabled", width=7, style="Dark.TCombobox", font=(FONT_MONO, 9),
        )
        self.cb_blk.pack(side="left", padx=(6, 0))
        self.cb_blk.bind("<<ComboboxSelected>>", self._on_rf_param_change)

        # Satır 2: SNR (dB) Slider + Rician K-Faktörü (dB) Slider (2 sütun)
        rf_row2 = tk.Frame(rf, bg=CARD)
        rf_row2.pack(fill="x", padx=10, pady=(2, 8))
        rf_row2.columnconfigure((0, 1), weight=1, uniform="rf")

        # Sol sütun: SNR (dB) [-5.0 .. +20.0]
        snr_col = tk.Frame(rf_row2, bg=CARD)
        snr_col.grid(row=0, column=0, sticky="ew", padx=(0, 8))
        snr_hdr = tk.Frame(snr_col, bg=CARD)
        snr_hdr.pack(fill="x")
        tk.Label(snr_hdr, text="SNR (Eb/N0):", bg=CARD, fg=FG, font=(FONT_UI, 9)).pack(side="left")
        self.lbl_snr_val = tk.Label(snr_hdr, text="+10.0 dB", bg=CARD, fg=C_TEXT, font=(FONT_MONO, 9, "bold"))
        self.lbl_snr_val.pack(side="right")

        self.snr_var = tk.DoubleVar(value=channel.DEFAULT_SNR_DB)
        self.sld_snr = tk.Scale(
            snr_col, from_=-5.0, to=20.0, resolution=0.5, orient="horizontal",
            variable=self.snr_var, showvalue=False, command=self._on_rf_param_change,
            bg=CARD, fg=FG, highlightthickness=0, troughcolor=BG, activebackground=C_ACCENT,
        )
        self.sld_snr.pack(fill="x")

        # Sağ sütun: Rician K-Faktörü (dB) [0.0 .. +10.0]
        k_col = tk.Frame(rf_row2, bg=CARD)
        k_col.grid(row=0, column=1, sticky="ew", padx=(8, 0))
        k_hdr = tk.Frame(k_col, bg=CARD)
        k_hdr.pack(fill="x")
        self.lbl_k_title = tk.Label(k_hdr, text="Rician K-Faktörü:", bg=CARD, fg=DIM, font=(FONT_UI, 9))
        self.lbl_k_title.pack(side="left")
        self.lbl_k_val = tk.Label(k_hdr, text="3.0 dB", bg=CARD, fg=DIM, font=(FONT_MONO, 9, "bold"))
        self.lbl_k_val.pack(side="right")

        self.k_var = tk.DoubleVar(value=channel.DEFAULT_K_FACTOR_DB)
        self.sld_k = tk.Scale(
            k_col, from_=0.0, to=10.0, resolution=0.5, orient="horizontal",
            variable=self.k_var, showvalue=False, command=self._on_rf_param_change,
            bg=CARD, fg=DIM, highlightthickness=0, troughcolor=BG, state="disabled",
        )
        self.sld_k.pack(fill="x")

        # ── LLM/VLM Metin Özeti ────────────────────────────────
        tk.Label(r, text="LLM/VLM Text Summary (Temiz Verici Özeti)", bg=BG, fg=FG, font=(FONT_UI, 9, "bold")).pack(
            anchor="w", padx=12, pady=(4, 0)
        )
        self.txt = tk.Text(
            r, height=4, wrap="word", bg=CARD, fg=FG, relief="flat", state="disabled",
            font=(FONT_UI, 10), padx=8, pady=6, highlightbackground=BORDER, highlightthickness=1,
        )
        self.txt.pack(fill="x", padx=12, pady=2)

        # ── Gönder Butonu ──────────────────────────────────────
        self.btn_send = tk.Button(
            r, text="📡 Dekodere Gönder", command=self._send, state="disabled",
            bg=C_TEXT, fg="white", activebackground="#16a34a", activeforeground="white",
            disabledforeground="#94a3b8", relief="flat", font=(FONT_UI, 11, "bold"), pady=6, cursor="hand2",
        )
        self.btn_send.pack(fill="x", padx=12, pady=(6, 8))

        # ── Alt Durum Çubuğu ───────────────────────────────────
        self.status = tk.Label(
            r, text="Hazır.", bg=CARD, fg=MUTED, anchor="w", padx=10, pady=5,
            font=(FONT_UI, 9), wraplength=730, justify="left",
        )
        self.status.pack(side="bottom", fill="x")

    # ── RF Kontrol Etkileşimleri ───────────────────────────────
    def _on_channel_mode_change(self, _event=None):
        try:
            self.cb_mode.selection_clear()
        except Exception:
            pass
        mode = self.ch_mode_var.get()
        is_rician = mode == "Rician"
        is_fading = mode in ("Rayleigh", "Rician")
        is_gr = mode == channel.MODE_GNURADIO

        # GNU Radio modunda Python SNR kaydırıcısı devre dışı: gürültü GRC'deki noise_volt ile canlı ayarlanır
        self.sld_snr.configure(state="disabled" if is_gr else "normal", fg=DIM if is_gr else FG)

        # Rician K-Faktörü yalnızca Rician seçiliyken aktif
        self.sld_k.configure(state="normal" if is_rician else "disabled", fg=FG if is_rician else DIM)
        self.lbl_k_title.configure(fg=FG if is_rician else DIM)
        self.lbl_k_val.configure(fg=C_ACCENT if is_rician else DIM)

        # Fading Blok Boyutu yalnızca Rayleigh veya Rician seçiliyken aktif
        self.cb_blk.configure(state="readonly" if is_fading else "disabled")
        self.lbl_blk_title.configure(fg=FG if is_fading else DIM)

        self._on_rf_param_change()

    def _on_rf_param_change(self, _val=None):
        try:
            self.cb_blk.selection_clear()
        except Exception:
            pass
        mode = self.ch_mode_var.get()
        snr = float(self.snr_var.get())
        k_db = float(self.k_var.get())
        blk = int(self.blk_var.get())

        snr_col = C_TEXT if snr >= 8.0 else (C_IMG if snr >= 0.0 else C_ERR)
        if mode == channel.MODE_GNURADIO:
            self.lbl_snr_val.configure(text="GRC noise_volt ile kontrol", fg=C_ACCENT)
        else:
            self.lbl_snr_val.configure(text=f"{snr:+.1f} dB", fg=DIM if mode == "Bypass" else snr_col)
        self.lbl_k_val.configure(text=f"{k_db:.1f} dB")

        if mode == "Bypass":
            ozet = "Bypass (Gürültüsüz / BER=0)"
        elif mode == channel.MODE_GNURADIO:
            ozet = "GNU Radio (ZMQ SDR) | SNR/K devre dışı → GRC QT'de noise_volt"
        elif mode == "AWGN":
            ozet = f"AWGN | SNR {snr:+.1f} dB"
        elif mode == "Rayleigh":
            ozet = f"Rayleigh NLoS | SNR {snr:+.1f} dB | {blk} bit/blok"
        else:
            ozet = f"Rician LoS | SNR {snr:+.1f} dB | K={k_db:.1f} dB | {blk} bit/blok"
        self.lbl_rf_summary.configure(text=ozet)

    def _get_channel_cfg(self) -> dict:
        return {
            "mode": self.ch_mode_var.get(),
            "snr_db": float(self.snr_var.get()),
            "k_factor_db": float(self.k_var.get()),
            "block_size": int(self.blk_var.get()),
        }

    def _on_threshold_change(self, _val=None):
        self.lbl_thr_val.configure(text=f"%{float(self.thr.get()):.1f}")
        self._refresh_mode()

    def _set_status(self, t: str, color: str = MUTED):
        self.status.configure(text=t, fg=color)

    def _set_summary(self, t: str):
        self.txt.configure(state="normal")
        self.txt.delete("1.0", "end")
        self.txt.insert("1.0", t)
        self.txt.configure(state="disabled")

    # ── Model Ön Yüklemesi (Arka Plan) ─────────────────────────
    def _preload(self):
        self.q.put(("status", "Modeller yükleniyor (CLIP + FAISS + RAG)…", None))
        try:
            core.get_encoder_ctx()
            self.q.put(("status", "Modeller hazır. Bir görsel yükleyin.", None))
        except Exception as e:
            self.q.put(("status", f"❌ Model yükleme hatası: {e}", C_ERR))

    # ── Görsel Seç + Analiz ────────────────────────────────────
    def _pick(self):
        path = filedialog.askopenfilename(
            filetypes=[("Resim Dosyaları", "*.jpg *.jpeg *.png *.webp *.bmp"), ("Tüm Dosyalar", "*.*")]
        )
        if not path:
            return
        self.summary_info = None
        self.analysis = None
        self.btn_send.configure(state="disabled")
        self._set_summary("")
        self._set_status("RAG benzerlik analizi çalışıyor…")

        def work():
            try:
                self.q.put(("analysis", core.analyze_image(path), None))
            except Exception as e:
                self.q.put(("analysis", None, f"{type(e).__name__}: {e}"))

        threading.Thread(target=work, daemon=True).start()

    def _refresh_mode(self):
        if self.analysis is None:
            return
        score, thr = self.analysis["rag_similarity_score"], float(self.thr.get())
        mode = core.decide_mode(score, thr)
        self.v_score.configure(text=f"%{score:.2f}")
        self.v_mode.configure(text=mode, fg=C_TEXT if mode == core.MOD_TEXT else C_IMG)

        if mode == core.MOD_TEXT:
            if self.summary_info is None:
                self._set_summary("VLM özeti üretiliyor…")
                self.btn_send.configure(state="disabled")
                a = self.analysis

                def work():
                    try:
                        self.q.put(("summary", core.vlm_summarize(a["img"], a["rag_kayit"]), a))
                    except Exception as e:
                        self.q.put(("summary_err", f"{type(e).__name__}: {e}", a))

                threading.Thread(target=work, daemon=True).start()
            else:
                self._set_summary(self.summary_info["ozet"])
                self.btn_send.configure(state="normal")
        else:
            self._set_summary("(Skor eşiğin altında — özet üretilmez; sıkıştırılmamış ham RGB piksel baytları "
                              "(en uzun kenar ≤ 512 px) RF kanalından iletilecek)")
            self.btn_send.configure(state="normal")

    # ── Gönder ─────────────────────────────────────────────────
    def _send(self):
        if self.analysis is None:
            return
        host = self.e_ip.get().strip()
        try:
            port = int(self.e_port.get().strip())
        except ValueError:
            messagebox.showerror("Hata", "Port geçerli bir tam sayı olmalı.")
            return

        a = self.analysis
        thr = float(self.thr.get())
        info = self.summary_info
        ch_cfg = self._get_channel_cfg()

        self.btn_send.configure(state="disabled")
        if ch_cfg["mode"] == channel.MODE_GNURADIO:
            self._set_status(
                "GNU Radio SDR kanalından geçiriliyor... (Throttle 100 kB/s — görsel için ~5–10 sn sürebilir)", C_ACCENT
            )
        else:
            self._set_status(
                f"RF Kanal ({ch_cfg['mode']}) uygulanıp {host}:{port} adresine gönderiliyor…"
            )

        def work():
            try:
                mode = core.decide_mode(a["rag_similarity_score"], thr)
                header, noisy_payload, enc_meta = core.build_packet(
                    a, thr, info if mode == core.MOD_TEXT else None, channel_cfg=ch_cfg
                )
                ack = core.transmit_packet(header, noisy_payload, host, port)
                self.q.put(("sent", (header, len(noisy_payload), ack, host, port, enc_meta["channel_stats"]), None))
            except Exception as e:
                # GNU Radio hataları zaten kullanıcı dostu Türkçe mesaj taşır
                msg = str(e) if isinstance(e, channel.GnuRadioZmqError) else f"{type(e).__name__}: {e}"
                self.q.put(("sent", None, msg))

        threading.Thread(target=work, daemon=True).start()

    # ── Thread → UI Kuyruğu ────────────────────────────────────
    def _poll(self):
        try:
            while True:
                kind, data, extra = self.q.get_nowait()
                if kind == "status":
                    self._set_status(data, extra or MUTED)
                elif kind == "analysis":
                    if extra:
                        self._set_status(f"❌ Analiz hatası: {extra}", C_ERR)
                    else:
                        self.analysis = data
                        im = data["img"].copy()
                        im.thumbnail((700, 195))
                        self._tk_img = ImageTk.PhotoImage(im)
                        self.lbl_img.configure(image=self._tk_img, text="")
                        self._set_status(
                            f"Analiz tamam — Top-1 %{data['rag_top1_sim']*100:.1f} | "
                            f"Top-3 %{data['rag_top3_sim']*100:.1f} | Orijinal {data['ham_bayt']} B"
                        )
                        self._refresh_mode()
                elif kind == "summary":
                    if extra is self.analysis:
                        self.summary_info = data
                        self._refresh_mode()
                elif kind == "summary_err":
                    if extra is self.analysis:
                        self._set_summary(f"❌ VLM hatası: {data}")
                        self._set_status("❌ VLM özeti üretilemedi (sessiz geri düşüş yok).", C_ERR)
                elif kind == "sent":
                    self.btn_send.configure(state="normal")
                    if extra:
                        self._set_status(f"❌ Gönderim hatası: {extra}", C_ERR)
                    else:
                        header, n_bytes, ack, host, port, ch_stats = data
                        ber_pct = ch_stats["ber"] * 100.0
                        ber_str = f"BER: {ber_pct:.2f}% ({ch_stats['bit_errors']}/{ch_stats['total_bits']} bit)"
                        if ack.get("ack") == "OK":
                            byte_ok = "✓" if ack.get("received_bytes") == n_bytes else f"⚠ ({n_bytes}B)"
                            cliff_note = " | ⚠ Rx: Cliff Effect (Görsel Çözülemedi)" if ack.get("decode_failed") else ""
                            col = C_IMG if ack.get("decode_failed") else C_TEXT
                            self._set_status(
                                f"✅ ACK: OK | {ber_str} | {ch_stats['mode']} | {ack.get('transmission_mode')} | "
                                f"{ack.get('received_bytes')} B {byte_ok} ({host}:{port}) | "
                                f"Rx benzerlik: %{ack.get('semantic_similarity')} | "
                                f"Tasarruf: %{ack.get('bandwidth_saving')}{cliff_note}",
                                col,
                            )
                        else:
                            self._set_status(
                                f"❌ Decoder reddetti (ACK: {ack.get('ack')}): {ack.get('error')} | {ber_str}",
                                C_ERR,
                            )
        except queue.Empty:
            pass
        self.root.after(100, self._poll)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Semantic Encoder (Tx) with RF Channel Emulator")
    ap.add_argument("--host", default=core.DEFAULT_HOST, help="Varsayılan Hedef Dekoder IP adresi")
    ap.add_argument("--port", type=int, default=core.DEFAULT_PORT, help="Varsayılan Hedef Dekoder TCP portu")
    args = ap.parse_args()

    root = tk.Tk()
    EncoderApp(root, default_host=args.host, default_port=args.port)
    root.mainloop()
