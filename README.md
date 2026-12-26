# Semantic-Communication

Anlamsal (semantik) haberleşme ve RAG (Retrieval-Augmented Generation) tabanlı vektör veritabanı yapısını bir araya getiren, TCP üzerinden çalışan uçtan uca iletim ve alım (Tx/Rx) uygulaması.

## Öne Çıkan Özellikler

* **Bağımsız Tx/Rx Mimarisi:** `encoder.py` (verici) ve `decoder.py` (alıcı) ile TCP soketleri üzerinden (`0.0.0.0:5050`) haberleşen modüler yapı.
* **Gürültüye Dayanıklı İletim:** Korumalı başlık yapısı, gürültülü ham payload işleme ve gürültüye dayanıklı UTF-8 çözümü.
* **Görsel Cliff Effect Koruması:** Bozuk JPEG/PNG akışlarında çökmeden çalışan hata toleranslı alıcı tasarımı.
* **Canlı Performans Takibi (GUI):** `decoder.py` üzerinde `Tkinter` tabanlı arayüz ile Kanal & BER (Bit Error Rate) kartı ve canlı **CLIPScore** ölçümü.
* **Kalıcı RAG Vektör Veritabanı:** Semantik verilerin vektörel olarak gömülüp saklanmasını ve optimize edilmesini sağlayan yerel veritabanı (`rag_veritabani/`).
* **Çapraz Platform Desteği:** Windows ve Linux Mint (Python 3.10–3.12+) ile uyumlu.

## Dosya Yapısı

```text
Semantic-Communication/
├── encoder.py                     # Verici (Tx) uygulaması ve semantik kodlama akışı
├── channel.py                     # Haberleşme kanalı simülasyonu ve gürültü/hata modellemesi
├── decoder.py                     # Alıcı (Rx) GUI uygulaması ve TCP sunucusu
├── semantic_core.py               # Çekirdek semantik haberleşme fonksiyonları ve ortak yardımcılar
├── rag_vektorel_gomme_kalici.py   # Kalıcı vektörel gömme ve RAG veritabanı oluşturma betiği
├── optimize_rag_veritabani.py     # RAG veritabanı optimizasyon betiği
├── rag_veritabani/                # Kayıtlı vektör veritabanı dosyaları
├── alinan_gorseller/              # Alıcı tarafında alınan/kaydedilen örnek görseller
├── requirements.txt               # Proje bağımlılıkları
├── .gitignore                     # Git tarafından hariç tutulan dosya/klasör tanımları
└── LICENSE                        # MIT Lisansı
