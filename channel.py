# ============================================================
# RF CHANNEL EMULATOR (channel.py) — NumPy-Only, USRP/SDR-Ready
# Temel bant (baseband) BPSK fiziksel katman bozucu emülatörü:
#   • Bypass   : Kayıpsız doğrudan geçiş (BER = 0)
#   • AWGN     : Gerçek değerli Gauss gürültüsü (Eb/N0 tabanlı)
#   • Rayleigh : Kompleks temel bant blok sönümleme (NLoS, CN(0,1)) + eşevreli denkleştirme
#   • Rician   : Kompleks temel bant blok sönümleme (LoS, K-faktörü) + eşevreli denkleştirme
# Bu modül semantik katmandan tamamen izoledir; ileride doğrudan
# GNU Radio / UHD USRP arayüzü ile değiştirilebilir.
# ============================================================
from __future__ import annotations

import threading
import time

import numpy as np

MODE_GNURADIO: str = "GNU Radio (ZMQ SDR)"
MODE_GNURADIO_KEY: str = "GNU_RADIO_ZMQ"  # kod/CLI için takma ad (alias)

CHANNEL_MODES: tuple[str, ...] = ("Bypass", "AWGN", "Rayleigh", "Rician", MODE_GNURADIO)
BLOCK_SIZES: tuple[int, ...] = (32, 64, 128)
SDR_TRAIN_BYTES = b"\x55" * 256                       # 2048 bit kilitlenme (Symbol Sync + Costas)
SDR_SYNC_WORD   = b"\x1A\xCF\xFC\x1D\xA3\x5C\x7E\x9B" # 64 bit hizalama imzası
SDR_TAIL_BYTES  = b"\x55" * 256                       # 2048 bit filtre boşaltma (timeout önler)
_SYNC_BIPOLAR   = np.unpackbits(np.frombuffer(SDR_SYNC_WORD, dtype=np.uint8)).astype(np.int16) * 2 - 1


def sdr_wrap_frame(payload: bytes) -> bytes:
    return SDR_TRAIN_BYTES + SDR_SYNC_WORD + payload + SDR_TAIL_BYTES


def sdr_align_payload(rx_bytes: bytes, expected_len: int) -> bytes:
    rx_bits = np.unpackbits(np.frombuffer(rx_bytes, dtype=np.uint8))
    search_len = min(len(rx_bits), 16384)  # İlk 2048 baytta imzayı ara
    rx_bipolar = rx_bits[:search_len].astype(np.int16) * 2 - 1

    corr = np.correlate(rx_bipolar, _SYNC_BIPOLAR, mode="valid")
    start_bit = int(np.argmax(corr)) + len(_SYNC_BIPOLAR)
    need_bits = expected_len * 8

    aligned_bits = rx_bits[start_bit : start_bit + need_bits]
    if len(aligned_bits) < need_bits:
        aligned_bits = np.pad(aligned_bits, (0, need_bits - len(aligned_bits)))
    return np.packbits(aligned_bits).tobytes()

DEFAULT_CHANNEL_MODE: str = "Bypass"
DEFAULT_SNR_DB: float = 10.0
DEFAULT_K_FACTOR_DB: float = 3.0
DEFAULT_BLOCK_SIZE: int = 64

# ── GNU Radio (ZMQ SDR) köprüsü sabitleri (.grc dosyasıyla birebir) ──────────
GR_TX_ENDPOINT: str = "tcp://192.168.1.110:5555"  # Python PUSH.connect -> GRC "ZMQ PULL Source" (Bind)
GR_RX_ENDPOINT: str = "tcp://192.168.1.110:5556"  # Python PULL.connect -> GRC "ZMQ PUSH Sink"  (Bind)

GR_CHUNK_BYTES: int = 4096
GR_PAD_LEN: int = 8192            # GNU Radio iç tamponlarını itmek için sıfır dolgu
GR_RATE_BPS: float = 100e3        # GRC Throttle (bayt/sn)
GR_MIN_TIMEOUT_S: float = 20.0
GR_CONNECT_WAIT_S: float = 1.5
GR_DRAIN_IDLE_MS: int = 300

GR_MSG_NOT_RESPONDING: str = (
    "GNU Radio ZMQ yanıt vermedi. GRC'de Play (F6) butonunun açık olduğundan emin olun."
)


class GnuRadioZmqError(RuntimeError):
    """GNU Radio akış grafiği yanıt vermediğinde / ZMQ hatasında fırlatılır (kullanıcı dostu mesaj)."""


def apply_rf_channel(
    payload_bytes: bytes,
    mode: str,
    snr_db: float,
    k_factor_db: float = DEFAULT_K_FACTOR_DB,
    block_size: int = DEFAULT_BLOCK_SIZE,
    *,
    seed: int | None = None,
) -> tuple[bytes, dict]:
    """Ham payload baytlarına BPSK tabanlı RF kanal bozulması uygular.

    Parametreler:
        payload_bytes : Yalnızca ham yük baytları (korumalı başlık HARİÇ).
        mode          : "Bypass" | "AWGN" | "Rayleigh" | "Rician" | "GNU Radio (ZMQ SDR)"
        snr_db        : Bit başına sinyal-gürültü oranı Eb/N0 (dB). GNU Radio modunda YOK SAYILIR
                        (gürültü GRC'deki noise_volt ile canlı kontrol edilir).
        k_factor_db   : Rician LoS/NLoS güç oranı K (dB)
        block_size    : Blok sönümleme boyutu (bit cinsinden, örn. 32/64/128)
        seed          : Tekrarlanabilir testler için opsiyonel rastgele tohum

    Döner:
        (corrupted_bytes, stats_dict)
    """
    if not isinstance(payload_bytes, (bytes, bytearray, memoryview)):
        raise TypeError(f"payload_bytes bytes benzeri olmalı, alınan: {type(payload_bytes).__name__}")
    if mode == MODE_GNURADIO_KEY:
        mode = MODE_GNURADIO
    if mode not in CHANNEL_MODES:
        raise ValueError(f"Geçersiz kanal modu: {mode!r}. Desteklenenler: {CHANNEL_MODES}")

    block_size = int(block_size)
    if block_size <= 0:
        raise ValueError(f"block_size pozitif tam sayı olmalı, alınan: {block_size}")

    snr_db = float(snr_db)
    k_factor_db = float(k_factor_db)
    raw = bytes(payload_bytes)
    total_bits = len(raw) * 8

    if mode == MODE_GNURADIO and total_bits > 0:
        noisy, gr_info = gnuradio_zmq_transfer(raw)
        tx_bits = np.unpackbits(np.frombuffer(raw, dtype=np.uint8))
        rx_bits = np.unpackbits(np.frombuffer(noisy, dtype=np.uint8))
        bit_errors = int(np.count_nonzero(tx_bits ^ rx_bits))
        return noisy, {
            "mode": MODE_GNURADIO,
            "snr_db": None,          # Python tarafında SNR yok; GRC noise_volt belirler
            "k_factor_db": None,
            "block_size": block_size,
            "bit_errors": bit_errors,
            "total_bits": total_bits,
            "ber": float(bit_errors / total_bits),
            "backend": "gnuradio_zmq",
            **gr_info,
        }

    if total_bits == 0 or mode == "Bypass" or mode == MODE_GNURADIO:
        return raw, {
            "mode": mode,
            "snr_db": snr_db,
            "k_factor_db": k_factor_db,
            "block_size": block_size,
            "bit_errors": 0,
            "total_bits": total_bits,
            "ber": 0.0,
        }

    rng = np.random.default_rng(seed)
    tx_bits = np.unpackbits(np.frombuffer(raw, dtype=np.uint8))
    rx_bits = np.empty_like(tx_bits)

    # Eb = Es = 1.0 (BPSK: -1.0 / +1.0) -> N0/2 = 1 / (2 * Eb/N0)
    snr_linear = 10.0 ** (snr_db / 10.0)
    sigma = float(np.sqrt(1.0 / (2.0 * snr_linear)))

    k_linear = 10.0 ** (k_factor_db / 10.0)
    los_amp = float(np.sqrt(k_linear / (k_linear + 1.0)))
    nlos_amp = float(np.sqrt(1.0 / (k_linear + 1.0)))
    inv_sqrt2 = float(1.0 / np.sqrt(2.0))

    # Büyük görsellerde düşük RAM tüketimi için blok sınırlarına hizalı parçalı işleme
    blocks_per_chunk = max(1, (1 << 20) // block_size)
    chunk_bits_len = blocks_per_chunk * block_size

    for start in range(0, total_bits, chunk_bits_len):
        end = min(start + chunk_bits_len, total_bits)
        n = end - start
        # BPSK modülasyonu: 0 -> -1.0, 1 -> +1.0
        x = 2.0 * tx_bits[start:end].astype(np.float64) - 1.0

        if mode == "AWGN":
            y = x + rng.normal(0.0, sigma, size=n)
            rx_bits[start:end] = (y >= 0.0).astype(np.uint8)
        else:
            n_blocks = (n + block_size - 1) // block_size
            cn_01 = (rng.standard_normal(n_blocks) + 1j * rng.standard_normal(n_blocks)) * inv_sqrt2
            if mode == "Rayleigh":
                h_blocks = cn_01
            else:  # Rician
                h_blocks = los_amp + nlos_amp * cn_01

            h = np.repeat(h_blocks, block_size)[:n]
            # Kompleks AWGN: Re ve Im varyansı ayrı ayrı sigma^2 = N0/2 -> E[|n|^2] = N0
            noise = sigma * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
            y = h * x + noise
            # Eşevreli (coherent) denkleştirme: x_hat = Re(y * h* / (|h|^2 + 1e-12))
            x_hat = np.real(y * np.conj(h) / (np.abs(h) ** 2 + 1e-12))
            rx_bits[start:end] = (x_hat >= 0.0).astype(np.uint8)

    bit_errors = int(np.count_nonzero(tx_bits != rx_bits))
    corrupted_bytes = np.packbits(rx_bits).tobytes()
    ber = float(bit_errors / total_bits)

    stats = {
        "mode": mode,
        "snr_db": snr_db,
        "k_factor_db": k_factor_db,
        "block_size": block_size,
        "bit_errors": bit_errors,
        "total_bits": total_bits,
        "ber": ber,
    }
    return corrupted_bytes, stats


# ============================================================
# GNU RADIO (ZMQ SDR) KÖPRÜSÜ — pyzmq (yalnızca bu modda, tembel import)
#   Python  --PUSH.connect(5555)-->  [GRC: ZMQ PULL Source (bind)]
#           Unpack K Bits -> BPSK -> Channel Model(noise_volt) -> Slicer -> Pack K Bits
#   Python  <--PULL.connect(5556)--  [GRC: ZMQ PUSH Sink  (bind)]
# Yalnızca KORUMASIZ ham yük baytları buradan geçer; başlık/uzunluk önekleri asla.
# ============================================================
class GnuRadioZmqLink:
    """Kalıcı PUSH/PULL soket çifti. Hata/zaman aşımında soketler LINGER=0 ile kapatılıp yeniden kurulur
    (kuyrukta kalan bayatlamış baytlar böylece atılır)."""

    def __init__(self, tx_endpoint: str = GR_TX_ENDPOINT, rx_endpoint: str = GR_RX_ENDPOINT):
        self.tx_endpoint = tx_endpoint
        self.rx_endpoint = rx_endpoint
        self._lock = threading.Lock()
        self._push = None
        self._pull = None

    # ── Soket yaşam döngüsü ─────────────────────────────────
    @staticmethod
    def _import_zmq():
        try:
            import zmq  # type: ignore
        except ImportError as exc:
            raise GnuRadioZmqError("pyzmq kurulu değil. Kurulum: pip install pyzmq") from exc
        return zmq

    def close(self) -> None:
        for name in ("_push", "_pull"):
            sock = getattr(self, name)
            if sock is not None:
                try:
                    sock.close(linger=0)
                except Exception:
                    pass
                setattr(self, name, None)

    def _wait_connected(self, zmq, monitors: list, timeout_s: float) -> bool:
        """Her iki soketin de GNU Radio'ya bağlandığını doğrular (GR kapalıysa hızlı hata)."""
        from zmq.utils.monitor import recv_monitor_message  # type: ignore

        pending = set(range(len(monitors)))
        deadline = time.monotonic() + timeout_s
        while pending and time.monotonic() < deadline:
            for i in list(pending):
                mon = monitors[i]
                if mon.poll(50):
                    while True:
                        try:
                            msg = recv_monitor_message(mon, zmq.NOBLOCK)
                        except zmq.Again:
                            break
                        if msg["event"] == zmq.EVENT_CONNECTED:
                            pending.discard(i)
        return not pending

    def _open(self) -> None:
        zmq = self._import_zmq()
        ctx = zmq.Context.instance()
        push, pull = ctx.socket(zmq.PUSH), ctx.socket(zmq.PULL)
        monitors = []
        try:
            for s in (push, pull):
                s.setsockopt(zmq.LINGER, 0)
            try:  # bağlantı izleme: bağlanmadan önce monitor kurulmalı
                monitors = [s.get_monitor_socket(zmq.EVENT_CONNECTED) for s in (push, pull)]
            except Exception:
                monitors = []
            push.connect(self.tx_endpoint)
            pull.connect(self.rx_endpoint)
            if monitors and not self._wait_connected(zmq, monitors, GR_CONNECT_WAIT_S):
                raise GnuRadioZmqError(GR_MSG_NOT_RESPONDING)
        except Exception:
            for s in (push, pull):
                try:
                    s.close(linger=0)
                except Exception:
                    pass
            raise
        finally:
            for s, mon in zip((push, pull), monitors):
                try:
                    s.disable_monitor()
                    mon.close(linger=0)
                except Exception:
                    pass
        self._push, self._pull = push, pull

    @staticmethod
    def _recv_all_available(zmq, pull, sink: bytearray) -> int:
        got = 0
        while True:
            try:
                part = pull.recv(zmq.NOBLOCK)
            except zmq.Again:
                return got
            sink.extend(part)
            got += len(part)

    def _drain_stale(self, zmq) -> int:
        """Gönderimden önce PULL'daki bayat baytları (NOBLOCK) boşaltır; uçuştaki bayt için kısa bekleme."""
        junk = bytearray()
        self._recv_all_available(zmq, self._pull, junk)
        while self._pull.poll(60):  # 60 ms sessizlik görene dek
            self._recv_all_available(zmq, self._pull, junk)
        return len(junk)

    # ── Asıl aktarım ────────────────────────────────────────
    def transfer(
        self,
        payload: bytes,
        pad_len: int = GR_PAD_LEN,
        chunk: int = GR_CHUNK_BYTES,
        rate_bps: float = GR_RATE_BPS,
        timeout_s: float | None = None,
    ) -> tuple[bytes, dict]:
        zmq = self._import_zmq()
        n = len(payload)
        if n == 0:
            return b"", {"gr_transfer_s": 0.0, "gr_stale_drained": 0, "gr_drain_complete": True}

        with self._lock:
            t0 = time.monotonic()
            rx = bytearray()
            try:
                if self._push is None or self._pull is None:
                    self._open()
                stale = self._drain_stale(zmq)

                out = sdr_wrap_frame(payload) + bytes(pad_len)          # flush dolgusu (iç GR tamponlarını iter)
                total = len(out)
                need_rx = len(SDR_TRAIN_BYTES) + len(SDR_SYNC_WORD) + n + 128
                if timeout_s is None:                   # ~500 KB @100 kB/s ≈ 5 sn -> cömert üst sınır
                    timeout_s = max(GR_MIN_TIMEOUT_S, 2.0 * total / float(rate_bps) + 10.0)
                deadline = t0 + timeout_s

                push, pull = self._push, self._pull
                poller = zmq.Poller()
                poller.register(push, zmq.POLLOUT)
                poller.register(pull, zmq.POLLIN)

                rx.clear()
                sent = 0
                push_registered = True
                # Aşama 1: gönderim ve alım İÇ İÇE (HWM dolsa bile kilitlenme olmaz) — en az n bayt dönene dek
                while len(rx) < need_rx:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError
                    events = dict(poller.poll(int(min(remaining, 0.25) * 1000)))
                    if events.get(pull, 0) & zmq.POLLIN:
                        self._recv_all_available(zmq, pull, rx)
                    if sent < total and events.get(push, 0) & zmq.POLLOUT:
                        try:
                            push.send(out[sent:sent + chunk], zmq.NOBLOCK)
                            sent += min(chunk, total - sent)
                        except zmq.Again:
                            pass
                    if push_registered and sent >= total:  # POLLOUT sürekli hazır -> boşuna CPU yakmasın
                        poller.unregister(push)
                        push_registered = False

                noisy = sdr_align_payload(bytes(rx), n)

                # Aşama 2: kalan dolguyu gönder + geri dönen dolgu baytlarını boşalt (akış hizalı kalsın)
                while sent < total:
                    if not push.poll(1000, zmq.POLLOUT):
                        break
                    try:
                        push.send(out[sent:sent + chunk], zmq.NOBLOCK)
                        sent += min(chunk, total - sent)
                    except zmq.Again:
                        pass
                while len(rx) < total:
                    if not pull.poll(GR_DRAIN_IDLE_MS):
                        break
                    self._recv_all_available(zmq, pull, rx)
                drain_ok = len(rx) >= total and sent >= total
                if not drain_ok:
                    # Dolgu tam dönmedi: bir sonraki aktarımı bozmasın diye soketleri atıp yeniden kuracağız
                    self.close()

                return noisy, {
                    "gr_transfer_s": round(time.monotonic() - t0, 3),
                    "gr_stale_drained": stale,
                    "gr_drain_complete": drain_ok,
                    "gr_endpoints": [self.tx_endpoint, self.rx_endpoint],
                }
            except TimeoutError:
                got = len(rx)
                self.close()  # LINGER=0: kuyruktaki bayat baytlar atılır
                raise GnuRadioZmqError(f"{GR_MSG_NOT_RESPONDING} (alınan {got}/{n} bayt)") from None
            except GnuRadioZmqError:
                self.close()
                raise
            except Exception as exc:
                self.close()
                raise GnuRadioZmqError(f"GNU Radio ZMQ hatası: {type(exc).__name__}: {exc}") from exc


_gr_link = GnuRadioZmqLink()


def gnuradio_zmq_transfer(payload: bytes) -> tuple[bytes, dict]:
    """Ham yük baytlarını GNU Radio akış grafiğinden geçirir (kalıcı soketler)."""
    return _gr_link.transfer(payload)


def close_gnuradio_link() -> None:
    _gr_link.close()
