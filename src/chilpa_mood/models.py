"""Pinned model downloads and numerical inference."""
import hashlib
import math
import os
from pathlib import Path
import ssl
import sys
import tempfile
import threading
from urllib.request import urlopen

import numpy as np
import onnxruntime as ort
import soxr


ROOT = "https://essentia.upf.edu/models/"


def _tls():
    """The roots a download trusts. Windows keeps only the roots it has
    needed so far and fetches the rest when its own verifier asks, which
    Python's does not: the model server's root was not there and every
    download failed. There the Mozilla roots go with the plugin, the same
    list a Linux system's bundle carries; elsewhere the system's own."""
    if sys.platform != "win32":
        return None
    import certifi
    return ssl.create_default_context(cafile=certifi.where())


# Results are kept under this name and version. Chilpa gave the plugin's id to
# what was analyzed before answers named a model, so the name stays the id:
# changing either has every library analyzed again.
MODEL = "app.chilpa.mood"
MODEL_VERSION = 1
HEADS = {
    "mood_happy": (0, "0ca322819ef137b4b87e9866bffe7370a630e6f1165184ec106326cef6f81e06"),
    "mood_sad": (1, "1a50d11c23181bdfdeabc7d6032a2dad829dfc19c3776d2ee57ef1724cb08805"),
    "mood_relaxed": (1, "8ba6515a1e5943a72b3b475e3a25fc7a2ff04142c3eaa6aa0716fca371efdfff"),
    "mood_aggressive": (0, "de36550b5d1660791ad732ed6de6ebfdc3e65dcf50b928b2578ddf103dbfb400"),
    "mood_party": (1, "c50ac2106ec2f209dd04ad48756582df0e3f3512235310d1a4a3fcc453745f04"),
    "danceability": (0, "9ce9b8c44f1dd5df5ffc124e5d41d67acf254232c1b90c7e057e079ab7cead73"),
}
FILES = {
    "discogs-effnet-bsdynamic-1.onnx": (
        "feature-extractors/discogs-effnet/discogs-effnet-bsdynamic-1.onnx",
        18027718,
        "a280825b334797cf677939db8cd5762c0392aedd0ca6415dbc1cd083f045e43c",
    ),
}
for _name, (_positive, _digest) in HEADS.items():
    _file = f"{_name}-discogs-effnet-1.onnx"
    FILES[_file] = (f"classification-heads/{_name}/{_file}", 514107 if _name == "mood_aggressive" else 514101 if _name in ("mood_relaxed", "danceability") else 514093 if _name == "mood_sad" else 514097, _digest)


def _mel_basis():
    root = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[2]))
    return np.load(root / "assets" / "mel-basis-16k.npy", allow_pickle=False)


def mel_patches(audio):
    """Return the 128-frame patches used by Discogs EffNet at 16 kHz."""
    if audio.ndim != 1 or len(audio) < 16000:
        raise Refused("audio", "Audio must be at least one second of mono PCM.")
    signal = np.pad(audio, (256, 256))
    frames = np.lib.stride_tricks.sliding_window_view(signal, 512)[::256]
    window = np.hanning(512).astype(np.float32)
    spectrum = np.abs(np.fft.rfft(frames * window, axis=1)).astype(np.float32)
    bands = (spectrum * spectrum) @ _mel_basis().T
    mel = np.log10(1 + 10000 * bands)
    count = 1 + max(0, (len(mel) - 128) // 62)
    if len(mel) < 128:
        mel = np.pad(mel, ((0, 128 - len(mel)), (0, 0)), mode="constant")
        count = 1
    return np.stack([mel[i * 62:i * 62 + 128] for i in range(count)]).astype(np.float32)


class DownloadCancelled(Exception):
    pass


class Stopped(Exception):
    """An analysis nobody waits for any more."""


class Refused(ValueError):
    """An answer that is an error, with a `reason` the host can tell apart."""

    def __init__(self, reason, message):
        super().__init__(message)
        self.reason = reason


def to_16k(audio, sample_rate):
    """The rate the models were trained on. soxr takes 0.03 s for a minute of
    audio where libsamplerate's best converter took 2.5 to 5; on 50 tracks of
    a real library the vectors kept a cosine of 0.9999 or more, so results of
    version 1 stay valid."""
    if sample_rate == 16000:
        return audio
    return soxr.resample(audio, sample_rate, 16000, quality="HQ")


# Patches through the network at a time. A minute of audio is 59. All together,
# one track peaked at 500 MB where it now takes 180, and four went past the
# 2 GiB of address space Chilpa gives a plugin. The vectors are the same.
BATCH = 16


class ModelStore:
    def __init__(self, cache):
        self.cache = Path(cache) / "models-v1"
        # One track at a time holds the copies resampling needs, which at a
        # high rate are the most of it.
        self.resampling = threading.Lock()
        self.lock = threading.RLock()
        self.sessions = None
        # Files whose digest was right, by what they looked like then.
        self.verified = {}

    def ready(self):
        if self.sessions is not None:
            return True
        return all(self._valid(self.cache / name, size, digest) for name, (_, size, digest) in FILES.items())

    def _valid(self, path, size, digest):
        try:
            stat = path.stat()
        except OSError:
            return False
        if stat.st_size != size:
            return False
        seen = (digest, stat.st_ino, stat.st_mtime_ns)
        if self.verified.get(path.name) == seen:
            return True
        h = hashlib.sha256()
        with path.open("rb") as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                h.update(chunk)
        if h.hexdigest() != digest:
            return False
        self.verified[path.name] = seen
        return True

    def ensure(self, progress=None, cancelled=None):
        with self.lock:
            self.cache.mkdir(parents=True, exist_ok=True)
            for stale in self.cache.glob(".model-*"):
                stale.unlink(missing_ok=True)
            total = sum(size for _, size, _ in FILES.values())
            complete = 0
            for index, (name, (url, size, digest)) in enumerate(FILES.items(), 1):
                if cancelled is not None and cancelled.is_set():
                    raise DownloadCancelled()
                target = self.cache / name
                if self._valid(target, size, digest):
                    complete += size
                    if progress is not None:
                        progress(name, index, complete, total)
                    continue
                fd, temporary = tempfile.mkstemp(prefix=".model-", dir=self.cache)
                try:
                    h = hashlib.sha256()
                    length = 0
                    with os.fdopen(fd, "wb") as output, urlopen(ROOT + url, timeout=30, context=_tls()) as source:
                        while chunk := source.read(1024 * 1024):
                            if cancelled is not None and cancelled.is_set():
                                raise DownloadCancelled()
                            length += len(chunk)
                            if length > size:
                                raise ValueError("A model exceeded its pinned size.")
                            h.update(chunk)
                            output.write(chunk)
                            if progress is not None:
                                progress(name, index, complete + length, total)
                    if cancelled is not None and cancelled.is_set():
                        raise DownloadCancelled()
                    if length != size or h.hexdigest() != digest:
                        raise ValueError("A model failed its size or SHA-256 check.")
                    os.replace(temporary, target)
                    complete += size
                finally:
                    if os.path.exists(temporary):
                        os.unlink(temporary)
            return self.ready()

    def release(self):
        """Gives the memory of the loaded models back; the files stay."""
        self.sessions = None

    def delete(self):
        with self.lock:
            self.release()
            for name in FILES:
                (self.cache / name).unlink(missing_ok=True)

    def _sessions(self):
        with self.lock:
            if self.sessions is None:
                # Read whole once more before they are trusted with the audio.
                self.verified.clear()
                if not self.ready():
                    raise Refused("missing", "Download the analysis models first.")
                options = ort.SessionOptions()
                options.intra_op_num_threads = 1
                options.inter_op_num_threads = 1
                # The arena keeps the most every thread ever used.
                options.enable_cpu_mem_arena = False
                self.sessions = {name: ort.InferenceSession(str(self.cache / name), options, providers=["CPUExecutionProvider"]) for name in FILES}
            return self.sessions

    def analyze(self, pcm_i16, sample_rate, stop=lambda: False):
        """The answer for one track. Several may be analyzed at once, each on
        its own thread. `stop` is asked along the way and ends it."""
        if sample_rate < 8000 or sample_rate > 384000 or len(pcm_i16) > sample_rate * 2 * 65:
            raise Refused("audio", "Audio format or duration is outside the analysis contract.")
        if len(pcm_i16) < sample_rate * 2:
            raise Refused("audio", "Audio must be at least one second of mono PCM.")
        with self.resampling:
            audio = np.frombuffer(pcm_i16, dtype="<i2").astype(np.float32)
            audio /= 32768.0
            audio = to_16k(audio, sample_rate)
        patches = mel_patches(audio)
        if stop():
            raise Stopped()
        sessions = self._sessions()
        network = sessions["discogs-effnet-bsdynamic-1.onnx"]
        parts = []
        for start in range(0, len(patches), BATCH):
            if stop():
                raise Stopped()
            parts.append(network.run(["embeddings"], {"melspectrogram": patches[start:start + BATCH]})[0])
        embedding = np.concatenate(parts)
        scores = {}
        for name, (positive, _) in HEADS.items():
            output = sessions[f"{name}-discogs-effnet-1.onnx"].run(None, {"embeddings": embedding})[0]
            scores[name] = float(output[:, positive].mean())
        vector = embedding.mean(axis=0).astype(np.float32)
        if not all(math.isfinite(value) and 0 <= value <= 1 for value in scores.values()) or not np.isfinite(vector).all():
            raise ValueError("A model returned non-finite or out-of-range features.")
        return {"model": MODEL, "version": MODEL_VERSION, "scores": scores, "embedding": vector.tolist()}
