"""The process contract for analysis, model management and settings."""
import base64
import json
import os
from pathlib import Path
import secrets
import threading

from .models import DownloadCancelled, FILES, MODEL, MODEL_VERSION, ModelStore, Refused


def folder(params, key, variable):
    """A writable folder the host names: `key` in initialize, else the
    environment's `variable`. A missing or relative folder is an error; no
    default is substituted."""
    named = params.get(key)
    if named is None:
        named = os.environ.get(variable)
    if not isinstance(named, str) or not os.path.isabs(named):
        raise ValueError(f"initialize did not name an absolute {key}, and {variable} is not set to one.")
    return Path(named)


class Download(threading.Thread):
    """One download of the models: how far it is and the way to stop it."""

    def __init__(self, work):
        super().__init__(name="mood-model-download", daemon=True)
        self.work = work
        self.cancel = threading.Event()
        self.progress = {"file": "", "index": 0, "done": 0, "total": sum(item[1] for item in FILES.values())}

    def run(self):
        self.work(self)

    def advance(self, name, index, done, total):
        self.progress = {"file": name, "index": index, "done": done, "total": total}

    def going(self):
        """Not one that was told to stop and is still on its way out."""
        return self.is_alive() and not self.cancel.is_set()


class Service:
    def __init__(self):
        # Storage opens in the folders initialize names, never before.
        self.data = None
        self.store = None
        self.locale = "en"
        self.network_enabled = True
        self.lock = threading.RLock()
        self.stream = None
        self.download = None
        self.download_error = ""
        self.revision = 1

    def _state(self):
        try:
            return json.loads((self.data / "settings.json").read_text())
        except (OSError, ValueError):
            return {"enabled": False}

    def _save(self, enabled):
        self.data.mkdir(parents=True, exist_ok=True)
        target = self.data / "settings.json"
        temporary = self.data / ".settings.tmp"
        temporary.write_text(json.dumps({"enabled": enabled}))
        os.replace(temporary, target)

    def _downloading(self):
        return self.download is not None and self.download.going()

    def _standing(self):
        """Whether it can work, and if not, which of the three is in the way."""
        if not self._state().get("enabled"):
            return "disabled"
        if self._downloading():
            return "downloading"
        return "ready" if self.store.ready() else "missing"

    def _check_ready(self):
        """A caller told one of these has nothing to hold against its track."""
        standing = self._standing()
        if standing == "disabled":
            raise Refused(standing, self._say("Mood analysis is off.", "El análisis Mood está apagado."))
        if standing == "downloading":
            raise Refused(standing, self._say("The Mood models are still downloading.", "Los modelos Mood se están descargando."))
        if standing == "missing":
            raise Refused(standing, self._say("The Mood models are not downloaded.", "Faltan los modelos Mood."))

    def status(self):
        with self.lock:
            standing = self._standing()
            result = {"enabled": standing != "disabled", "ready": standing == "ready", "downloading": standing == "downloading",
                      "state": standing, "model": MODEL, "version": MODEL_VERSION}
            if standing == "downloading":
                result["progress"] = dict(self.download.progress)
            if standing == "missing" and self.download_error:
                result["error"] = self.download_error
            return result

    def _say(self, english, spanish):
        return spanish if self.locale.startswith("es") else english

    def settings(self):
        with self.lock:
            enabled = bool(self._state().get("enabled"))
            downloading = self._downloading()
            ready = False if downloading else self.store.ready()
            if downloading:
                progress = self.download.progress
                status = self._say(
                    f"Model {progress['index']} of {len(FILES)} · {progress['done'] / 1048576:.1f} of {progress['total'] / 1048576:.1f} MiB · {progress['file']}",
                    f"Modelo {progress['index']} de {len(FILES)} · {progress['done'] / 1048576:.1f} de {progress['total'] / 1048576:.1f} MiB · {progress['file']}",
                )
            elif enabled and ready:
                status = self._say("Ready to analyze your library.", "Listo para analizar tu biblioteca.")
            elif enabled and self.download_error:
                status = self.download_error
            elif enabled:
                status = self._say("Models are missing. Download them again.", "Faltan modelos. Descárgalos de nuevo.")
            elif ready:
                status = self._say("Off. The models stay on this device.", "Apagado. Los modelos se quedan en este equipo.")
            else:
                status = self._say("Off. No models are downloaded until you enable it.", "Apagado. Los modelos no se descargan hasta que lo actives.")
            actions = []
            if downloading:
                actions.append({"key": "cancel", "label": self._say("Cancel download", "Cancelar descarga"), "fields": []})
                if enabled:
                    actions.append({"key": "disable", "label": self._say("Disable", "Desactivar"), "fields": []})
            else:
                actions.append({"key": "disable" if enabled else "enable", "label": self._say(
                    "Disable" if enabled else "Enable" if ready else "Enable and download",
                    "Desactivar" if enabled else "Activar" if ready else "Activar y descargar"), "fields": []})
                if enabled and not ready:
                    actions.append({"key": "download", "label": self._say("Download again", "Descargar de nuevo"), "fields": []})
                if ready:
                    actions.append({"key": "delete", "label": self._say("Remove models", "Borrar modelos"), "fields": []})
            terms = self._say(
                "MTG models are CC BY-NC-SA 4.0: noncommercial use, attribution and share-alike. The plugin sends no audio to the model server; it downloads model files only.",
                "Los modelos de MTG son CC BY-NC-SA 4.0: uso no comercial, atribución y compartir igual. El plugin no envía audio al servidor; sólo descarga los modelos.",
            )
            result = {"revision": self.revision, "form": {"fields": [], "actions": actions, "unsupported": []},
                    "values": {}, "content": [{"text": status}, {"text": terms}], "links": [
                        {"label": self._say("Model license", "Licencia de los modelos"), "url": "https://essentia.upf.edu/models.html"}],
                    "notices": [self._say(
                        "EXPERIMENTAL — Mood analysis runs locally with offline models. No audio, library information or analysis results are sent to an external provider. Results may be inaccurate.",
                        "EXPERIMENTAL — Mood analiza localmente con modelos offline. No se envía audio, información de tu biblioteca ni resultados a un proveedor externo. Los resultados pueden ser imprecisos.",
                    )]}
            if downloading:
                result["status"] = {"phase": "running", "label": self._say("Downloading models", "Descargando modelos")}
                result["progress"] = dict(self.download.progress)
            return result

    def _fetch(self, download):
        problem = ""
        try:
            self.store.ensure(progress=download.advance, cancelled=download.cancel)
        except DownloadCancelled:
            problem = self._say("Download cancelled. Verified files are kept for retry.", "Descarga cancelada. Se conservan los archivos verificados para reintentar.")
        except Exception as error:
            problem = str(error) or type(error).__name__
        with self.lock:
            # Another may have taken its place while this one was stopping.
            if self.download is download:
                self.download_error = problem

    def start_download(self):
        """Gets what is missing; files already verified are not asked again."""
        if self._downloading():
            return
        if not self.network_enabled:
            raise ValueError(self._say("Turn off offline mode to download models.", "Desactiva el modo offline para descargar modelos."))
        self.download_error = ""
        self.download = Download(self._fetch)
        self.download.start()

    def _enable(self):
        """Stays on when the models cannot be had now, and says why."""
        self._save(True)
        self.download_error = ""
        if self.store.ready():
            return
        try:
            self.start_download()
        except ValueError as error:
            self.download_error = str(error)

    def _disable(self):
        """The models stay: turning it on again needs no download."""
        self._save(False)
        self.stream = None
        self.store.release()
        if self.download is not None:
            self.download.cancel.set()

    def submit(self, params):
        with self.lock:
            if params.get("revision") != self.revision:
                return self.settings()
            action = params.get("action", params.get("key", ""))
            if action == "enable":
                self._enable()
            elif action == "disable":
                self._disable()
            elif action == "cancel":
                if not self._downloading():
                    raise ValueError("No download is running.")
                self.download.cancel.set()
                self.download_error = self._say("Download cancelled. Verified files are kept for retry.", "Descarga cancelada. Se conservan los archivos verificados para reintentar.")
            elif action == "download":
                if not self._state().get("enabled"):
                    raise ValueError("Enable analysis before downloading models.")
                self.start_download()
            elif action == "delete":
                if self.download is not None and self.download.is_alive():
                    raise ValueError("Wait for the download to finish.")
                self._disable()
                self.store.delete()
            else:
                raise ValueError("Unknown settings action.")
            self.revision += 1
            return self.settings()

    def dispatch(self, method, params):
        if method == "initialize":
            if params.get("protocol") != 1:
                raise ValueError("Unsupported process protocol.")
            data = folder(params, "data_dir", "CHILPA_PLUGIN_DATA_DIR")
            cache = folder(params, "cache_dir", "CHILPA_PLUGIN_CACHE_DIR")
            self.locale = params.get("locale", "en")
            self.network_enabled = params.get("network", {}).get("enabled", True) is not False
            self.data = data
            self.store = ModelStore(cache)
            return {"protocol": 1, "capabilities": {"settings": True, "analyzer": 1}}
        if self.store is None:
            raise ValueError("Initialize the plugin first.")
        if method == "settings.open":
            return self.settings()
        if method == "settings.submit":
            return self.submit(params)
        if method == "analysis.status":
            return self.status()
        if method == "analysis.ensure":
            if not self._state().get("enabled"):
                raise Refused("disabled", "Mood analysis is disabled.")
            if self._downloading():
                raise Refused("downloading", "Wait for the model download to finish before analyzing.")
            if not self.network_enabled and not self.store.ready():
                raise ValueError(self._say("Turn off offline mode to download models.", "Desactiva el modo offline para descargar modelos."))
            return {"ready": self.store.ensure(), "model": MODEL, "version": MODEL_VERSION}
        if method == "analysis.begin":
            self._check_ready()
            rate = params.get("sample_rate_hz")
            if not isinstance(rate, int) or not 8000 <= rate <= 384000:
                raise Refused("audio", "Invalid sample rate.")
            with self.lock:
                if self.stream is not None:
                    raise ValueError("An analysis is already receiving audio.")
                token = secrets.token_urlsafe(18)
                self.stream = {"token": token, "rate": rate, "parts": [], "bytes": 0}
                return {"stream": token}
        if method == "analysis.append":
            self._check_ready()
            with self.lock:
                active = self.stream
                if active is None or params.get("stream") != active["token"]:
                    raise Refused("unknown_stream", "Unknown analysis stream.")
                encoded = params.get("pcm_i16_le", "")
                if not isinstance(encoded, str) or len(encoded) > 2 * 1024 * 1024:
                    raise Refused("audio", "Audio chunk is too large.")
                chunk = base64.b64decode(encoded, validate=True)
                active["bytes"] += len(chunk)
                if len(chunk) % 2 or active["bytes"] > active["rate"] * 2 * 65:
                    self.stream = None
                    raise Refused("audio", "Audio exceeds the analysis contract.")
                active["parts"].append(chunk)
                return {"received": active["bytes"]}
        if method == "analysis.abort":
            with self.lock:
                if self.stream is not None and params.get("stream") == self.stream["token"]:
                    self.stream = None
            return {"aborted": True}
        if method == "analysis.finish":
            self._check_ready()
            with self.lock:
                active = self.stream
                if active is None or params.get("stream") != active["token"]:
                    raise Refused("unknown_stream", "Unknown analysis stream.")
                self.stream = None
            return self.store.analyze(b"".join(active["parts"]), active["rate"])
        raise ValueError("Unknown method.")
