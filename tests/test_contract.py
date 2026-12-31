"""Contract and model validation without a user's library or network."""
import base64
from concurrent.futures import ThreadPoolExecutor
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import numpy as np

from chilpa_mood import models
from chilpa_mood.models import Refused
from chilpa_mood import service
from chilpa_mood.service import Service
import main

SOURCE = Path(__file__).resolve().parents[1] / "src"


class DownloadTests(unittest.TestCase):
    def test_a_bad_download_never_replaces_a_model(self):
        with tempfile.TemporaryDirectory() as directory:
            store = models.ModelStore(directory)
            with patch.dict(models.FILES, {"test.onnx": ("test/test.onnx", 4, hashlib.sha256(b"good").hexdigest())}, clear=True):
                with patch("chilpa_mood.models.urlopen", return_value=io.BytesIO(b"evil")):
                    with self.assertRaises(ValueError):
                        store.ensure()
                self.assertFalse((store.cache / "test.onnx").exists())
                self.assertEqual(list(store.cache.iterdir()), [])

    def test_an_existing_pinned_file_needs_no_network(self):
        with tempfile.TemporaryDirectory() as directory:
            store = models.ModelStore(directory)
            store.cache.mkdir()
            (store.cache / "test.onnx").write_bytes(b"good")
            with patch.dict(models.FILES, {"test.onnx": ("test/test.onnx", 4, hashlib.sha256(b"good").hexdigest())}, clear=True):
                with patch("chilpa_mood.models.urlopen", side_effect=AssertionError("network used")):
                    self.assertTrue(store.ensure())

    def test_cancel_keeps_verified_files_and_removes_partial_file(self):
        with tempfile.TemporaryDirectory() as directory:
            store = models.ModelStore(directory)
            cancel = threading.Event()
            seen = []
            files = {
                "first.onnx": ("test/first", 4, hashlib.sha256(b"good").hexdigest()),
                "second.onnx": ("test/second", 4, hashlib.sha256(b"next").hexdigest()),
            }
            def advance(name, index, done, total):
                seen.append((name, index, done, total))
                if name == "second.onnx":
                    cancel.set()
            with patch.dict(models.FILES, files, clear=True), patch(
                "chilpa_mood.models.urlopen", side_effect=[io.BytesIO(b"good"), io.BytesIO(b"next")]
            ):
                with self.assertRaises(models.DownloadCancelled):
                    store.ensure(progress=advance, cancelled=cancel)
                self.assertEqual((store.cache / "first.onnx").read_bytes(), b"good")
                self.assertFalse((store.cache / "second.onnx").exists())
                self.assertEqual(sorted(path.name for path in store.cache.iterdir()), ["first.onnx"])
                self.assertEqual(seen[-1], ("second.onnx", 2, 8, 8))


class ProcessTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.service = Service()
        self.service.dispatch("initialize", {"protocol": 1, "locale": "en", "data_dir": self.directory.name,
                                             "cache_dir": self.directory.name})
        self.service._save(True)

    def test_settings_explain_experimental_local_processing_without_network(self):
        with patch("chilpa_mood.models.urlopen", side_effect=AssertionError("network used")):
            for locale, marker in [("en", "No audio"), ("es", "No se envía audio")]:
                self.service.locale = locale
                form = self.service.dispatch("settings.open", {})
                self.assertIn("EXPERIMENTAL", form["notices"][0])
                self.assertIn(marker, form["notices"][0])

    def test_offline_mode_refuses_model_downloads_but_accepts_cached_analysis(self):
        self.service.dispatch("initialize", {"protocol": 1, "data_dir": self.directory.name,
                                             "cache_dir": self.directory.name, "network": {"enabled": False}})
        self.service._save(True)
        with patch("chilpa_mood.models.urlopen", side_effect=AssertionError("network used")):
            with self.assertRaisesRegex(ValueError, "offline mode"):
                self.service.start_download()
            with patch.object(self.service.store, "ready", return_value=True):
                stream = self.service.dispatch("analysis.begin", {"sample_rate_hz": 16000})["stream"]
                self.assertTrue(stream)

    def test_audio_stream_is_bounded_and_finished_once(self):
        with patch.object(self.service.store, "ready", return_value=True), patch.object(
            self.service.store, "analyze", return_value={"scores": {}, "embedding": []}) as analyze:
            stream = self.service.dispatch("analysis.begin", {"sample_rate_hz": 16000})["stream"]
            self.service.dispatch("analysis.append", {"stream": stream, "pcm_i16_le": base64.b64encode(b"\x00\x01").decode()})
            self.service.dispatch("analysis.finish", {"stream": stream})
            self.assertEqual(analyze.call_args.args[:2], (b"\x00\x01", 16000))
            with self.assertRaises(ValueError):
                self.service.dispatch("analysis.finish", {"stream": stream})

    def test_status_names_the_model_and_its_version(self):
        # Chilpa gave this name to what was analyzed before answers carried
        # one. Another name or version has a whole library analyzed again.
        with patch.object(self.service.store, "ready", return_value=True):
            status = self.service.dispatch("analysis.status", {})
        self.assertEqual((status["model"], status["version"]), ("app.chilpa.mood", 1))
        self.assertEqual((status["enabled"], status["ready"], status["downloading"]), (True, True, False))

    def test_disabled_plugin_does_not_accept_audio(self):
        self.service._save(False)
        with self.assertRaises(ValueError):
            self.service.dispatch("analysis.begin", {"sample_rate_hz": 16000})

    def test_disabling_keeps_the_models_and_removing_them_is_apart(self):
        self.service.store.cache.mkdir()
        model = self.service.store.cache / next(iter(models.FILES))
        model.write_bytes(b"placeholder")
        self.service.store.sessions = {"loaded": object()}
        self.service.dispatch("settings.submit", {"revision": 1, "action": "disable"})
        self.assertIsNone(self.service.store.sessions)
        self.assertTrue(model.exists())
        self.assertFalse(self.service.dispatch("analysis.status", {})["enabled"])
        self.service.dispatch("settings.submit", {"revision": 2, "action": "delete"})
        self.assertFalse(model.exists())

    def test_enabling_with_the_models_on_disk_needs_no_network(self):
        self.service.dispatch("initialize", {"protocol": 1, "data_dir": self.directory.name,
                                             "cache_dir": self.directory.name, "network": {"enabled": False}})
        self.service.dispatch("settings.submit", {"revision": 1, "action": "disable"})
        with patch.object(self.service.store, "ready", return_value=True), patch(
            "chilpa_mood.models.urlopen", side_effect=AssertionError("network used")):
            self.service.dispatch("settings.submit", {"revision": 2, "action": "enable"})
            self.assertEqual(self.service.dispatch("analysis.status", {})["state"], "ready")

    def test_enabling_offline_without_models_stays_on_and_says_why(self):
        self.service.network_enabled = False
        self.service.dispatch("settings.submit", {"revision": 1, "action": "enable"})
        status = self.service.dispatch("analysis.status", {})
        self.assertEqual((status["enabled"], status["state"]), (True, "missing"))
        self.assertIn("offline mode", status["error"])

    def test_download_reports_progress_and_can_be_cancelled(self):
        started = threading.Event()
        def download(progress, cancelled):
            progress("test.onnx", 1, 1024, 2048)
            started.set()
            self.assertTrue(cancelled.wait(2))
            raise models.DownloadCancelled()
        with patch.object(self.service.store, "ensure", side_effect=download), patch.object(
            self.service.store, "ready", return_value=False
        ):
            self.service.start_download()
            self.assertTrue(started.wait(2))
            form = self.service.dispatch("settings.open", {})
            self.assertEqual(form["progress"]["done"], 1024)
            self.assertEqual(form["status"]["phase"], "running")
            self.assertIn("cancel", [action["key"] for action in form["form"]["actions"]])
            self.service.dispatch("settings.submit", {"revision": form["revision"], "action": "cancel"})
            self.service.download.join(2)
            self.assertFalse(self.service.download.is_alive())
            self.assertIn("cancelled", self.service.dispatch("settings.open", {})["content"][0]["text"])

    def test_wrong_stream_does_not_take_another_stream(self):
        with patch.object(self.service.store, "ready", return_value=True):
            stream = self.service.dispatch("analysis.begin", {"sample_rate_hz": 16000})["stream"]
            with self.assertRaises(ValueError):
                self.service.dispatch("analysis.append", {"stream": "wrong", "pcm_i16_le": "AAAA"})
            self.service.dispatch("analysis.append", {"stream": stream, "pcm_i16_le": "AAA="})


class NotReadyTests(unittest.TestCase):
    """What keeps the analyzer from working is told apart from a bad track."""

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.service = Service()
        self.call("initialize", {"protocol": 1, "data_dir": self.directory.name, "cache_dir": self.directory.name})

    def call(self, method, params=None):
        """The answer as the host reads it."""
        return main.answer(self.service, {"jsonrpc": "2.0", "id": 1, "method": method, "params": params or {}})

    def reasons(self, stream="any"):
        asked = [("analysis.begin", {"sample_rate_hz": 16000}), ("analysis.append", {"stream": stream, "pcm_i16_le": "AAAA"}),
                 ("analysis.finish", {"stream": stream})]
        return {self.call(method, params)["error"]["data"]["reason"] for method, params in asked}

    def test_disabled_and_missing_models_each_say_so_everywhere(self):
        status = self.call("analysis.status")["result"]
        self.assertEqual((status["state"], status["enabled"], status["ready"]), ("disabled", False, False))
        self.assertEqual(self.reasons(), {"disabled"})
        self.service._save(True)
        status = self.call("analysis.status")["result"]
        self.assertEqual((status["state"], status["enabled"], status["ready"]), ("missing", True, False))
        self.assertEqual(self.reasons(), {"missing"})

    def test_turning_it_off_ends_the_streams_as_disabled_not_as_a_bad_track(self):
        self.service._save(True)
        with patch.object(self.service.store, "ready", return_value=True):
            stream = self.call("analysis.begin", {"sample_rate_hz": 16000})["result"]["stream"]
            self.call("settings.submit", {"revision": 1, "action": "disable"})
            self.assertEqual(self.reasons(stream), {"disabled"})
            self.assertEqual(self.call("analysis.status")["result"]["state"], "disabled")
            self.call("settings.submit", {"revision": 2, "action": "enable"})
            self.assertEqual(self.call("analysis.finish", {"stream": stream})["error"]["data"]["reason"], "unknown_stream")

    def test_a_bad_track_has_its_own_reason_and_leaves_the_analyzer_ready(self):
        self.service._save(True)
        with patch.object(self.service.store, "ready", return_value=True):
            stream = self.call("analysis.begin", {"sample_rate_hz": 16000})["result"]["stream"]
            refused = self.call("analysis.finish", {"stream": stream})["error"]
            self.assertEqual(refused["data"]["reason"], "audio")
            self.assertEqual(self.call("analysis.begin", {"sample_rate_hz": 1})["error"]["data"]["reason"], "audio")
            self.assertEqual(self.call("analysis.status")["result"]["state"], "ready")


def tone(frequency, rate=16000, seconds=10):
    return (np.sin(2 * np.pi * frequency * np.arange(rate * seconds) / rate) * 3000).astype("<i2").tobytes()


class StreamTests(unittest.TestCase):
    """Several tracks on their way at once, up to what status declares."""

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.service = Service()
        self.service.dispatch("initialize", {"protocol": 1, "data_dir": self.directory.name, "cache_dir": self.directory.name})
        self.service._save(True)
        ready = patch.object(self.service.store, "ready", return_value=True)
        ready.start()
        self.addCleanup(ready.stop)

    def begin(self, rate=16000):
        return self.service.dispatch("analysis.begin", {"sample_rate_hz": rate})["stream"]

    def append(self, stream, audio):
        return self.service.dispatch("analysis.append", {"stream": stream, "pcm_i16_le": base64.b64encode(audio).decode()})

    def refused(self, method, params):
        with self.assertRaises(Refused) as refused:
            self.service.dispatch(method, params)
        return refused.exception.reason

    def test_it_takes_as_many_as_it_declares_and_no_more(self):
        most = self.service.dispatch("analysis.status", {})["concurrency"]
        self.assertGreaterEqual(most, 1)
        streams = [self.begin() for _ in range(most)]
        self.assertEqual(len(set(streams)), most)
        self.assertEqual(self.refused("analysis.begin", {"sample_rate_hz": 16000}), "busy")
        self.service.dispatch("analysis.abort", {"stream": streams[0]})
        self.begin()

    def test_audio_of_streams_sent_in_turns_is_not_mixed(self):
        heard = {}
        def analyze(audio, rate, stop=None):
            heard[rate] = bytes(audio)
            return {}
        with patch.object(self.service.store, "analyze", side_effect=analyze):
            streams = {rate: self.begin(rate) for rate in (16000, 44100, 48000, 96000)}
            for part in range(3):
                for rate, stream in streams.items():
                    self.append(stream, bytes([part, rate % 251]))
            for stream in reversed(streams.values()):
                self.service.dispatch("analysis.finish", {"stream": stream})
        self.assertEqual(heard, {rate: bytes([0, rate % 251, 1, rate % 251, 2, rate % 251]) for rate in streams})

    def test_a_bad_stream_ends_alone(self):
        good, long, odd = self.begin(8000), self.begin(8000), self.begin(8000)
        self.append(good, b"\x01\x00")
        with self.assertRaises(ValueError):
            for _ in range(66):
                self.append(long, bytes(16000))
        with self.assertRaises(ValueError):
            self.append(odd, b"\x01")
        for stream in (long, odd):
            self.assertEqual(self.refused("analysis.finish", {"stream": stream}), "unknown_stream")
        self.assertEqual(self.append(good, b"\x01\x00"), {"received": 4})

    def test_they_are_analyzed_side_by_side_and_a_failure_is_only_its_own(self):
        most = self.service.dispatch("analysis.status", {})["concurrency"]
        together = threading.Barrier(most)
        def analyze(audio, rate, stop=None):
            together.wait(5)
            if audio[0] == 0:
                raise MemoryError()
            return {"track": audio[0]}
        streams = [self.begin() for _ in range(most)]
        for index, stream in enumerate(streams):
            self.append(stream, bytes([index, 0]))
        answers = [None] * most
        def finish(index):
            answers[index] = main.answer(self.service, {"jsonrpc": "2.0", "id": index, "method": "analysis.finish",
                                                        "params": {"stream": streams[index]}})
        with patch.object(self.service.store, "analyze", side_effect=analyze):
            threads = [threading.Thread(target=finish, args=(index,)) for index in range(most)]
            [thread.start() for thread in threads]
            [thread.join(10) for thread in threads]
        self.assertTrue(answers[0]["error"]["message"])
        self.assertEqual([answer["result"]["track"] for answer in answers[1:]], list(range(1, most)))
        self.begin()

    def test_a_stream_nobody_goes_on_with_is_let_go_without_being_asked(self):
        self.addCleanup(setattr, service, "ABANDONED", service.ABANDONED)
        service.ABANDONED = 0.6
        left, used = self.begin(), self.begin()
        self.append(left, bytes(1000))
        limit = time.monotonic() + 5
        while left in self.service.streams:
            self.append(used, bytes(2))
            self.assertLess(time.monotonic(), limit)
            time.sleep(0.02)
        self.assertIn(used, self.service.streams)
        self.assertEqual(self.refused("analysis.finish", {"stream": left}), "unknown_stream")
        # Nothing wakes the process once no stream is open.
        self.service.dispatch("analysis.abort", {"stream": used})
        time.sleep(0.8)
        self.assertIsNone(self.service.sweep)

    def test_turning_it_off_stops_an_analysis_under_way(self):
        self.stops(lambda _: self.service.dispatch("settings.submit", {"revision": 1, "action": "disable"}), "disabled")

    def test_aborting_stops_an_analysis_under_way(self):
        self.stops(lambda stream: self.service.dispatch("analysis.abort", {"stream": stream}), "aborted")

    def stops(self, how, reason):
        started, seen = threading.Event(), []
        def analyze(audio, rate, stop=None):
            started.set()
            limit = time.monotonic() + 5
            while not stop() and time.monotonic() < limit:
                time.sleep(0.01)
            raise models.Stopped()
        stream = self.begin()
        self.append(stream, bytes(2))
        def finish():
            seen.append(self.refused("analysis.finish", {"stream": stream}))
        with patch.object(self.service.store, "analyze", side_effect=analyze):
            thread = threading.Thread(target=finish)
            thread.start()
            self.assertTrue(started.wait(5))
            how(stream)
            thread.join(1)
        self.assertEqual(seen, [reason])

    def test_status_is_answered_while_every_stream_is_being_analyzed(self):
        most = self.service.dispatch("analysis.status", {})["concurrency"]
        self.assertGreater(main.WORKERS, most + 1)


class ModelServer:
    """Serves small files in place of the models, and can cut one short."""

    def __init__(self, test, names):
        self.bodies = {name: name.encode() * 5000 for name in names}
        self.asked, self.cut, self.wrong, self.hold = [], set(), set(), None
        server = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                name = self.path.rsplit("/", 1)[-1]
                server.asked.append(name)
                body = server.bodies[name]
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                if name in server.wrong:
                    body = b"x" * len(body)
                if name in server.cut or server.hold is not None:
                    self.wfile.write(body[:len(body) // 2])
                    self.wfile.flush()
                    if server.hold is not None:
                        server.hold.wait(10)
                    return
                self.wfile.write(body)

            def log_message(self, *_):
                pass

        http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=http.serve_forever, daemon=True).start()
        test.addCleanup(http.server_close)
        test.addCleanup(http.shutdown)
        files = {name: (name, len(body), hashlib.sha256(body).hexdigest()) for name, body in self.bodies.items()}
        for patched in (patch.dict(models.FILES, files, clear=True),
                        patch("chilpa_mood.models.ROOT", f"http://127.0.0.1:{http.server_port}/")):
            patched.start()
            test.addCleanup(patched.stop)


class EnableTests(unittest.TestCase):
    """Enabling downloads the models, over HTTP from a local server."""

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.server = ModelServer(self, ["first.onnx", "second.onnx"])
        self.service = self.start()

    def start(self):
        service = Service()
        service.dispatch("initialize", {"protocol": 1, "data_dir": self.directory.name, "cache_dir": self.directory.name})
        return service

    def submit(self, action):
        self.service.dispatch("settings.submit", {"revision": self.service.revision, "action": action})

    def status(self):
        return self.service.dispatch("analysis.status", {})

    def until(self, wanted):
        limit = time.monotonic() + 10
        while not wanted(self.status()):
            self.assertLess(time.monotonic(), limit, self.status())
            time.sleep(0.01)
        return self.status()

    def test_enabling_downloads_and_disabling_keeps_what_came(self):
        self.submit("enable")
        self.assertEqual(self.until(lambda status: status["ready"])["state"], "ready")
        self.submit("disable")
        self.submit("enable")
        self.assertEqual(self.until(lambda status: status["ready"])["state"], "ready")
        self.assertEqual(self.server.asked, ["first.onnx", "second.onnx"])

    def test_status_shows_the_download_going_on(self):
        self.server.hold = threading.Event()
        self.addCleanup(self.server.hold.set)
        self.submit("enable")
        status = self.status()
        self.assertEqual((status["state"], status["enabled"], status["ready"], status["downloading"]),
                         ("downloading", True, False, True))
        progress = status["progress"]
        self.assertEqual(progress["total"], sum(map(len, self.server.bodies.values())))
        with self.assertRaises(Refused) as refused:
            self.service.dispatch("analysis.begin", {"sample_rate_hz": 16000})
        self.assertEqual(refused.exception.reason, "downloading")
        # Windows does not remove a folder whose file is still being written.
        self.server.hold.set()
        self.until(lambda status: not status["downloading"])

    def test_a_cut_or_altered_download_is_never_ready_and_enabling_again_goes_on(self):
        for broken in (self.server.cut, self.server.wrong):
            with self.subTest("cut" if broken is self.server.cut else "wrong"):
                self.server.asked.clear()
                broken.add("second.onnx")
                self.submit("enable")
                status = self.until(lambda status: not status["downloading"])
                self.assertEqual((status["state"], status["ready"]), ("missing", False))
                self.assertTrue(status["error"])
                self.assertEqual([path.name for path in self.service.store.cache.iterdir()], ["first.onnx"])
                # Chilpa closed and opened again in between.
                self.service = self.start()
                self.assertEqual(self.status()["state"], "missing")
                broken.clear()
                self.submit("enable")
                status = self.until(lambda status: status["ready"])
                self.assertNotIn("error", status)
                self.assertEqual(self.server.asked, ["first.onnx", "second.onnx", "second.onnx"])
                self.submit("delete")

    def test_a_file_that_goes_bad_on_disk_is_not_ready(self):
        self.submit("enable")
        self.until(lambda status: status["ready"])
        path = self.service.store.cache / "second.onnx"
        path.write_bytes(b"x" * path.stat().st_size)
        self.assertEqual(self.status()["state"], "missing")

    def test_enabling_again_while_the_last_download_is_stopping_starts_another(self):
        self.server.hold = threading.Event()
        self.submit("enable")
        self.until(lambda _: self.server.asked)
        self.submit("disable")
        self.assertEqual((self.status()["state"], self.status()["downloading"]), ("disabled", False))
        self.submit("enable")
        self.assertEqual(self.status()["state"], "downloading")
        hold, self.server.hold = self.server.hold, None
        hold.set()
        self.assertNotIn("error", self.until(lambda status: status["ready"]))


class FolderTests(unittest.TestCase):
    """The process writes only in the folders the host names and never guesses one."""

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        for name in ("work", "home"):
            (self.root / name).mkdir()

    def start(self, variables=None):
        # Not the data folder: the working directory and the home are elsewhere.
        environment = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": str(self.root / "home"),
                       "PYTHONPATH": str(SOURCE), "PYTHONDONTWRITEBYTECODE": "1", **(variables or {})}
        if os.name == "nt":
            # Python cannot seed its random generator on Windows without SYSTEMROOT.
            environment["SYSTEMROOT"] = os.environ["SYSTEMROOT"]
        child = subprocess.Popen([sys.executable, str(SOURCE / "main.py")], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                 stderr=subprocess.PIPE, text=True, cwd=self.root / "work", env=environment)
        self.addCleanup(child.stderr.close)
        self.addCleanup(child.stdout.close)
        return child

    def call(self, child, identity, method, params):
        child.stdin.write(json.dumps({"jsonrpc": "2.0", "id": identity, "method": method, "params": params}) + "\n")
        child.stdin.flush()
        line = child.stdout.readline()
        self.assertTrue(line, f"{method} got no answer: {child.stderr.read() if child.poll() is not None else ''}")
        return json.loads(line)

    def finish(self, child):
        child.stdin.close()
        self.assertEqual(child.wait(timeout=30), 0)

    def files(self):
        return sorted(path.relative_to(self.root).as_posix() for path in self.root.rglob("*") if path.is_file())

    def test_initialize_folders_hold_everything_written(self):
        data, cache = self.root / "profile/plugin-data", self.root / "profile/plugin-cache"
        child = self.start()
        self.assertIn("result", self.call(child, 1, "initialize", {"protocol": 1, "data_dir": str(data),
                                                                    "cache_dir": str(cache)}))
        self.assertIn("result", self.call(child, 2, "settings.submit", {"revision": 1, "action": "disable"}))
        self.finish(child)
        self.assertEqual(json.loads((data / "settings.json").read_text()), {"enabled": False})
        outside = [path for path in self.files() if not path.startswith(("profile/plugin-data/", "profile/plugin-cache/"))]
        self.assertEqual(outside, [], "nothing is written outside the named folders")

    def test_environment_names_the_folders_when_initialize_does_not(self):
        data, cache = self.root / "variables/data", self.root / "variables/cache"
        child = self.start({"CHILPA_PLUGIN_DATA_DIR": str(data), "CHILPA_PLUGIN_CACHE_DIR": str(cache)})
        self.assertIn("result", self.call(child, 1, "initialize", {"protocol": 1}))
        self.assertIn("result", self.call(child, 2, "settings.submit", {"revision": 1, "action": "disable"}))
        self.finish(child)
        self.assertTrue((data / "settings.json").is_file())

    def test_initialize_without_absolute_folders_is_an_error(self):
        for params in [{"protocol": 1}, {"protocol": 1, "data_dir": "plugin-data", "cache_dir": "plugin-cache"},
                       {"protocol": 1, "data_dir": str(self.root / "data")}]:
            child = self.start()
            error = self.call(child, 1, "initialize", params)["error"]
            self.assertRegex(error["message"], "data_dir|cache_dir")
            refused = self.call(child, 2, "settings.submit", {"revision": 1, "action": "disable"})["error"]
            self.assertEqual(refused["message"], "Initialize the plugin first.")
            self.finish(child)
        self.assertEqual(self.files(), [], "no default folder was created")


class InferenceTests(unittest.TestCase):
    def test_a_minute_at_any_rate_is_resampled_quickly_and_cleanly(self):
        for rate in (8000, 44100, 48000, 96000, 192000):
            time_axis = np.arange(rate * 60) / rate
            audio = (0.5 * np.sin(2 * np.pi * 1000 * time_axis)).astype(np.float32)
            if rate > 20000:
                audio += (0.4 * np.sin(2 * np.pi * 9500 * time_axis)).astype(np.float32)
            started = time.perf_counter()
            out = models.to_16k(audio, rate)
            self.assertLess(time.perf_counter() - started, 1.0, rate)
            self.assertEqual((out.dtype, len(out)), (np.float32, 960000))
            wanted = 0.5 * np.sin(2 * np.pi * 1000 * np.arange(960000) / 16000)
            self.assertLess(np.abs(out[8000:-8000] - wanted[8000:-8000]).max(), 1e-3, rate)

    def test_mel_frontend_matches_reference_frames(self):
        signal = np.random.default_rng(7).normal(0, 0.1, 16000).astype(np.float32)
        patches = models.mel_patches(signal)
        self.assertEqual(patches.shape[1:], (128, 96))
        # Essentia 2.1b6.dev1389, 512 samples with symmetric Hann and unit_tri bands.
        np.testing.assert_allclose(patches[0, 0, :5],
            [2.9805121, 2.4589715, 2.5859725, 2.929358, 2.922936], atol=1e-5)

    @unittest.skipUnless(os.environ.get("CHILPA_MOOD_MODEL_CACHE"), "pinned model cache not supplied")
    def test_tracks_heard_together_score_as_they_do_alone(self):
        store = models.ModelStore("/unused")
        store.cache = Path(os.environ["CHILPA_MOOD_MODEL_CACHE"])
        tracks = [(tone(220 * (index + 1), rate, 60), rate) for index, rate in enumerate((16000, 44100, 48000, 96000))]
        alone = [store.analyze(*track) for track in tracks]
        with ThreadPoolExecutor(4) as pool:
            together = list(pool.map(lambda track: store.analyze(*track), tracks * 2))
        self.assertEqual(together, alone * 2)
        with self.assertRaises(models.Stopped):
            store.analyze(*tracks[0], stop=lambda: True)

    @unittest.skipUnless(os.environ.get("CHILPA_MOOD_MODEL_CACHE"), "pinned model cache not supplied")
    def test_pinned_models_return_six_scores_and_a_vector(self):
        store = models.ModelStore("/unused")
        store.cache = Path(os.environ["CHILPA_MOOD_MODEL_CACHE"])
        self.assertTrue(store.ready())
        result = store.analyze(tone(440), 16000)
        self.assertEqual((result["model"], result["version"]), ("app.chilpa.mood", 1))
        self.assertEqual(len(result["scores"]), 6)
        self.assertEqual(len(result["embedding"]), 1280)
        self.assertAlmostEqual(result["scores"]["mood_relaxed"], 0.94826, delta=0.001)


if __name__ == "__main__":
    unittest.main()
