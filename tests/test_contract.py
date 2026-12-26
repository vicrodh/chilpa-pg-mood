"""Contract and model validation without a user's library or network."""
import base64
import hashlib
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
from chilpa_mood.service import Service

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
            analyze.assert_called_once_with(b"\x00\x01", 16000)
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

    def test_disabling_removes_cached_models(self):
        self.service.store.cache.mkdir()
        model = self.service.store.cache / next(iter(models.FILES))
        model.write_bytes(b"placeholder")
        self.service.dispatch("settings.submit", {"revision": 1, "action": "disable"})
        self.assertFalse(model.exists())
        self.assertFalse(self.service.dispatch("analysis.status", {})["enabled"])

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
            self.assertEqual(self.service.stream["token"], stream)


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

    @unittest.skipUnless(__import__("os").environ.get("CHILPA_MOOD_MODEL_CACHE"), "pinned model cache not supplied")
    def test_pinned_models_return_six_scores_and_a_vector(self):
        store = models.ModelStore("/unused")
        store.cache = Path(__import__("os").environ["CHILPA_MOOD_MODEL_CACHE"])
        self.assertTrue(store.ready())
        tone = (np.sin(2 * np.pi * 440 * np.arange(16000 * 10) / 16000) * 3000).astype("<i2")
        result = store.analyze(tone.tobytes(), 16000)
        self.assertEqual((result["model"], result["version"]), ("app.chilpa.mood", 1))
        self.assertEqual(len(result["scores"]), 6)
        self.assertEqual(len(result["embedding"]), 1280)
        self.assertAlmostEqual(result["scores"]["mood_relaxed"], 0.94826, delta=0.001)


if __name__ == "__main__":
    unittest.main()
