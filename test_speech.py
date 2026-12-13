import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
import wave

import diagnostics
import model_benchmark as bench
import pipeline
import speech_asr as speech
import speech_runtime as runtime
import subtitles

SRT = "1\n00:00:00,100 --> 00:00:01,000\nこんにちは。\n"


def running():
    return False


class Tests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.video = self.root / "sample.wav"
        with wave.open(str(self.video), "wb") as out:
            out.setparams((1, 2, 16000, 0, "NONE", "NONE"))
            out.writeframes(bytes(32000 * 3))
        self.profile = pipeline.PROFILES["ja"]

    def test_language_routes(self):
        translator = pipeline.Translation("French", "fr", Mock(), Mock(), "")
        other = pipeline.Profile("es", "Spanish", (), {"fr": translator})
        self.video.with_suffix(".ja.srt").write_text(SRT, encoding="utf8")
        self.assertEqual(pipeline.plan([self.video], other, translator).pending, {0})
        self.video.with_suffix(".es.srt").write_text(SRT, encoding="utf8")
        with patch("speech_runtime.setup") as setup:
            pipeline.generate([self.video], other, None, translator, Mock(), Mock(), running, Mock())
            setup.assert_not_called()
            translator.run.assert_called_once()
        self.video.with_suffix(".fr.srt").write_text(SRT, encoding="utf8")
        self.assertFalse(pipeline.plan([self.video], other, translator).translate)

    def test_conflict_invalid_and_existing(self):
        plan = pipeline.plan([self.video, self.video.with_suffix(".mp4")], self.profile, None)
        self.assertEqual(set(plan.blocked), {0, 1})
        self.assertFalse(plan.pending)
        self.video.with_suffix(".en.srt").touch()
        self.assertTrue(pipeline.plan([self.video], self.profile, pipeline.PLAMO).blocked)
        self.assertEqual(pipeline.plan([self.video], self.profile, None).pending, {0})

    def test_gpu_selection(self):
        devices = [
            {"name": "Vulkan0", "description": "other"},
            {"name": "Vulkan1", "description": "AMD Radeon"},
        ]
        with patch("speech_asr.command", return_value={"devices": devices}):
            self.assertEqual(speech.device(running, Mock()), "Vulkan1")
            devices.clear()
            with self.assertRaises(RuntimeError):
                speech.device(running, Mock())

    def test_worker_rejects_cpu_fallback(self):
        with patch("speech_asr.launch") as launch:
            proc = launch.return_value.__enter__.return_value
            proc.poll.return_value = None
            proc.stdout = io.BytesIO(
                b'{"type":"ready","protocol":4,"model":{"languages":["ja"],"device":"CPU"}}\n'
            )
            with self.assertRaisesRegex(RuntimeError, "reported CPU"):
                with speech.worker(runtime.HAAS, "ja", "Vulkan0", running, Mock()):
                    self.fail()
            proc.kill.assert_called_once()

    def test_protocol(self):
        proc = Mock(stdin=io.BytesIO(), stdout=io.BytesIO(b'{"type":"progress"}\n{"type":"end"}\n'))
        self.assertEqual(speech.exchange(proc, bytes(33000)), {"type": "end"})
        a, b, end = map(json.loads, proc.stdin.getvalue().splitlines())
        self.assertEqual((a["seq"], b["seq"]), (0, 1))
        self.assertEqual(end, dict(id="r", type="transcribe", timestamps=True, sample_rate=16000))

    def test_region_times_and_empty(self):
        msg = dict(
            id="r",
            type="end",
            stop="complete",
            text="こんにちは。",
            segments=[dict(start=0.1, end=1.5, text="こんにちは。")],
        )
        call = Mock(side_effect=[dict(msg, text="", segments=[]), msg])
        srt, missed = speech.transcribe(self.video, [(0, 400), (1000, 2000)], call, Mock(), running)
        self.assertEqual(missed, [0])
        self.assertEqual(subtitles.parse(srt)[0][1], "00:00:01,100 --> 00:00:02,000")
        with self.assertRaises(ValueError):
            speech.transcribe(
                self.video, [(0, 500)], Mock(return_value=dict(msg, segments=[])), Mock(), running
            )

    def test_stop(self):
        call = Mock()
        with self.assertRaises(InterruptedError):
            speech.transcribe(self.video, [(0, 300)], call, Mock(), lambda: True)
        call.assert_not_called()

    def test_windows(self):
        self.assertEqual(bench.windows(100, 0, 20), [(0, 20), (40, 60), (80, 100)])
        self.assertEqual(bench.windows(5, 1, 20), [(1, 5)])
        with self.assertRaises(ValueError):
            bench.windows(500, 500, 20)

    def test_scoring(self):
        self.assertEqual(bench.cer("今日は。", "今日 は"), 0)
        self.assertEqual(bench.cer("明日", "今日"), 0.5)
        self.assertEqual(bench.cer("明日", ""), 1)
        self.assertEqual(bench.coverage(SRT, [(0, 1000), (1100, 1900)])[1:], ("50%", [1100]))

    def test_partial_benchmark(self):
        original = self.video.with_suffix(".ja.srt")
        original.write_text("untouched")
        with (
            patch("speech_runtime.setup"),
            patch("speech_asr.device", return_value="Vulkan0"),
            patch("model_benchmark.samples", return_value=[(self.video, 1000, 3000, [(0, 1000)])]),
            patch("benchmark.GPUMemory"),
            patch("speech_asr.worker") as worker,
            patch("speech_asr.transcribe", side_effect=[RuntimeError("unavailable"), (SRT, [])]),
        ):
            worker.return_value.__enter__.return_value = (Mock(), 1)
            report, data = bench.run(
                self.video, self.profile, Mock(), running, diagnostics.Silent(), 0, 2, "こんにちは"
            )
        self.assertEqual(list(data), ["Parakeet Dialogue"])
        self.assertIn("Haas failed", report)
        self.assertIn("CER 0.0%", report)
        self.assertNotIn("こんにちは", report)
        self.assertIn("00:00:01,100", str(data))
        self.assertEqual(original.read_text(), "untouched")
