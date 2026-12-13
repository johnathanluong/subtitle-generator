from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
import wave

import amd
import benchmark
import engine
import plamo
from test_engine import SRT


class OptimizationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.video = self.root / "test.mp4"
        self.exe = self.root / "xxl.exe"

    def test_options(self):
        for name, beam, batch in [("Quality", "5", None), ("Balanced", "3", "4"), ("Fast", "1", "8")]:
            args = engine.options(name)
            self.assertEqual(args[args.index("--beam_size")+1], beam)
            self.assertIn("silero_v5_fw", args)
            self.assertIn("800", args)
            self.assertIn("300", args)
            self.assertEqual("--batched" in args, bool(batch))
            if batch:
                self.assertEqual(args[args.index("--batch_size")+1], batch)

    def test_generation_trace_matches_benchmark(self):
        env = amd.environment(self.exe, "trace")
        self.assertEqual(env["ROCBLAS_LAYER"], "1")
        self.assertEqual(env["ROCBLAS_LOG_TRACE_PATH"], "trace")
        self.assertNotIn("ROCBLAS_LOG_PROFILE_PATH", env)

    def fake(self, exe, args, stop, *args_extra, **kwargs):
        output = Path(args[args.index("--output_dir")+1])
        for video in args[:args.index("--language")]:
            (output / (video.stem + ".srt")).write_text(SRT, encoding="utf-8")

    @patch("engine.invoke")
    def test_reuse(self, invoke):
        invoke.side_effect = self.fake
        files = [self.video, self.root / "second.mkv"]
        failures = engine.queue(files, self.exe, "cpu", "Balanced", ("ja","en"), Mock(), Mock(), lambda:False, Mock())
        self.assertFalse(failures)
        self.assertEqual(invoke.call_count, 2)
        for v in files:
            self.assertTrue(v.with_suffix(".en.srt").is_file())

    @patch("engine.invoke")
    def test_english_only(self, invoke):
        invoke.side_effect = self.fake
        engine.generate(self.video,self.exe,"cpu",Mock(),lambda:False,languages=("en",))
        self.assertFalse(self.video.with_suffix(".ja.srt").exists())
        self.assertIn("translate", invoke.call_args.args[1])

    def test_duplicate_stems(self):
        self.assertEqual(len(list(engine.groups([self.video, self.root/"b"/"test.mp4"], "ja"))),2)

    def test_plamo(self):
        complete = Mock(return_value="Hello")
        result = plamo.translate(SRT, complete, Mock(), lambda:False)
        self.assertIn(SRT.splitlines()[1], result)
        self.assertIn("Hello", result)
        self.assertIn("こんにちは", complete.call_args.args[0])
        with self.assertRaises(ValueError):
            plamo.translate(SRT, lambda p:"", Mock(), lambda:False)

    @patch("benchmark.GPUMemory")
    @patch("subprocess.run")
    @patch("engine.invoke")
    def test_benchmark(self, invoke, run, mem):
        def extract(command, **kwargs):
            with wave.open(str(command[-1]), "wb") as wav:
                wav.setparams((1, 2, 16000, 0, "NONE", "NONE"))
                wav.writeframes(bytes(32000))
        run.side_effect = extract
        invoke.side_effect = self.fake
        original = self.video.with_suffix(".en.srt")
        original.write_text("keep")
        report, samples = benchmark.run(self.video, self.exe, "cpu", ("ja","en"), Mock(), lambda:False, Mock())
        self.assertEqual(original.read_text(), "keep")
        self.assertEqual(len(samples), 3)
        self.assertEqual(invoke.call_count, 6)
        self.assertTrue(all(call.kwargs["watch"] for call in invoke.call_args_list))
        self.assertIn("0.0% text difference", report)
        self.assertNotIn("こんにちは", report)

    def test_watchdog(self):
        with patch("engine.time.monotonic", return_value=0):
            watch = engine.Watchdog(True)
        debug = Mock()
        self.assertIsNone(watch.observe(0, (100, 0, 0), debug))
        self.assertIsNone(watch.observe(175, (100, 500, 0), debug))
        self.assertIsNone(watch.observe(300, (100, 500, 0), debug))
        self.assertIn("No output", watch.observe(355, (100, 500, 0), debug))
        self.assertIn("exceeded", watch.observe(360, (100, 600, 0), debug))

    def test_end_wait_and_activity(self):
        monitor = Mock(at_end=True, size=0)
        log, trace = self.root/"log", self.root/"trace"
        notify = Mock()
        with patch("engine.time.monotonic", side_effect=[0, 0, 125, 250, 310]):
            finish = engine.Finalizer(self.root, 1, Mock(), notify)
            self.assertFalse(finish.poll(monitor, log, trace))
            self.assertIn("waiting for SRT", notify.call_args.args[0])
            trace.write_bytes(b"GPU activity")
            self.assertFalse(finish.poll(monitor, log, trace))
            self.assertFalse(finish.poll(monitor, log, trace))
            self.assertTrue(finish.poll(monitor, log, trace))

    def test_long_running_inference(self):
        with patch("engine.time.monotonic", side_effect=[0, 0, 1800]):
            finish = engine.Finalizer(self.root, 1, Mock(), Mock())
            for seconds in (0, 1750):
                self.assertFalse(finish.poll(Mock(at_end=False,size=0), self.root/"log", self.root/"trace", seconds))

    def test_recovery_does_not_publish(self):
        def interrupted(exe, args, *rest, **kwargs):
            temp = Path(args[args.index("--output_dir")+1])
            (temp/"test.srt").write_text(SRT, encoding="utf-8")
            raise engine.Stalled()
        with patch("engine.invoke", interrupted), self.assertRaises(engine.Stalled):
            engine.generate(self.video, self.exe, "amd", Mock(), lambda:False, Mock())
        self.assertFalse(self.video.with_suffix(".ja.srt").exists())
        recovered = list(self.root.glob("*.recovered.srt"))
        self.assertEqual(len(recovered), 1)
        self.assertEqual(recovered[0].read_text(encoding="utf-8"), SRT)

    def test_live_status(self):
        def fake(exe, args, stop, report):
            report("Downloading model files")
            report("Transcribing Japanese · 100%")
            self.fake(exe, args, stop)
        status = Mock()
        with patch("engine.invoke", fake):
            engine.queue([self.video], self.exe, "cpu", "Balanced", ("ja",), status, Mock(), lambda:False, Mock())
        status.assert_any_call(0, "Transcribing Japanese · 100%")
