import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import engine

SRT = "1\n00:00:00,000 --> 00:00:01,000\nこんにちは\n"


class TestBatch(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.video = Path(tmp.name) / "東京 trip.01.mp4"
        self.video.touch()
        self.ja = self.video.with_suffix(".ja.srt")
        self.en = self.video.with_suffix(".en.srt")

    def run_job(self, stop=lambda: False):
        return engine.generate(self.video, Path("xxl"), "cpu", lambda msg: None, stop)

    def fake(self, exe, args, stop, report=None):
        self.assertEqual(args[0], self.video)
        self.assertIn("large-v3", args)
        directory = Path(args[args.index("--output_dir") + 1])
        (directory / "result.srt").write_text(SRT, encoding="utf-8")

    @patch("engine.invoke")
    def test_pair(self, invoke):
        invoke.side_effect = self.fake
        self.run_job()
        self.assertIn("transcribe", invoke.call_args_list[0].args[1])
        self.assertIn("translate", invoke.call_args_list[1].args[1])
        self.assertEqual(self.ja.read_text(encoding="utf-8"), SRT)
        self.assertTrue(self.en.exists())

    @patch("engine.invoke")
    def test_resume(self, invoke):
        self.ja.write_text("original")
        invoke.side_effect = self.fake
        self.run_job()
        self.run_job()
        invoke.assert_called_once()
        self.assertEqual(self.ja.read_text(), "original")

    def test_cancel(self):
        with self.assertRaises(InterruptedError):
            self.run_job(lambda: True)

    def test_no_clobber(self):
        self.ja.write_text(SRT, encoding="utf-8")
        self.en.touch()
        with self.assertRaises(FileExistsError):
            engine.publish(self.ja, self.en)
        self.assertEqual(self.en.stat().st_size, 0)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            engine.publish(self.video, self.en)
        self.assertFalse(self.en.exists())


class TestGPU(unittest.TestCase):
    def test_trace(self):
        from diagnostics import evidence
        import io
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trace"
            log = io.BytesIO(b"private-movie.mov\nhipErrorNoBinaryForGpu gfx1150\n")
            self.assertEqual(evidence(log, path)[0], 0)
            path.write_bytes(b"rocblas_create_handle\nrocblas_gemm_ex,abc\n")
            self.assertEqual(evidence(log, path), (1, False, ["gfx1150", "hipErrorNoBinaryForGpu"]))
            self.assertTrue(evidence(io.BytesIO(b"falling back to CPU"), path)[1])

    def test_no_evidence_no_publish(self):
        import diagnostics
        with tempfile.TemporaryDirectory() as tmp:
            video = Path(tmp) / "example.mp4"
            with patch("diagnostics.hardware", return_value=[]), patch("subprocess.Popen") as popen:
                proc = popen.return_value.__enter__.return_value
                proc.poll.return_value = 0
                proc.returncode = 0
                with self.assertRaisesRegex(RuntimeError, "unverified"):
                    engine.generate(video, Path("xxl"), "amd", lambda s: None,
                                    lambda: False, diagnostics.Report("amd"))
            self.assertFalse(video.with_suffix(".ja.srt").exists())
            self.assertIn("cuda", popen.call_args.args[0])

    def test_test_clip_never_writes_beside_video(self):
        import amd
        with tempfile.TemporaryDirectory() as tmp:
            video = Path(tmp) / "example.mp4"
            with patch("subprocess.run"), patch("engine.generate") as generate, \
                    patch("subprocess.CREATE_NO_WINDOW", 0, create=True):
                amd.test_clip(video, Path("xxl"), print, lambda: False, None)
                self.assertNotEqual(generate.call_args.args[0].parent, video.parent)


class TestProgress(unittest.TestCase):
    def test_stream(self):
        from progress import Monitor
        import io
        with tempfile.TemporaryDirectory() as tmp:
            events = []
            monitor = Monitor(Path(tmp), "translate", events.append)
            monitor.poll(io.BytesIO(b"model.bin: 31%|###|\r"))
            self.assertEqual(events[-1], "Downloading model files · 31%")
            monitor.poll(io.BytesIO(b"private video name\r 5"))
            monitor.poll(io.BytesIO(b"6%|###|"))
            self.assertEqual(events[-1], "Translating to English · 56%")
            self.assertNotIn("private", str(events))

    def test_download(self):
        from progress import download_status
        self.assertTrue(download_status("XXL", 25, "100").endswith("25%"))
        self.assertNotIn("%", download_status("XXL", 25, None))
