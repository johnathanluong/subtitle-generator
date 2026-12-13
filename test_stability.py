import io
import os
from pathlib import Path
import tempfile
from threading import Event
import unittest
from unittest.mock import Mock, patch

import amd
import benchmark
import diagnostics
import engine
import plamo
import progress
import subtitles
from test_engine import SRT


PAIR = SRT + "\n2\n00:00:01,000 --> 00:00:02,000\n元気？\n"


class Stability(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.video = self.root / "clip.mp4"
        self.video.touch()
        self.ja = self.video.with_suffix(".ja.srt")

    def test_reject_bad_srt(self):
        for bad in ("", SRT + "\n2\n00:00:01,000 --> 00:00:02,000\n",
                    PAIR.replace("\n2\n","\n1\n"), PAIR.replace("02,000","00,000"),
                    PAIR.replace("02,000","99,000"), PAIR.replace("\n\n","\n")):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    subtitles.parse(bad)
        self.assertEqual(len(subtitles.parse(PAIR.replace("\n","\r\n"))), 2)

    def test_invalid_and_stale_are_preserved(self):
        self.ja.touch()
        self.assertIn(0, subtitles.plan([self.video], "plamo")[0])
        self.ja.write_text(SRT, encoding="utf8")
        os.utime(self.ja, (1000000000, 1000000000))
        blocked, whisper, translate = subtitles.plan([self.video], "plamo")
        self.assertIn("older", blocked[0])
        self.assertFalse(whisper or translate)
        self.assertEqual(self.ja.read_text(encoding="utf8"), SRT)

    def test_collision_never_runs(self):
        with patch("engine.invoke") as run:
            failed = engine.queue([self.video, self.video.with_suffix(".mkv")], None, "cpu",
                                  "Balanced", ("ja","en"), Mock(), Mock(), lambda:False, Mock())
            self.assertEqual(failed, {0,1})
            run.assert_not_called()

    def test_plamo_only(self):
        self.ja.write_text(SRT, encoding="utf8")
        self.assertEqual(subtitles.plan([self.video], "plamo"), ({},False,True))
        with patch("engine.invoke") as run:
            engine.queue([self.video], None, None, "Balanced", ("ja",), Mock(), Mock(), lambda:False, Mock())
            run.assert_not_called()

    def test_stop_after_exit(self):
        def done(exe, args, *rest, **kwargs):
            target = Path(args[args.index("--output_dir")+1])
            (target/"clip.srt").write_text(SRT, encoding="utf8")
        with patch("engine.invoke",done), self.assertRaises(InterruptedError):
            engine.generate(self.video, self.video, "amd", Mock(), Mock(side_effect=[False,False,True]), Mock())
        self.assertEqual(self.ja.read_text(encoding="utf8"), SRT)

    def test_progress(self):
        messages = []
        m = progress.Monitor(self.root, "transcribe", messages.append)
        for line in (b"VAD 100%", b"download 100%|", b"noise 100%", b"loading model 100%"):
            m.parse(line)
            self.assertFalse(m.at_end)
        m.parse(b" 100% | 10/10 | 1.1 audio seconds/s")
        self.assertTrue(m.at_end)
        m.parse(b"Starting to process: private.mp4")
        self.assertFalse(m.at_end)
        self.assertNotIn("private", str(messages))

    def test_per_file_progress(self):
        second = self.root/"other.mp4"
        def done(exe, args, stop, report):
            target = Path(args[args.index("--output_dir")+1])
            for n,v in enumerate([self.video,second],1):
                report(f"Processing input {n}")
                report(f"Transcribing Japanese · {20*n}%")
                (target/(v.stem+".srt")).write_text(SRT, encoding="utf8")
        status = []
        with patch("engine.invoke",done):
            engine.queue([self.video,second],self.video,"cpu","Quality",("ja","en"),
                         lambda i,s:status.append((i,s)),Mock(),lambda:False,Mock())
        self.assertNotIn((1,"Transcribing Japanese · 20%"),status)
        self.assertIn((1,"Transcribing Japanese · 40%"),status)

    def test_idle_group(self):
        with patch("engine.time.monotonic", side_effect=[0,0,601]):
            f = engine.Finalizer(self.root,2,Mock(),Mock())
            args = (Mock(size=0,at_end=False),self.root/"log",self.root/"trace")
            self.assertFalse(f.poll(*args))
            self.assertTrue(f.poll(*args))

    def test_placement(self):
        self.assertTrue(diagnostics.gpu_loaded(io.BytesIO(b"Loaded model test on device cuda:0")))
        self.assertFalse(diagnostics.gpu_loaded(io.BytesIO(b"device=cuda")))
        self.assertEqual(amd.environment(self.video,None)["ROCBLAS_LAYER"],"0")

    def test_checkpoint_resume(self):
        complete = Mock(side_effect=["Hello", InterruptedError()])
        with patch.object(plamo, "ROOT", self.root):
            with self.assertRaises(InterruptedError):
                plamo.checkpointed(PAIR, complete, Mock(), lambda:False, Mock())
            retry = Mock(return_value="How are you?")
            result, _ = plamo.checkpointed(PAIR, retry, Mock(), lambda:False, Mock())
            retry.assert_called_once()
            self.assertEqual([row[2] for row in subtitles.parse(result)],["Hello","How are you?"])
            self.assertEqual(benchmark.timing_changes(PAIR,result),"0 removed / 0 new timings")
            retry.reset_mock()
            plamo.checkpointed(PAIR.replace("元気","今日は"),retry,Mock(),lambda:False,Mock())
            self.assertEqual(retry.call_count,2)

    def test_truncation(self):
        for marker in ({"stop_type":"limit"},{"truncated":True},{"stopped_limit":True}):
            with self.assertRaises(ValueError):
                plamo.checked_response({"content":"incomplete",**marker})

    def test_stop_during_request(self):
        event = Event()
        try:
            with self.assertRaises(InterruptedError):
                plamo.interruptible(lambda:event.wait(2),lambda:True)
        finally:
            event.set()

    def test_vulkan(self):
        self.assertIsNone(plamo.offload_evidence(b"Vulkan0 available"))
        self.assertIn("34/34",plamo.offload_evidence(b"offloaded \x1b[32m34/34\x1b[0m layers to GPU"))
        self.assertIn("Vulkan0",plamo.offload_evidence(b"Vulkan0 model buffer size = 4999.00 MiB"))
        with self.assertRaises(RuntimeError):
            plamo.offload_evidence(b"offloaded 0/34 layers to GPU\nVulkan0 model buffer size = 1.5 MiB")

    def test_async_log(self):
        log = self.root/"log"
        native = self.root/"native"
        log.touch()
        proc = Mock()
        proc.poll.return_value = None
        with patch("plamo.time.sleep",lambda _:native.write_bytes(b"offloaded 33/33 layers to GPU")):
            plamo.verify(log,native,proc,lambda:False,Mock())

    def test_failure_report(self):
        self.assertIn("Vulkan", diagnostics.setup_failure(RuntimeError("Vulkan placement unknown")))
        self.assertIn("1 removed",benchmark.timing_changes(PAIR,SRT))

    def test_xxl_banner(self):
        for name, expected in [(b"CPU","CPU"), (b"CUDA:0","GPU"), (b"AMD Radeon 890M","GPU")]:
            stream = io.BytesIO(b"Standalone Faster-Whisper-XXL r245.4 running on: " + name)
            self.assertEqual(diagnostics.xxl_device(stream),expected)
        self.assertEqual(diagnostics.xxl_device(io.BytesIO(b"request cuda:0")), "unknown")

    def test_vulkan_process_memory(self):
        log = self.root/"log"
        log.touch()
        proc = Mock()
        proc.poll.return_value = None
        memory = Mock()
        memory.peak_mib.return_value = 4500
        debug = Mock()
        plamo.verify(log,self.root/"native",proc,lambda:False,debug,memory)
        self.assertIn("4500",debug.add.call_args.args[0])
        log.write_bytes(b"offloaded 0/36 layers to GPU")
        with self.assertRaises(RuntimeError):
            plamo.verify(log,self.root/"native",proc,lambda:False,debug,memory)
