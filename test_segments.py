from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, patch
import wave

import segments
import subtitles
from test_engine import SRT


class Segments(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.video = self.root/"clip.01.mp4"
        self.video.touch()

    def test_plan(self):
        for length in [1,27000,28001,50000,1620000]:
            clips = segments.plan(length, [(24000,25000)])
            self.assertEqual(clips[0].start,0)
            self.assertEqual(clips[-1].end,length)
            self.assertTrue(all(0<=c.start<=c.left<c.right<=c.end<=length for c in clips))
            self.assertTrue(all(c.end-c.start<=30000 for c in clips))
            for a,b in zip(clips, clips[1:]):
                self.assertEqual(a.right,b.left)
                self.assertGreater(a.end,b.start)
        self.assertEqual(clips[0].right,24500)
        self.assertEqual(clips[0].end,25100)

    def test_offsets(self):
        clip = segments.Clip(3600123,3600123,3605123,3605123)
        rows = segments.cues(SRT,clip)
        text = segments.stitch([(clip, rows)])
        self.assertIn("01:00:00,123 --> 01:00:01,123", text)

    def test_overlap(self):
        first,second = segments.plan(49000,[])
        joined = segments.stitch([
            (first,[(100,900,"first"),(24200,26000,"same")]),
            (second,[(24100,26100,"same"),(27000,27500,"next")])])
        self.assertEqual([r[2] for r in subtitles.parse(joined)],["first","same","next"])

    def test_silent_clip(self):
        first,second = segments.plan(49000,[])
        result = segments.stitch([(first,[]),(second,[(26300,28900,"after")])])
        self.assertIn("00:00:26,300", result)
        with self.assertRaises(ValueError):
            segments.stitch([(first,[]),(second,[])])

    def test_reuse(self):
        self.video.with_suffix(".ja.srt").write_text(SRT,encoding="utf-8")
        self.video.with_suffix(".en.srt").write_text(SRT,encoding="utf-8")
        self.assertEqual(segments.prepare([self.video],"plamo"),({},True,True))
        dest = segments.output_for(self.video)
        dest.with_suffix(".ja.srt").write_text(SRT,encoding="utf-8")
        self.assertEqual(segments.prepare([self.video],"plamo"),({},False,True))
        self.assertEqual(dest.with_suffix(".ja.srt").name,"clip.01.segmented.ja.srt")

    def test_failure_never_publishes_partial(self):
        def extract(video, wav, *args):
            with wave.open(str(wav),"wb") as f:
                f.setparams((1,2,16000,0,"NONE","NONE"))
                f.writeframes(b"\x01\x01"*400000+b"\x02\x02"*400000)
            return []
        def invoke(exe,args,*rest):
            out = Path(args[args.index("--output_dir")+1])
            (out/"part000000.srt").write_text(SRT,encoding="utf-8")
        with patch.object(segments,"CACHE",self.root/"cache"),patch.object(segments,"extract",extract),patch("engine.invoke",invoke):
            failed = segments.queue([self.video],self.video,"cpu","Balanced","plamo",("ja",),Mock(),Mock(),lambda:False,Mock())
            self.assertEqual(failed,{0})
            self.assertFalse(self.video.with_suffix(".segmented.ja.srt").exists())
            self.assertEqual(len(list(segments.CACHE.iterdir())),1)

    @unittest.skipUnless(shutil.which("ffmpeg"), "requires FFmpeg")
    def test_ffmpeg(self):
        wav = self.root/"out.wav"
        source = self.root/"music.wav"
        subprocess.run(["ffmpeg","-loglevel","error","-f","lavfi","-i",
                        "sine=frequency=440:duration=48","-af","volume=enable='between(t,23,25)':volume=0",
                        "-ar","48000","-ac","2",source],check=True)
        pauses = segments.extract(source,wav,Path(shutil.which("ffmpeg")),lambda:False)
        with wave.open(str(wav)) as audio:
            self.assertEqual((audio.getnchannels(), audio.getframerate(), audio.getsampwidth()),(1,16000,2))
            first,second = segments.plan(audio.getnframes()//16,pauses)
            self.assertLess(abs(first.right-24000),100)
            path = self.root/"test.wav"
            segments.slice_wav(audio,second,path)
            with wave.open(str(path)) as sliced:
                self.assertEqual(sliced.getnframes(),(second.end-second.start)*16)
