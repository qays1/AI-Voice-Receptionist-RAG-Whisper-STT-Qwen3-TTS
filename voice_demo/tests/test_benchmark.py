import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from voice_demo.benchmark import edit_distance,normalize,errors,prepare_manifest,run_model
from voice_demo.capture import save_clip
from voice_demo.stt import Transcript,STTEngine
from voice_demo.dialogue import apply_turn,profile,today
from datetime import timedelta

class GuardTests(unittest.TestCase):
    def test_unclear_confirmation_does_not_book(self):
        p=profile("عيسى")
        p["draft"]={"name":"عيسى","date":(today()+timedelta(days=1)).isoformat(),"time":"19:30","guests":3}
        p["awaiting"]=True
        result={"action":"confirm","patch":{},"reply":"تم"}
        p,r=apply_turn(p,"وطعم",result)
        self.assertIsNone(p["booking"]);self.assertTrue(p["awaiting"])
        p,r=apply_turn(p,"تمام",result,uncertain=True)
        self.assertIsNone(p["booking"])
        p,r=apply_turn(p,"تمام",result)
        self.assertEqual(p["booking"]["guests"],3)

    def test_negated_cancellation_does_not_cancel(self):
        p=profile("عيسى")
        p["booking"]={"name":"عيسى","date":(today()+timedelta(days=1)).isoformat(),"time":"19:30","guests":3}
        p,r=apply_turn(p,"ما تلغي الحجز",{"action":"cancel","patch":{},"reply":"تم"})
        self.assertIsNotNone(p["booking"])
        p,r=apply_turn(p,"بدي ألغي الحجز",{"action":"cancel","patch":{},"reply":"تم"})
        self.assertIsNone(p["booking"])

class BenchmarkTests(unittest.TestCase):
    def test_normalization(self):
        self.assertEqual(normalize("أَهْلاً، الساعة ٧!"),"اهلا الساعة 7")
        self.assertEqual(edit_distance(["أ","ب"],["أ","ج","ب"]),1)
        self.assertEqual(errors("أَهلاً، كيفك؟","اهلا كيفك"),(0,2,0,8))

    def test_recording_requires_human_label(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            clip=save_clip(bytes(32000),"نص غير موثوق",root)
            manifest=root/"manifest.csv"
            with self.assertRaisesRegex(ValueError,"No human-verified"):
                prepare_manifest(manifest)
            with manifest.open(encoding="utf-8") as f:
                rows=list(csv.DictReader(f))
            self.assertEqual(rows[0]["reference_transcript"],"")
            rows[0]["reference_transcript"]="مرحبا";rows[0]["human_verified"]="yes"
            with manifest.open("w",encoding="utf-8",newline="") as f:
                w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
            out=prepare_manifest(manifest)
            self.assertEqual(out[0]["id"],clip);self.assertEqual(out[0]["duration_s"],1)

    def test_score_fake_engine(self):
        class Fake:
            def __init__(self,*a):pass
            def load(self):pass
            def warmup(self):pass
            def transcribe(self,pcm):return Transcript("مرحبا")
        with patch("voice_demo.benchmark.STTEngine",Fake):
            summ,rows=run_model("whisper:medium",[{"id":"1","reference":"مرحبا","pcm":bytes(32000),"duration_s":1.0}],"cpu")
            self.assertEqual(summ["wer_pct"],0)
            self.assertEqual(summ["cer_pct"],0)
            self.assertEqual(summ["successful"],1)

    def test_mlx_adapter_matches_live_decode_options(self):
        class Fake:
            def transcribe(self,x,**kwargs):
                self.options=kwargs
                assert x.dtype==np.float32
                return {"text":"مرحبا","segments":[{"text":"مرحبا","avg_logprob":-1.5,"no_speech_prob":.2}]}
        engine=STTEngine("mlx","fake/test")
        engine.mlx=Fake()
        result=engine.transcribe(bytes(32000))
        self.assertTrue(result.uncertain)
        self.assertEqual(engine.mlx.options["language"],"ar")
        self.assertEqual(engine.mlx.options["path_or_hf_repo"],"fake/test")

if __name__=="__main__":unittest.main()
