"""Small CPU integration checks without allocation, decoding, or access to held-out inputs."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np

from . import policy, live, submit


class ControllerTests(unittest.TestCase):
    def test_scoring(self):
        x = np.arange(60).reshape(10,6)
        model = policy.fit(x, np.array([[0, .1, 200]]*10),[i//2 for i in range(10)])
        pred = policy.predict(model, x)
        self.assertTrue(np.allclose(pred[:,2],200))
        self.assertFalse(policy.decide(pred[0],.02,0,2)[1])
        self.assertTrue(policy.decide(pred[1],.02,1,2)[1])
        keys = [[i//2,0,i%2+1] for i in range(10)]
        self.assertEqual(policy.compare(keys,pred,pred,[0,1],.02,2)["exits"],2)

    def test_live(self):
        class Engine:
            def generate(self,inputs,params,**kwargs):
                for req, p in zip(inputs,params):
                    tokens = [271]*p.max_tokens if p.max_tokens>10 else [9]
                    reason = "length" if p.max_tokens>10 else "stop"
                    out = SimpleNamespace(token_ids=tokens,finish_reason=reason)
                    yield SimpleNamespace(prompt_token_ids=req["prompt_token_ids"],outputs=[out])
        path = dict(ids=[],q=0,j=0,index=0,streak=0,checks=[],prompt=[2],domain="code",force=False,done=False)
        model = policy.fit(np.ones((3,5)), np.array([[0,0,100]]*3), [1,2,3])
        meta = dict(elapsed_tokens=1024,domain="code")
        with patch.dict("sys.modules",vllm=SimpleNamespace(SamplingParams=SimpleNamespace)), \
             patch.object(live,"prefix_features",return_value=(SimpleNamespace(numpy=lambda:None),meta)):
            live.run_wave(Engine(),None,None,[path],dict(family="time",risk=.02,required=1),model,{271},{"code":8})
        self.assertTrue(path["force"] and path["finished"])
        self.assertEqual(len(path["ids"]),1027)
        self.assertEqual(path["ids"][-3:],[151668,271,9])

    def test_gate_and_budget(self):
        commands=[]
        def fake(*args):
            if args[0]=="sacct":
                return args[5]+"|COMPLETED|240|gres/gpu=1"
            if args[0]=="sbatch":
                commands.append(args)
                return str(len(commands))
            return ""
        with TemporaryDirectory() as d:
            root=Path(d)
            (root/"e0").mkdir()
            (root/"e1").mkdir()
            reader=root/"e0/reader.json"
            with patch.multiple(submit,root=root,ledger=root/"ledger.json",command=fake,jobs={},create=True):
                reader.write_text(json.dumps(dict(decision="hold",caps={})))
                self.assertEqual(submit.main(),"HOLD")
                self.assertEqual(commands,[])
                reader.write_text(json.dumps(dict(decision="pass",caps=dict(code=2048))))
                self.assertEqual(submit.main(),"WAIT")
                self.assertIn("--time=30",commands[0])
                (root/"e1/smoke.ok").touch()
                self.assertEqual(submit.main(),"WAIT")
                self.assertIn("--time=420",commands[1])
                (root/"e1/dev.ok").touch()
                self.assertEqual(submit.main(),"DONE")
                self.assertEqual(len(commands),2)
