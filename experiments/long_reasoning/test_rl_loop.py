"""CPU-only integration check of training records and audit, using a temporary output tree."""
import contextlib
import io
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

from . import rl_train as train, rl_audit as audit


class FakeEngine:
    def __init__(self,*args):
        self.close_id=2
        self.end_id=4
        self.tokenizer=None

    def answer(self,batch,group,**kw):
        return [dict(question_id=r["question_id"],sample=j,tokens=j+3,thinking_tokens=2,
                     readable=True,finished=True,correct=j<6,token_ids=[7,2]+[7]*j+[4],prompt_ids=[9],
                     domain=r["domain"]) for r in batch for j in range(group)]


class Tiny(torch.nn.Linear):
    def save_pretrained(self,path,**kw):
        path.mkdir(exist_ok=True)


def backward(model,ids,prompt_length,coefficient):
    (model.weight.sum()*coefficient*ids.numel()).backward()


class TestLoop(unittest.TestCase):
    def test_records(self):
        root=Path.cwd()
        tensor=torch.tensor
        with tempfile.TemporaryDirectory() as work, contextlib.chdir(work):
            audit.E.mkdir(parents=True)
            for name in ['split','inputs']:
                (audit.R/name).symlink_to(root/audit.R/name)
            for arm,mult in [('e3a','0'),('e3b','0.05')]:
                argv=['test','--split',str(audit.R/'split'),'--out',str(audit.C/arm),
                      '--bonus',mult,'--vllm-memory','0.70','--max-seqs','256']
                with (patch.object(train,'Engine',FakeEngine),
                      patch.object(train.chat,'think_ids',return_value=(1,2)),
                      patch.object(train,'logprob',backward),
                      patch.object(train,'trained_model',return_value=Tiny(1,1)),
                      patch.object(torch,'tensor',side_effect=lambda x,**kw:tensor(x)),
                      patch.object(sys,'argv',argv),contextlib.redirect_stdout(io.StringIO())):
                    train.main()
                    audit.export(arm)
                steps,rows=audit.read_run(arm)
                self.assertEqual(len(rows),6400)
                self.assertEqual(sum(r["bonus_groups"] for r in steps),800 if arm=="e3b" else 0)
            self.assertTrue((audit.R/'e3_comparison.csv').exists())
