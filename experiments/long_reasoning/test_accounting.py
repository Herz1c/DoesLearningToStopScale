import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from . import submit


class AccountingTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        (root/"e1").mkdir()
        (root/"e0").mkdir()
        (root/"e0/reader.json").write_text(json.dumps({"decision":"pass","caps":{"math":4096}}))
        self.state = ""
        self.calls = []
        self.root = root
        self.jobs = {"F6":dict(id="55",state="PENDING",reserved_hours=.5,gpus=1)}
        mocked = patch.multiple(submit,root=root,ledger=root/"ledger.json",jobs=self.jobs,
                                command=self.fake,create=True)
        mocked.start()
        self.addCleanup(mocked.stop)

    def fake(self,*cmd):
        if cmd[0]=="sacct" or (cmd[0]=="scontrol" and not self.state):
            raise subprocess.CalledProcessError(1,cmd)
        if cmd[0]=="scontrol":
            name = "F6" if cmd[-1]=="55" else "F1"
            return f"JobId={cmd[-1]} JobName=stopv3-{name} JobState={self.state} ExitCode=0:0"
        if cmd[0]=="sbatch":
            self.calls.append(cmd)
            return "56"
        return ""

    def test_outage_and_return(self):
        (self.root/"e1/smoke.ok").touch()
        self.assertEqual(submit.main(),"WAIT")
        self.assertFalse(self.calls)
        self.state="COMPLETED"
        self.assertEqual(submit.main(),"WAIT")
        self.assertNotIn("elapsed_seconds",self.jobs["F6"])
        self.assertTrue(self.jobs["F6"]["accounting_pending"])
        self.state="RUNNING"
        self.assertEqual(submit.main(),"WAIT")
        self.state="COMPLETED"
        (self.root/"e1/dev.ok").touch()
        self.assertEqual(submit.main(),"DONE")
        self.assertEqual(len(self.calls),1)
        self.assertIn("--time=420",self.calls[0])

    def test_missing_marker(self):
        self.state="COMPLETED"
        self.assertEqual(submit.main(),"FAILED")
        self.assertFalse(self.calls)

    def test_timeout(self):
        (self.root/"e1/smoke.ok").touch()
        self.state="TIMEOUT"
        self.assertEqual(submit.main(),"FAILED")
        self.assertFalse(self.calls)
