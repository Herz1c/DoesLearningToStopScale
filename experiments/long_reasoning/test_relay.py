"""Simulate both remote endpoints in isolated directories without opening any network connections."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from cryptography.exceptions import InvalidTag
from . import relay


class RemoteHandoff(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(os.chdir, Path.cwd())
        self.base = Path(tmp.name)
        self.host("rtx")
        self.host("perun")
        self.cloud = {}
        config = {"objects": {}, "chunk": 512}
        for name in ("forward","return"):
            config["objects"][name] = dict(key=os.urandom(32).hex(),put=[1]*64,get=[1]*64,delete=[1]*64)
        mock = patch.multiple(relay, config=config, request=self.transfer, create=True)
        mock.start()
        self.addCleanup(mock.stop)

    def transfer(self, group, method, index, data=None):
        key = group,index
        if method=="put":
            self.cloud[key] = data
        elif method=="delete":
            self.cloud.pop(key, None)
        else:
            return self.cloud.get(key)

    def host(self, name):
        root = self.base/name
        root.mkdir(exist_ok=True)
        os.chdir(root)
        relay.WORK.mkdir(exist_ok=True, parents=True)

    def fixture(self, names):
        for name in names:
            f = relay.R/name
            if name in ("e1","dev/e1"):
                f = f/"example.json"
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(os.urandom(900))
        if names==relay.FORWARD:
            f = relay.R/"dev/base/rollouts.jsonl"
            f.with_suffix(".sha256").write_text(f"{relay.sha(f)}  {f}\n")

    def test_roundtrip(self):
        for group, files, src, dst, state in (
            ("forward",relay.FORWARD,"rtx","perun","READY"),
            ("return",relay.BACK,"perun","rtx","DONE"),
        ):
            self.host(src)
            self.fixture(files)
            relay.publish(group,state)
            self.host(dst)
            self.assertEqual(relay.ingest(group),state)
            self.assertFalse(self.cloud)
            self.assertEqual(relay.ingest(group),state)
            self.host(src)
            relay.publish(group,state)
            self.assertFalse(self.cloud)

    def test_tampering(self):
        self.host("rtx")
        self.fixture(relay.FORWARD)
        relay.publish("forward","READY")
        self.host("perun")
        self.cloud["forward",0]=self.cloud["forward",1]
        with self.assertRaises(InvalidTag):
            relay.ingest("forward")
        self.assertFalse((relay.R/"handoff.sha256").exists())

    def test_failed_reader(self):
        self.host("rtx")
        relay.publish("forward","FAILED")
        self.host("perun")
        self.assertEqual(relay.step("perun"),"FAILED")
        self.host("rtx")
        self.assertEqual(relay.step("rtx"),"FAILED")
        self.assertFalse(self.cloud)


if __name__=="__main__":
    unittest.main()
