"""CPU checks for the reader decision and the controller cut logic."""
import unittest
from . import controller, reader
from stopping.find_stop_points import THINK_CLOSE, DOUBLE_NEWLINE


class Tokens:
    def convert_ids_to_tokens(self, ids):
        return ["ĊĊ" if t == DOUBLE_NEWLINE else "x" for t in ids]

    def apply_chat_template(self, messages, **kwargs):
        return "question"

    def __call__(self, text, **kwargs):
        return {"input_ids": [99]}

    def decode(self, ids, **kwargs):
        return "".join("\n\n" if t == DOUBLE_NEWLINE else "x" for t in ids)

    def encode(self, text, **kwargs):
        return [ord(c) for c in text]


def example():
    return dict(question_id=0, sample=0, prompt=[], domain="choice", task="multiple_choice",
                token_ids=[DOUBLE_NEWLINE]+[7]*2046+[DOUBLE_NEWLINE, 8, THINK_CLOSE, DOUBLE_NEWLINE, 5],
                closed=True, finished=True, correct=True)


class TestReader(unittest.TestCase):
    def test_decision(self):
        row = example()
        draws = list(reader.jobs(Tokens(), [row]))
        self.assertEqual(len(draws), 20)
        self.assertEqual(len({d["seed"] for d in draws}), 20)
        self.assertTrue(all(b["identical"] for b in draws if b["key"][3]=="end"))
        for b in draws:
            b["short"] = dict(correct=False, tokens=256, outcome="unfinished")
            b["long"] = dict(correct=True, tokens=300, outcome="correct")
        report = reader.summarize([row], draws)
        self.assertEqual(report["caps"], {"choice": 1024})
        self.assertEqual(report["construction"]["choice"], "current")
        for b in draws:
            b["long"] = b["short"]
        self.assertEqual(reader.summarize([row], draws)["decision"], "hold")

    def test_missing_and_unclosed(self):
        row = example()
        row["closed"] = False
        row["token_ids"] = [5]*32000
        self.assertEqual(list(reader.jobs(Tokens(), [row])), [])
        self.assertEqual(reader.summarize([row], [])["domains"]["choice"]["unclosed"], 1)

    def test_clipping(self):
        row = example()
        row["token_ids"] = [5]*32765+[THINK_CLOSE, DOUBLE_NEWLINE, 6]
        draws = list(reader.jobs(Tokens(), [row]))
        self.assertEqual(len(draws), 8)
        self.assertTrue(all(b["limit"]==1 and b["clipped"] for b in draws))

    def test_controller(self):
        row = example()
        policy = {"caps": {"choice": 256}}
        points = controller.cut_plan(Tokens(), row, [1024, 2048], policy)
        self.assertEqual(points, ([2048], []))
        jobs = list(controller.branches(Tokens(), row, 2048, policy))
        self.assertEqual(len(jobs), 5)
        self.assertEqual(jobs[-1]["input_ids"], [99]+row["token_ids"][:2048])
        jobs[0]["input_ids"].append(42)
        row["token_ids"][2049] = 123
        row["answer"] = "D"
        self.assertEqual(jobs[1:], list(controller.branches(Tokens(), row, 2048, policy))[1:])
        self.assertEqual(controller.cut_plan(Tokens(), row, [1024], {"caps": {}}), ([], [1024]))
