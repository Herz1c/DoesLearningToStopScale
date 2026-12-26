"""Rollouts + forced answers + per-token scores -> the static viewer's data files.

    python entropy_viz/export.py --runs runs/entropy_4b --data data/entropy_4b.jsonl --out entropy_viz/viewer/data

Writes <out>/index.js (questions, traces and per-paragraph summaries for the aggregate view) and one
<out>/t/<trace id>.js per rollout (token pieces, every scorer's per-token arrays, forced answers). Both are
plain <script> files, so entropy_viz/viewer/index.html works when opened from disk (file://), no server.
Needs only the tokenizer (CPU).
"""

import argparse
import collections
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stopping.readouts import read, settled  # noqa: E402

MODEL = os.environ.get("BASE_MODEL", "Qwen/Qwen3-4B")


def pieces_of(tokenizer, ids):
    """Text of each token; a token that ends inside a multi-byte character gets "" and the character goes to
    the token that completes it."""
    out, buffer = [], []
    for i in ids:
        buffer.append(i)
        text = tokenizer.decode(buffer, skip_special_tokens=False)
        if "�" in text and len(buffer) < 8:
            out.append("")
            continue
        out.append(text)
        buffer = []
    return out


def mean(values):
    return sum(values) / len(values) if values else None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    arguments = parser.parse_args()

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    close_id = tokenizer.convert_tokens_to_ids("</think>")
    questions = [json.loads(line) for line in arguments.data.read_text(encoding="utf-8").splitlines() if line.strip()]

    scores, forced = collections.defaultdict(dict), collections.defaultdict(dict)
    for path in sorted((arguments.runs / "scores").glob("*__*.jsonl")):
        trace, scorer = path.stem.split("__")
        for r in read(path.parent, path.name):
            scores[(trace, r["question_id"], r["sample"])][scorer] = r
    for path in sorted((arguments.runs / "forced").glob("*__*.jsonl")):
        trace, scorer = path.stem.split("__")
        for r in read(path.parent, path.name):
            forced[(trace, r["question_id"], r["sample"])][scorer] = r["cuts"]

    traces = sorted({t for t, _, _ in scores} | {t for t, _, _ in forced})
    (arguments.out / "t").mkdir(parents=True, exist_ok=True)
    index = {"model": MODEL, "traces": traces, "questions": [], "items": []}
    for qid, q in enumerate(questions):
        index["questions"].append({"qid": qid, "source": q["source"], "part": q.get("part"), "name": q.get("name"),
                                   "prompt": q["prompt"][-1]["content"], "answer": q["answer"], "task": q["task"]})
    written = 0
    for trace in traces:
        for r in read(arguments.runs / trace, "rollouts*.jsonl"):
            key = (trace, r["question_id"], r["sample"])
            if key not in scores and key not in forced:
                continue
            ids = r["token_ids"]
            pieces = pieces_of(tokenizer, ids)
            raw = tokenizer.convert_ids_to_tokens(ids)
            think_end = ids.index(close_id) if close_id in ids else len(ids)
            paras = [i + 1 for i, piece in enumerate(raw) if piece.endswith("ĊĊ") and i + 1 < len(ids)]
            spans, start = [], 0                       # thinking paragraphs, then the answer as one span
            for b in [b for b in paras if b <= think_end] + [think_end]:
                if b > start:
                    spans.append([start, b])
                start = b
            if think_end < len(ids):
                spans.append([think_end, len(ids)])
            tid = f"{trace}-{r['question_id']}-{r['sample']}"
            summary, payload = {}, {}
            vocab = set()
            for scorer in sorted(set(scores.get(key, {})) | set(forced.get(key, {}))):
                s = scores.get(key, {}).get(scorer)
                cuts = forced.get(key, {}).get(scorer, [])
                point, first = settled(cuts) if cuts and all(cuts[-1]["right"]) else (None, None)
                para_stats = []
                if s:
                    for a, b in spans:
                        para_stats.append([a, b, round(mean(s["H"][a:b]), 3), round(-mean(s["lp"][a:b]), 3),
                                           round(mean(s["V"][a:b]), 3)])
                    for row in s["ti"]:
                        vocab.update(row)
                summary[scorer] = {"paras": para_stats, "cuts": [[c["cut"], sum(c["right"]), len(c["right"])] for c in cuts],
                                   "settled": point, "first_right": first,
                                   "meanH_think": round(mean(s["H"][:think_end]), 3) if s and think_end else None}
                payload[scorer] = {"H": s["H"], "V": s["V"], "lp": s["lp"], "rk": s["rk"],
                                   "ti": s["ti"], "tp": s["tp"]} if s else None
            trace_data = {"tid": tid, "pieces": pieces, "think_end": think_end, "spans": spans,
                          "scorers": payload,
                          "forced": {sc: forced.get(key, {}).get(sc, []) for sc in summary},
                          "vocab": {i: tokenizer.decode([i]) for i in sorted(vocab)}}
            (arguments.out / "t" / f"{tid}.js").write_text(
                "EV_LOAD(" + json.dumps(trace_data, separators=(",", ":")) + ");\n", encoding="utf-8")
            index["items"].append({"tid": tid, "trace": trace, "qid": r["question_id"], "sample": r["sample"],
                                   "correct": r["correct"], "knows": r["knows"], "tokens": r["tokens"],
                                   "thinking_tokens": r["thinking_tokens"], "closed": r["closed"],
                                   "finished": r["finished"], "think_end": think_end, "summary": summary})
            written += 1
    (arguments.out / "index.js").write_text("window.EV_INDEX = " + json.dumps(index, separators=(",", ":")) + ";\n",
                                            encoding="utf-8")
    print(f"{arguments.out}: {written} traces, {len(questions)} questions, models {traces}")


if __name__ == "__main__":
    main()
