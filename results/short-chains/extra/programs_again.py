"""Why E gains on programs in stage again, and a recount of the main numbers. Made after the results were seen; not part of the study's rule.
Run in results/short-chains: python3 extra/programs_again.py"""
import collections, json
read = lambda n: [json.loads(l) for l in open(f"again/{n}.grades.jsonl")]
whole, E = read("base"), [r for k in range(3) for r in read(f"E{k}")]
base = [r for r in whole if r["sample"] >= 4]                       # replies 0-3 only give a question its length
strict = lambda r: r["knows"] and r["finished"] and r["closes"] == 1  # "right" as in again.md
mean = lambda x: sum(x) / len(x)

def table(rows):
    t = collections.defaultdict(list)
    for r in rows:
        t[r["id"]].append(r)
    return t

thinking = {q: mean([r["thinking_tokens"] for r in v]) for q, v in table(r for r in whole if r["sample"] < 4).items()}
b, e = table(base), table(E)
groups = {"long": [q for q in b if not q.startswith("code-") and thinking[q] >= 8192], "programs": [q for q in b if q.startswith("code-")]}
for name, ids in groups.items():
    tokens = [sum(mean([r["tokens"] for r in t[q]]) for q in ids) for t in (e, b)]
    gain = mean([mean([strict(r) for r in e[q]]) - mean([strict(r) for r in b[q]]) for q in ids])
    print(f"recount, {name}: {len(ids)} questions, saved {1 - tokens[0] / tokens[1]:.1%}, accuracy {100 * gain:+.1f} points")
print("\nprograms\n\n| | replies | right (again.md) | right, second </think> allowed | no program in the reply | right, of replies with a program |")
print("| --- " * 6 + "|")
for name, rows in {"base": base, "E, all seeds": E}.items():
    r = [x for x in rows if x["id"].startswith("code-")]
    none = sum(x["status"] == "NO PROGRAM" for x in r)
    loose = sum(x["knows"] for x in r)
    print(f"| {name} | {len(r)} | {mean([strict(x) for x in r]):.1%} | {loose/len(r):.1%} | {none/len(r):.1%} | {loose/(len(r)-none):.1%} |")
