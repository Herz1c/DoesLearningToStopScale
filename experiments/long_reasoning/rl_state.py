"""Checked restart from the last fully published optimizer and adapter pair."""
import json
from pathlib import Path
import subprocess
import tempfile

import torch
from safetensors.torch import load_file

FILES=("adapter_config.json","adapter_model.safetensors","optimizer.pt","rng.pt","log.jsonl","training_args.json")
ROOT=Path("runs/stop_v3/e3")


def check(source,queue):
    original=(source/"latest").is_dir()
    manifest=(ROOT/"step18.sha256").resolve() if original else "state.sha256"
    subprocess.run(["sha256sum","--quiet","-c",str(manifest)],cwd=source,check=True)
    rows=list(map(json.loads,(source/"log.jsonl").read_text().splitlines()))
    assert len(rows)==(18 if original else int(source.name[4:]))
    for i,step in enumerate(rows):
        assert step["step"]==i+1 and step["active"]>0
        assert step["eligible_groups"]==step["bonus_groups"]
        assert [(r["question_id"],r["sample"]) for r in step["graded"]]==[
            (q,k) for q in queue[16*i:16*(i+1)] for k in range(8)]
    model=load_file((source/"latest" if original else source)/"adapter_model.safetensors")
    assert len(model)==504 and all(torch.isfinite(p).all() for p in model.values())
    state=torch.load(source/"optimizer.pt",map_location="cpu",weights_only=True)
    assert len(state["state"])==len(model)
    for v in state["state"].values():
        assert int(v["step"])==len(rows)
        assert all(torch.isfinite(v[k]).all() for k in ("exp_avg","exp_avg_sq"))
    return rows


def save(out,model,optimizer,history,args):
    dest=out/f"step{len(history)}"
    assert not dest.exists()
    tmp=Path(tempfile.mkdtemp(prefix=".writing-",dir=out))
    model.save_pretrained(tmp,safe_serialization=True)
    torch.save(optimizer.state_dict(),tmp/"optimizer.pt")
    torch.save(dict(cpu=torch.random.get_rng_state(),cuda=torch.cuda.get_rng_state()),tmp/"rng.pt")
    with (tmp/"log.jsonl").open("x") as f:
        for record in history:
            print(json.dumps(record),file=f)
    metadata={k:str(v) for k,v in vars(args).items()}
    metadata.update(training_questions=802,resumed_after=18,completed=len(history))
    (tmp/"training_args.json").write_text(json.dumps(metadata,indent=2))
    with (tmp/"state.sha256").open("x") as f:
        subprocess.run(["sha256sum",*FILES],cwd=tmp,stdout=f,check=True)
    tmp.rename(dest)
    return dest
