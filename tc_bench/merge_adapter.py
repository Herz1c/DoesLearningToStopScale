"""Merges the 27B LoRA adapter into a full bf16 checkpoint that vLLM serves like any released model.

    python tc_bench/merge_adapter.py --adapter checkpoints/27b/grpo --out checkpoints/27b/merged_grpo
    python tc_bench/merge_adapter.py --check-mtp <model dir or hub id>

Why merge instead of serving the adapter: ThinkingCap is a full checkpoint served with MTP speculative decoding,
images and tool parsing; vLLM's LoRA path does not combine with all of those, and the "same serving settings"
condition needs our model on exactly the same path. The merge works on the safetensors shards directly:
W <- W + (alpha / r) * B @ A for the 256 targeted matrices (computed in fp32, stored in bf16), and every other
tensor - the vision tower, the MTP drafter, norms, embeddings - is copied unchanged. The adapter was trained on the
text-only class (Qwen3_5ForCausalLM: model.layers.N...), the released checkpoint names the same weights
model.language_model.layers.N...
"""

import argparse
import json
import shutil
import sys
from pathlib import Path


def snapshot(model, revision=None):
    path = Path(model)
    if path.is_dir():
        return path
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(model, revision=revision))


def check_mtp(model):
    index = json.loads((snapshot(model) / "model.safetensors.index.json").read_text())["weight_map"]
    mtp = [k for k in index if k.startswith("mtp.")]
    visual = [k for k in index if k.startswith("model.visual.")]
    print(f"{model}: {len(index)} tensors, {len(mtp)} MTP, {len(visual)} vision")
    return bool(mtp) and bool(visual)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="Qwen/Qwen3.8-27B")
    parser.add_argument("--revision", default="37561816e66b5b9153b1b64c10968c18c1e6f4a0")
    parser.add_argument("--adapter")
    parser.add_argument("--out")
    parser.add_argument("--check-mtp", help="only report whether a checkpoint has MTP and vision weights")
    arguments = parser.parse_args()
    if arguments.check_mtp:
        sys.exit(0 if check_mtp(arguments.check_mtp) else 1)

    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    base = snapshot(arguments.base, arguments.revision)
    adapter = Path(arguments.adapter)
    out = Path(arguments.out)
    config = json.loads((adapter / "adapter_config.json").read_text())
    assert config["peft_type"] == "LORA" and not config.get("use_dora") and not config.get("use_rslora")
    scale = config["lora_alpha"] / config["r"]

    lora = {}
    with safe_open(adapter / "adapter_model.safetensors", "pt") as f:
        for key in f.keys():
            # base_model.model.model.layers.3.self_attn.q_proj.lora_A.weight -> model.language_model.layers.3...
            module, part = key.rsplit(".lora_", 1)
            target = module.replace("base_model.model.model.layers.", "model.language_model.layers.", 1) + ".weight"
            lora.setdefault(target, {})[part.split(".")[0]] = f.get_tensor(key)
    print(f"adapter: {len(lora)} matrices, scale {scale}")

    index = json.loads((base / "model.safetensors.index.json").read_text())
    missing = [k for k in lora if k not in index["weight_map"]]
    if missing:
        sys.exit(f"adapter targets not in the base checkpoint: {missing[:5]}")

    tmp = out.with_name(out.name + ".partial")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    for item in base.iterdir():           # config, tokenizer, chat template, processor configs, index
        if not item.name.endswith(".safetensors"):
            shutil.copy(item.resolve(), tmp / item.name)

    merged = 0
    for shard in sorted(set(index["weight_map"].values())):
        tensors = {}
        with safe_open(base / shard, "pt") as f:
            metadata = f.metadata()
            for key in f.keys():
                tensor = f.get_tensor(key)
                if key in lora:
                    a, b = lora[key]["A"].float(), lora[key]["B"].float()
                    assert tuple(tensor.shape) == (b.shape[0], a.shape[1]), (key, tensor.shape, a.shape, b.shape)
                    tensor = (tensor.float() + scale * (b @ a)).to(tensor.dtype)
                    merged += 1
                tensors[key] = tensor.contiguous()
        save_file(tensors, tmp / shard, metadata=metadata or {"format": "pt"})
        print(f"  {shard}: {len(tensors)} tensors", flush=True)
    if merged != len(lora):
        sys.exit(f"merged {merged} of {len(lora)} matrices")
    (tmp / "merge_info.json").write_text(json.dumps({
        "base": arguments.base, "revision": arguments.revision, "adapter": str(adapter.resolve()),
        "scale": scale, "merged_matrices": merged}, indent=1))
    shutil.rmtree(out, ignore_errors=True)
    tmp.rename(out)
    print(f"merged {merged} matrices into {out}")
    check_mtp(str(out))


if __name__ == "__main__":
    main()
