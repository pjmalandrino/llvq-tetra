#!/usr/bin/env python3
"""recipe.py for models of more than one family.

    recipe_any.py check  --model <id> --revision <sha> --out <dir>                              is this model read correctly?
    recipe_any.py blocks --model <id> --revision <sha> --out <dir> [any option of recipe.py]   the block stage
    recipe_any.py global --model <id> --revision <sha> --out <dir> --recon <blocks dir>/recon [any option of global_tune.py]

Nothing of the method is here. recipe.py, sink.py and global_tune.py read a model through the names of a Qwen3 block; the
family table of carto_any.py (`ARCHS`, one `Arch` a family) says which model has which part, and a part a family lacks (the
q and k norms of a Llama model) becomes the identity. This file only changes how the three stages load a model:

  1. carto_any.py loads it, and refuses it if its own forward pass is not the formula the method assumes;
  2. `trainable` refuses what that formula cannot see but the trainer would get wrong without a word.

Both stages take --revision: the global stage alone would read whatever `main` is in the local cache. --device is passed on as it
comes; which ones exist is said by sandbox.py and global_tune.py.

check prints the perplexity of the untouched model on the --eval-windows first WikiText-2 validation windows (20 by default)
by three paths: the block-by-block path the trainer uses, the trainer's evaluation, and transformers' own causal model.
"""
import argparse
import os
import runpy
import sys
from pathlib import Path

if __name__ == "__main__":
    os.environ["HF_HUB_OFFLINE"] = "1"
    _p = argparse.ArgumentParser(add_help=False)      # as recipe.py: thread counts come before numpy and torch
    _p.add_argument("--threads", type=int, default=4)
    for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[_v] = str(_p.parse_known_args()[0].threads)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import recipe  # noqa: E402  (first: it imports sandbox.py, which must come before numpy)
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import carto_any as ca  # noqa: E402

sb = recipe.sb


def trainable(model, name):
    """Refuses a model the trainer would mishandle although its forward pass is the formula of carto_any.py."""
    shapes = None
    for L, block in enumerate(model.layers):
        mods = {t: block.get_submodule(p) for t, p in sb.ch.PATHS.items()}
        biased = [t for t, m in mods.items() if m.bias is not None]
        if biased:
            raise SystemExit(f"{name}: block {L}, bias on {biased}. sandbox.ScaledLinear drops it. Refused.")
        found = {t: tuple(m.weight.shape) for t, m in mods.items()}
        shapes = shapes or found
        if found != shapes:
            raise SystemExit(f"{name}: block {L} has shapes {found}, block 0 {shapes}. The budget is one size for all. Refused.")
        # The trainer swaps a projection by setting its name on the attention or the MLP. Under a second name that
        # carto_any.expose added, the block's own forward pass would keep the old one.
        names = {n for n, _ in block.named_modules(remove_duplicate=False)}
        if len(names) != len({id(m) for _, m in block.named_modules(remove_duplicate=False)}):
            raise SystemExit(f"{name}: block {L} holds a part under two names. Training would swap only one. Refused.")


def load_model(model_id, revision):
    """What the three stages call to get a model."""
    import transformers
    ca.ct.check_head(model_id, revision, transformers.AutoConfig.from_pretrained(model_id, revision=revision))
    model = ca.load_model(model_id, revision)
    trainable(model, model_id)
    return model


@torch.no_grad()
def check(own, rest):
    import transformers
    a = sb.parse_args(["--eval-windows", "20", *rest, "--model", own.model, "--eval-split", "validation"])
    torch.set_num_threads(a.threads)
    cache = Path(a.cache) if a.cache else Path(a.out).parent / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    windows = sb.grid(sb.split_ids(own.model, own.revision, "validation", cache), a.eval_ctx)[: int(a.eval_windows)]
    model = load_model(own.model, own.revision).to(a.device)
    box = sb.Sandbox(model, "*=fp", a.out)
    box.start(windows)
    x = box.student
    for block in model.layers:
        x = box.forward_block(block, x)
    states = model.norm(x)
    causal = transformers.AutoModelForCausalLM.from_pretrained(own.model, revision=own.revision, dtype=torch.float32)
    causal = causal.eval().to(a.device)
    nll = np.zeros(2)
    for w, h in zip(windows, states):
        ids = torch.from_numpy(w).to(a.device)
        for j, logits in enumerate((h @ model.embed_tokens.weight.T, causal(input_ids=ids[None], use_cache=False).logits[0])):
            nll[j] += float(F.cross_entropy(logits[:-1], ids[1:], reduction="none").cpu().double().sum())
    blocks, plain = np.exp(nll / (windows.size - len(windows)))
    evaluation = sb.perplexity(model, windows, lambda _: None, "")["ppl"]
    print(f"perplexity on {len(windows)} validation windows of {a.eval_ctx}: block by block {blocks:.6f}, "
          f"the trainer's evaluation {evaluation:.6f}, transformers {plain:.6f}")


def global_stage(own, rest):
    argv = [*rest, "--model", own.model]
    a = recipe.ml.gt.parse_args(argv)
    if (Path(a.recon).resolve().parent / "sink").is_dir():      # the block stage stored the first position
        path = str(Path(recipe.sink.__file__).with_name("sink_global.py"))
        sys.argv = [path, *argv]
        runpy.run_path(path, run_name="__main__")
    else:
        recipe.ml.gt.main(a)


def main(argv):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    p.add_argument("stage", choices=("check", "blocks", "global"))
    stage, rest = argv[:1], argv[1:]
    stage = p.parse_args(stage).stage
    sb.ch.load_model = load_model               # the one place where the method is told about the family
    if stage == "blocks":
        return recipe.main(*recipe.parse_own(rest))
    q = argparse.ArgumentParser(prog=f"recipe_any.py {stage}", allow_abbrev=False)
    q.add_argument("--model", required=True)
    q.add_argument("--revision", required=True, help="commit sha, already in the local Hugging Face cache")
    own, rest = q.parse_known_args(rest)
    sb.local_revision = lambda _model, _revision=None: own.revision
    (check if stage == "check" else global_stage)(own, rest)


if __name__ == "__main__":
    main(sys.argv[1:])
