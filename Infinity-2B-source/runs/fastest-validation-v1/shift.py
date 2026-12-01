"""Compare opposing reallocations at fixed total budget on fresh prompts."""

import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import torch

from generate import FULL, HERE, Pipeline, save_image, write_json


@torch.inference_mode()
def main():
    raw = (HERE / "shift-protocol.json").read_bytes()
    study = json.loads(raw)
    base = json.loads((FULL / "protocol.json").read_text())
    assert study["budgets"]["base"] == base["late_budget"]
    assert {sum(b) for b in study["budgets"].values()} == {262}
    assert all(b[-2:] == base["late_budget"][-2:] for b in study["budgets"].values())
    known = {item["metadata"]["prompt"] for item in base["items"]}
    assert len({item["prompt"] for item in study["items"]}) == len(study["items"])
    assert not any(item["prompt"] in known for item in study["items"])
    torch.cuda.set_device(0)
    pipe = Pipeline(base, Path("instrumented_forward.py"))
    warm = study["items"][0]["prompt"]
    pipe.render("dense", 0, warm)
    for budget in study["budgets"].values():
        pipe.render("merged_compiled50", 0, warm, budget)
    orders = tuple(itertools.permutations(study["budgets"]))
    rows = []
    Path("images").mkdir(exist_ok=True)
    for i, item in enumerate(study["items"]):
        for slot, seed in enumerate(study["seeds"]):
            stem = f"{i+1:02d}-{seed}"
            dense, _ = pipe.render("dense", seed, item["prompt"])
            save_image(Path("images") / f"{stem}-dense.png", dense)
            reference = dense.astype(np.int16)
            for position, method in enumerate(orders[(i*len(study["seeds"])+slot) % len(orders)]):
                image, time = pipe.render("merged_compiled50", seed, item["prompt"], study["budgets"][method])
                # Check both individually selected budgets and the merged group's two actual masks.
                assert [chosen.numel() for _, chosen, _ in pipe.selector.trace] == study["budgets"][method][:2]
                assert [s.numel() for s in pipe.runner.selection] == study["budgets"][method][-2:]
                file = Path("images") / f"{stem}-{method}.png"
                save_image(file, image)
                mae = float(np.abs(image.astype(np.int16) - reference).mean())
                rows.append(dict(case=i+1, seed=seed, method=method, position=position,
                                 filename=file.as_posix(), mae_vs_dense=mae, **time))
        print("COMPLETED", i+1, len(study["items"]), flush=True)
    write_json(Path("measurements.json"), dict(protocol_sha256=hashlib.sha256(raw).hexdigest(), rows=rows))


if __name__ == "__main__":
    main()
