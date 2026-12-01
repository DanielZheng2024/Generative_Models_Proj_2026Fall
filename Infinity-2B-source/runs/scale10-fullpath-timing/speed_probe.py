"""Measure original Infinity and the sequential top-K policy from a cold prefix each call."""
import json
import os
import statistics
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from tools import run_infinity as api
from baseline import args
from experiment import BUDGETS, OUT as PREVIOUS, PROMPTS, Probe, SCHEDULE, SEEDS

HERE = Path(__file__).resolve().parent


class Sequential(Probe):
    def fork(self, model, rng, stage, summed):
        # Prefix is always None: no cached prefix to restore and no snapshot to create.
        return stage, summed

    def select(self, si, pn):
        score = F.interpolate(self.score, size=pn[1:], mode="bilinear", align_corners=False)
        order = torch.argsort(score.flatten(), descending=True, stable=True)
        return order[:BUDGETS[si - 9]].sort().values


@torch.inference_mode()
def main():
    torch.cuda.set_device(0)
    tokenizer, encoder = api.load_tokenizer(args.text_encoder_ckpt)
    vae = api.load_visual_tokenizer(args).eval()
    model = api.load_transformer(vae, args).eval()
    pruning = Sequential()
    start_decode = torch.cuda.Event(enable_timing=True)
    end_decode = torch.cuda.Event(enable_timing=True)
    decode = vae.decode

    def timed_decode(*a, **kw):
        start_decode.record()
        image = decode(*a, **kw)
        end_decode.record()
        return image

    vae.decode = timed_decode
    def run(mode, name, text, seed):
        model.paired_probe = pruning if mode == "pruned" else None
        assert pruning.prefix is None
        torch.cuda.synchronize()
        start = time.perf_counter()
        image = api.gen_one_img(model, vae, tokenizer, encoder, text, cfg_list=3, tau_list=0.5,
                    g_seed=seed, gt_leak=0, scale_schedule=SCHEDULE, cfg_insertion_layer=[0],
                    vae_type=32, sampling_per_bits=1).cpu().numpy()
        torch.cuda.synchronize()
        seconds = time.perf_counter()-start
        ref = PREVIOUS / "images" / f"{name}-{seed}" / ("skip.png" if mode=="pruned" else "dense.png")
        expected = cv2.imread(str(ref))
        assert np.array_equal(image, expected), (mode,name,seed)
        return dict(method=mode, prompt=name, seed=seed, seconds=seconds,
                    vae_ms=start_decode.elapsed_time(end_decode), reference_equal=True)

    for _ in range(2):
        for mode in ["dense","pruned"]:
            run(mode,*PROMPTS[0],SEEDS[0])
    rows = []
    for name, prompt in PROMPTS:
        for i,seed in enumerate(SEEDS):
            for mode in (["dense","pruned"] if i==0 else ["pruned","dense"]):
                rows.append(run(mode,name,prompt,seed))
    result = dict(pid=os.getpid(), gpu=os.environ["CUDA_VISIBLE_DEVICES"], budgets=BUDGETS,
                  warmups_per_method=2, runs=rows)
    (HERE/"timings.json").write_text(json.dumps(result,indent=2)+"\n")
    print("TIMING COMPLETE",len(rows),flush=True)

if __name__=="__main__":
    main()

