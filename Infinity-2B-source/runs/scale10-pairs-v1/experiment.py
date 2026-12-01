"""Paired scale-10 token swaps on an instrumented copy of official Infinity-2B."""
import csv
import hashlib
import json
import math
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from tools import run_infinity as api
from baseline import args, PROMPT, ROOT

OUT = Path(__file__).resolve().parent
PROMPTS = [
    ("bicycle", PROMPT),
    ("glasses", "Thin round wire-frame eyeglasses on a pale wooden table, overhead photograph."),
    ("wheel", "A red Ferris wheel with white spokes seen against a clear blue sky, realistic photograph."),
    ("woven", "A tightly woven wicker basket on a stone floor, close-up photograph."),
    ("brick", "A brick wall with a small green plant growing in a crack, detailed photograph."),
    ("vase", "A plain white ceramic vase on a smooth grey background, soft studio lighting."),
    ("boats", "Two small yellow boats on a calm blue lake, a distant tree line, realistic photograph."),
    ("chair", "A red wooden chair and a blue cushion in front of a cream wall, realistic photograph."),
]
SEEDS = [42, 137]
BUDGETS = [205, 160, 115, 41]
SCHEDULE = [(1,h,w) for _,h,w in api.dynamic_resolution_h_w[1.0]["1M"]["scales"]]


class Probe:
    def __init__(self):
        self.prefix = None
        self.mode = "dense"
        self.target = self.donor = None
        self.score = None
        self.records = {}

    def fork(self, model, rng, stage, summed):
        layers = [b.sa for b in model.unregistered_blocks]
        if self.prefix is None:
            caches = [(sa.cached_k, sa.cached_v) for sa in layers]
            assert len(caches) == 32
            assert all(k.shape[2] == sum(h*w for _,h,w in SCHEDULE[:9]) for k,v in caches)
            self.prefix = stage.clone(), summed.clone(), self.score.clone(), rng.get_state(), caches
        stage0, summed0, score0, state, caches = self.prefix
        for sa, (k,v) in zip(layers, caches):
            sa.cached_k, sa.cached_v = k,v  # upstream extends caches with out-of-place torch.cat
        rng.set_state(state)
        self.score = score0.clone()
        return stage0.clone(), summed0.clone()

    def observe_update(self, before, after):
        self.score = (1 - F.cosine_similarity(before.float(), after.float(), dim=1)).clamp_min(0)

    def select(self, si, pn):
        scores = F.interpolate(self.score, size=pn[1:], mode="bilinear", align_corners=False).flatten()
        order = torch.argsort(scores, descending=True, stable=True)
        ranks = torch.argsort(order) + 1
        if self.mode == "dense":
            chosen = None
        elif self.mode == "identity":
            chosen = torch.arange(order.numel(), device=order.device)
        else:
            chosen = order[:BUDGETS[si-9]].clone()
            if si == 9 and self.mode == "keep":
                assert not (chosen == self.target).any() and (chosen == self.donor).sum() == 1
                chosen[chosen == self.donor] = self.target
            chosen = chosen.sort().values
            assert chosen.unique().numel() == BUDGETS[si-9]
        self.records[si] = (ranks.cpu().numpy(), scores.cpu().numpy(),
                            None if chosen is None else chosen.cpu().numpy())
        return chosen

    @staticmethod
    def select_rope(tables, schedule, si, selected):
        key = str(tuple(schedule))
        table = tables[key]
        start = sum(h*w for _,h,w in schedule[:si])
        # Upstream apply_rotary_emb slices [start:start+L]. Keep its global offset.
        subset = table.index_select(4, selected.to(table.device) + start)
        return {key:torch.cat((table[:,:,:,:,:start], subset), dim=4)}


def image_diff(a,b):
    delta = a.astype(np.float32) - b.astype(np.float32)
    return float(np.abs(delta).mean())


def crop(im, pos):
    y,x=divmod(pos,32)
    cy,cx=y*32+16,x*32+16
    y0,x0=min(max(0,cy-48),928),min(max(0,cx-48),928)
    return im[y0:y0+96,x0:x0+96]


def targets(ranks, prefix_id):
    # Two score-marginal nonmembers, sampled before looking at any scale-11 or image outcome.
    rng = np.random.default_rng(87011 + prefix_id)
    picks = rng.choice(np.flatnonzero((ranks >= 206) & (ranks <= 237)), size=2, replace=False)
    pairs=[]
    for target in picks:
        y,x=divmod(int(target),32)
        pool=[int(p) for p in np.flatnonzero((ranks >= 174) & (ranks <= 205))
              if max(abs(int(p)//32-y),abs(int(p)%32-x)) >= 8]
        if not pool:
            raise ValueError("No spatially separated marginal donor")
        pairs.append((int(target),int(rng.choice(pool))))
    return pairs


def save_image(path, im):
    assert im.shape==(1024,1024,3) and cv2.imwrite(str(path), im)


@torch.inference_mode()
def main():
    torch.cuda.set_device(0)
    print("PID",os.getpid(),"GPU",os.environ["CUDA_VISIBLE_DEVICES"],flush=True)
    tokenizer, enc=api.load_tokenizer(args.text_encoder_ckpt)
    vae=api.load_visual_tokenizer(args).eval()
    model=api.load_transformer(vae,args).eval()
    rows=[]
    for i,(name,prompt) in enumerate(PROMPTS):
        for j,seed in enumerate(SEEDS):
            folder=OUT/"images"/f"{name}-{seed}"
            folder.mkdir(parents=True,exist_ok=True)
            def generate():
                return api.gen_one_img(model,vae,tokenizer,enc,prompt,g_seed=seed,gt_leak=0,
                          cfg_list=3,tau_list=0.5,scale_schedule=SCHEDULE,cfg_insertion_layer=[0],
                          vae_type=32,sampling_per_bits=1).cpu().numpy()
            check=i==j==0
            model.paired_probe=None
            if check:
                official=generate()
            probe=Probe()
            model.paired_probe=probe
            dense=generate()
            save_image(folder/"dense.png",dense)
            if check:
                probe.mode="identity"
                ident=generate()
                assert np.array_equal(official,dense) and np.array_equal(official,ident)
                prev=cv2.imread(str(ROOT/"outputs/infinity-2b-bicycle.png"))
                (OUT/"checks.json").write_text(json.dumps(dict(official_equals_dense=True,
                    all_tokens_resume_equals_official=True,equals_archived_bicycle=bool(np.array_equal(prev,official)),
                    budgets=BUDGETS,source_sha256="42cbb62146c7cf25e3439dcdb0fc1abba031a6114f72be4ac660b76962bbc4b4",
                    pid=os.getpid(),physical_gpu=os.environ["CUDA_VISIBLE_DEVICES"],prompts=PROMPTS,seeds=SEEDS),indent=2))
            probe.mode="skip"
            skip=generate()
            save_image(folder/"skip.png",skip)
            r10=probe.records[9][0].copy()
            rs,ss,_=probe.records[10]
            base_sets={s:rec[2].copy() for s,rec in probe.records.items()}
            for t,(target,donor) in enumerate(targets(r10,2*i+j)):
                probe.target,probe.donor,probe.mode=target,donor,"keep"
                keep=generate()
                ks=probe.records[9][2]
                assert set(ks)-set(base_sets[9])=={target}
                assert set(base_sets[9])-set(ks)=={donor}
                assert all(len(probe.records[s][2])==len(base_sets[s]) for s in base_sets)
                rk,sk,_=probe.records[10]
                y,x=divmod(target,32)
                y11,x11=math.floor((y+.5)*40/32),math.floor((x+.5)*40/32)
                cell=y11*40+x11
                save_image(folder/f"keep-{t}.png",keep)
                mse=float(np.square(skip.astype(np.float32)-keep.astype(np.float32)).mean())
                row=dict(prompt=name,seed=seed,target_id=t,y10=y,x10=x,donor_y=donor//32,donor_x=donor%32,
                    target_rank10=int(r10[target]),donor_rank10=int(r10[donor]),y11=y11,x11=x11,
                    skip_rank=int(rs[cell]),keep_rank=int(rk[cell]),skip_selected=int(rs[cell]<=160),
                    keep_selected=int(rk[cell]<=160),skip_score=float(ss[cell]),keep_score=float(sk[cell]),
                    skip_ties=int((ss==ss[cell]).sum()),keep_ties=int((sk==sk[cell]).sum()),
                    image_mae=image_diff(keep,skip),image_psnr=10*math.log10(255**2/max(mse,1e-20)),
                    target_mae=image_diff(crop(keep,target),crop(skip,target)),
                    target_skip_ref=image_diff(crop(skip,target),crop(dense,target)),
                    target_keep_ref=image_diff(crop(keep,target),crop(dense,target)),
                    donor_skip_ref=image_diff(crop(skip,donor),crop(dense,donor)),
                    donor_keep_ref=image_diff(crop(keep,donor),crop(dense,donor)),
                    full_skip_ref=image_diff(skip,dense),full_keep_ref=image_diff(keep,dense))
                rows.append(row)
            with (OUT/"pairs.csv").open("w",newline="") as f:
                wr=csv.DictWriter(f,fieldnames=rows[0]); wr.writeheader(); wr.writerows(rows)
            print("COMPLETED",name,seed,"pairs",len(rows),flush=True)
    assert len(rows)==32

if __name__=="__main__":
    main()

