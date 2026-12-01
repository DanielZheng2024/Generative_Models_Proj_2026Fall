import argparse
import contextlib
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import time

import cv2
import torch
from tools import run_infinity as api

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs"
SEED = 42
PROMPT = "A red city bicycle leaning against a white plaster wall, side view, thin black wheel spokes, soft afternoon sunlight, realistic photograph."
args = argparse.Namespace(
    model_path=str(ROOT / "weights/infinity_2b_reg.pth"),
    vae_path=str(ROOT / "weights/infinity_vae_d32reg.pth"),
    text_encoder_ckpt=str(ROOT / "weights/flan-t5-xl"),
    pn="1M", cfg_insertion_layer=0, vae_type=32, add_lvl_embeding_only_first_block=1,
    use_bit_label=1, model_type="infinity_2b", rope2d_each_sa_layer=1,
    rope2d_normalized_by_hw=2, use_scale_schedule_embedding=0, sampling_per_bits=1,
    text_channels=2048, apply_spatial_patchify=0, h_div_w_template=1.0,
    use_flex_attn=0, cache_dir=str(ROOT / "cache"), enable_model_cache=0,
    checkpoint_type="torch", bf16=1,
)

def main():
    torch.cuda.set_device(0)
    torch.manual_seed(SEED)
    load_start = time.perf_counter()
    tokenizer, text_encoder = api.load_tokenizer(args.text_encoder_ckpt)
    vae = api.load_visual_tokenizer(args).eval()
    model = api.load_transformer(vae, args).eval()
    torch.cuda.synchronize()
    load_s = time.perf_counter() - load_start
    load_peak = torch.cuda.max_memory_allocated()
    torch.cuda.empty_cache()
    schedule = [(1,h,w) for _,h,w in api.dynamic_resolution_h_w[1.0]["1M"]["scales"]]
    times, allocated, reserved = [], [], []
    warmup = []
    with torch.inference_mode():
        for idx in range(7):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            image = api.gen_one_img(model, vae, tokenizer, text_encoder, PROMPT,
                g_seed=SEED, gt_leak=0, gt_ls_Bl=None, cfg_list=3, tau_list=0.5,
                scale_schedule=schedule, cfg_insertion_layer=[0], vae_type=32,
                sampling_per_bits=1, enable_positive_prompt=0).cpu().numpy()
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            if idx < 2:
                warmup.append(elapsed)
            else:
                times.append(elapsed)
                allocated.append(torch.cuda.max_memory_allocated())
                reserved.append(torch.cuda.max_memory_reserved())
    assert image.shape == (1024,1024,3) and image.std() > 2
    path = OUTPUT / "infinity-2b-bicycle.png"
    assert cv2.imwrite(str(path), image)
    check = cv2.imread(str(path))
    assert check.shape == image.shape and (check == image).all()
    result = dict(model="Infinity-2B", source_commit="9f9fcd1de7ead377ddf1106db1249a35f3a59143",
        device=torch.cuda.get_device_name(), physical_gpu=os.environ["CUDA_VISIBLE_DEVICES"],
        torch_version=torch.__version__, cuda_version=torch.version.cuda, prompt=PROMPT, seed=SEED,
        resolution=[1024,1024], batch_size=1, cfg=3, tau=0.5, scale_schedule=schedule,
        timer="prompt tokenization, text encoder, autoregressive sampling, VAE decode and transfer to CPU; excludes PNG write and weight loading",
        model_load_s=load_s, model_load_peak_allocated_bytes=load_peak, warmup_s=warmup,
        measured_s=times, median_s=statistics.median(times),
        peak_allocated_bytes=max(allocated), peak_reserved_bytes=max(reserved),
        image_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    (OUTPUT / "baseline.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result),flush=True)

if __name__ == "__main__":
    main()
