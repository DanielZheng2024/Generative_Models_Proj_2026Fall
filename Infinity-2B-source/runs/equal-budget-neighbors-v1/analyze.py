"""Measure paired image fidelity and timing, and render blinded comparison sheets."""
import csv
import itertools
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
REFERENCE = HERE.parent / "scale10-pairs-v1" / "images"
METHODS = ("original", "random", "neighbor")
PATCH = 96


def read(path):
    image = cv2.imread(str(path))
    assert image is not None and image.shape == (1024, 1024, 3), path
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def luminance(image):
    return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32)


def ssim(a, b):
    def smooth(x):
        return cv2.GaussianBlur(x, (11, 11), 1.5)

    ma, mb = smooth(a), smooth(b)
    aa, bb = smooth(a * a) - ma * ma, smooth(b * b) - mb * mb
    ab = smooth(a * b) - ma * mb
    c1, c2 = (0.01 * 255)**2, (0.03 * 255)**2
    score = (2 * ma * mb + c1) * (2 * ab + c2) / ((ma * ma + mb * mb + c1) * (aa + bb + c2))
    return float(score[5:-5, 5:-5].mean())


def highpass(gray):
    return gray - cv2.GaussianBlur(gray, (9, 9), 1.4)


def patch_positions(detail):
    coords = []
    for y0, x0 in itertools.product((0, 512), repeat=2):
        candidates = itertools.product(range(y0, y0 + 512 - PATCH + 1, 32),
                                       range(x0, x0 + 512 - PATCH + 1, 32))
        def energy(point):
            y, x = point
            return np.square(detail[y:y+PATCH, x:x+PATCH]).mean()
        coords.append(max(candidates, key=energy))
    return coords


def mean_patch_mae(a, b, coords):
    delta = np.abs(a - b)
    return float(np.mean([delta[y:y+PATCH, x:x+PATCH].mean() for y, x in coords]))


def paired_delta(rows, candidate, comparator, metric):
    cases = {}
    for row in rows:
        cases.setdefault((row["prompt"], row["seed"]), {})[row["method"]] = row[metric]
    clusters = {}
    for (prompt, _), cells in cases.items():
        clusters.setdefault(prompt, []).append(cells[candidate] - cells[comparator])
    deltas = np.concatenate(list(clusters.values()))
    means = np.array([np.mean(values) for values in clusters.values()])
    rng = np.random.default_rng(945320)
    draws = rng.choice(means, (10000, len(means))).mean(axis=1)
    return dict(mean=float(deltas.mean()), median=float(np.median(deltas)),
                ci95_prompt_bootstrap=np.quantile(draws, (.025, .975)).tolist(),
                lower=int((deltas < 0).sum()), higher=int((deltas > 0).sum()))


def sheets(cases, lookup):
    # Read the images once for each panel. Codes are independently shuffled per case.
    rng = np.random.default_rng(836423)
    for page in range(0, len(cases), 4):
        preview = Image.new("RGB", (1080, 1140), "white")
        detail = Image.new("RGB", (848, 912), "white")
        draw, draw_detail = ImageDraw.Draw(preview), ImageDraw.Draw(detail)
        for i, case in enumerate(cases[page:page+4]):
            name, seed = case["prompt"], case["seed"]
            key = f"{name}-{seed}"
            dense = Image.fromarray(read(REFERENCE / key / "dense.png"))
            labels = list(rng.permutation(METHODS))
            lookup[key] = dict(zip("ABC", labels))
            draw.text((6, i * 285 + 6), key, fill="black")
            draw_detail.text((6, i * 228 + 5), key, fill="black")
            for j, (label, method) in enumerate(zip(("Ref", "A", "B", "C"), ("dense", *labels))):
                image = dense if method == "dense" else Image.fromarray(read(HERE / "images" / key / f"{method}.png"))
                draw.text((j * 270 + 8, i * 285 + 23), label, fill="black")
                draw_detail.text((j * 212 + 8, i * 228 + 17), label, fill="black")
                preview.paste(image.resize((252, 252), Image.Resampling.LANCZOS), (j * 270 + 8, i * 285 + 32))
                for k, (y, x) in enumerate(case["fixed_patch_yx"]):
                    crop = image.crop((x, y, x + PATCH, y + PATCH))
                    detail.paste(crop, (j * 212 + 8 + (k % 2) * PATCH, i * 228 + 30 + (k // 2) * PATCH))
        preview.save(HERE / f"overview-{page//4+1}.png")
        detail.save(HERE / f"detail-{page//4+1}.png")


def main():
    data = json.loads((HERE / "measurements.json").read_text())
    occupancy = [json.loads(line) for line in (HERE / "occupancy.jsonl").read_text().splitlines()]
    pids = {int(proc["pid"]) for row in occupancy for proc in row["devices"][0]["compute_processes"]}
    assert pids == {data["pid"]}, pids
    assert len(data["cases"]) == 16 and len(data["timings"]) == 144
    rows = []
    for case in data["cases"]:
        name, seed = case["prompt"], case["seed"]
        key = f"{name}-{seed}"
        dense = read(REFERENCE / key / "dense.png")
        gray_ref = luminance(dense)
        detail_ref = highpass(gray_ref)
        coords = patch_positions(detail_ref)
        case["fixed_patch_yx"] = coords
        for method in METHODS:
            image = read(HERE / "images" / key / f"{method}.png")
            gray = luminance(image)
            delta = image.astype(np.float32) - dense
            samples = [v for v in data["timings"] if (v["prompt"], v["seed"], v["method"]) == (name, seed, method)]
            assert len(samples) == data["repeats"]
            rows.append(dict(prompt=name, seed=seed, method=method,
                             rgb_mae=float(abs(delta).mean()),
                             psnr=float(10 * np.log10(255**2 / np.square(delta).mean())),
                             ssim=ssim(gray, gray_ref),
                             local_rgb_mae=mean_patch_mae(image.astype(np.float32), dense, coords),
                             local_highpass_mae=mean_patch_mae(highpass(gray), detail_ref, coords),
                             sample_median_ms=float(np.median([v["seconds"] * 1000 for v in samples])),
                             sample_median_vae_ms=float(np.median([v["vae_ms"] for v in samples]))))
    with (HERE / "per-image.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    metrics = list(rows[0])[3:]
    summary = {}
    for method in METHODS:
        times = [r["seconds"] * 1000 for r in data["timings"] if r["method"] == method]
        summary[method] = dict(
            means={k: float(np.mean([r[k] for r in rows if r["method"] == method])) for k in metrics},
            latency_ms_p50_p90=np.quantile(times, (.5, .9)).tolist(),
            latency_ms_range=[min(times), max(times)])
    comparisons = {}
    for candidate, comparator in (("random", "original"), ("neighbor", "original"), ("neighbor", "random")):
        comparisons[f"{candidate}-{comparator}"] = {m: paired_delta(rows, candidate, comparator, m) for m in metrics}
    output = dict(methods=summary, paired_delta=comparisons,
                  gpu=dict(samples=len(occupancy), pids=sorted(pids),
                           first=occupancy[0]["time"], last=occupancy[-1]["time"]),
                  local_patches={f"{c['prompt']}-{c['seed']}": c["fixed_patch_yx"] for c in data["cases"]})
    (HERE / "summary.json").write_text(json.dumps(output, indent=2) + "\n")
    lookup = {}
    sheets(data["cases"], lookup)
    (HERE / "visual-key.json").write_text(json.dumps(lookup, indent=2) + "\n")


if __name__ == "__main__":
    main()
