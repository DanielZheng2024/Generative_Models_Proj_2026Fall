"""Regenerate numerical summary and a before/after panel from the archived run."""
import csv
from collections import Counter
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

root = Path(__file__).resolve().parent
with (root/"pairs.csv").open() as f:
    rows = list(csv.DictReader(f))
assert len(rows) == 32 and len({(r["prompt"],r["seed"]) for r in rows}) == 16
def col(key):
    return np.array([float(r[key]) for r in rows])
def triplet(a):
    return {"mean":float(a.mean()), "median":float(np.median(a)),
            "minimum":float(a.min()), "maximum":float(a.max())}
keep,skip=col("keep_rank"),col("skip_rank")
assert np.array_equal(keep<=160,col("keep_selected")) and np.array_equal(skip<=160,col("skip_selected"))
improvements=col("target_skip_ref")-col("target_keep_ref")
global_gain=col("full_skip_ref")-col("full_keep_ref")
donor_gain=col("donor_skip_ref")-col("donor_keep_ref")
audit=[json.loads(line) for line in (root/"occupancy.jsonl").read_text().splitlines() if line.strip()]
checks=json.loads((root/"checks.json").read_text())
foreign_pids=sorted({p["pid"] for a in audit for d in a["devices"] for p in d["compute_processes"] if p["pid"]!=str(checks["pid"])})
changed_fraction=[]
for r in rows:
    folder=root/"images"/(r["prompt"]+"-"+r["seed"])
    with Image.open(folder/"skip.png") as a, Image.open(folder/("keep-"+r["target_id"]+".png")) as b:
        assert a.size==b.size==(1024,1024)
        changed_fraction.append(float(np.any(np.asarray(a)!=np.asarray(b),axis=2).mean()))
summary={"n_pairs":len(rows),"n_prompts":8,"n_prefixes":16,
         "rank_keep":triplet(keep),"rank_skip":triplet(skip),"rank_gain_skip_minus_keep":triplet(skip-keep),
         "better_rank_n":int((keep<skip).sum()),"keep_selected_n":int((keep<=160).sum()),
         "skip_selected_n":int((skip<=160).sum()),"selection_transitions_skip_to_keep":
         dict(Counter(f"{int(s<=160)}->{int(k<=160)}" for s,k in zip(skip,keep))),
         "whole_image_mae":triplet(col("image_mae")),"target_crop_mae":triplet(col("target_mae")),
         "psnr":triplet(col("image_psnr")),"fraction_changed_pixels":triplet(np.array(changed_fraction)),
         "target_crop_closer_to_dense_n":int((improvements>0).sum()),
         "target_crop_gain_vs_dense":triplet(improvements),"donor_crop_gain_vs_dense":triplet(donor_gain),
         "global_gain_vs_dense":triplet(global_gain),"whole_image_closer_to_dense_n":int((global_gain>0).sum()),
         "sampling":{"n":len(audit),"first":audit[0]["time"],"last":audit[-1]["time"],"unexpected_pids":foreign_pids},
         "png_count":len(list((root/"images").glob("*/*.png")))}
assert summary["png_count"]==64
(root/"summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
print(json.dumps(summary,indent=2))

def panel(r, filename):
    sub=root/"images"/(r["prompt"]+"-"+r["seed"])
    x=int(r["x10"])*32+16; y=int(r["y10"])*32+16
    l=min(max(x-48,0),928); t=min(max(y-48,0),928)
    region=(l,t,l+96,t+96)
    imgs=[Image.open(sub/f).convert("RGB") for f in ["skip.png","keep-"+r["target_id"]+".png","dense.png"]]
    a,b=map(lambda im:np.array(im.crop(region),dtype=np.int16),imgs[:2])
    diff=Image.fromarray(np.clip(4*np.abs(a-b),0,255).astype(np.uint8))
    canvas=Image.new("RGB",(960,490),"white")
    draw=ImageDraw.Draw(canvas)
    def font(size):
        try: return ImageFont.truetype("arial.ttf",size)
        except OSError: return ImageFont.load_default(size=size)
    for i,(im,label) in enumerate(zip(imgs,["Skip","Keep","Dense reference"])):
        v=im.resize((224,224),Image.Resampling.LANCZOS)
        vv=ImageDraw.Draw(v)
        vv.rectangle(tuple(round(c*224/1024) for c in region), outline="#d62525",width=2)
        off=8+i*238
        canvas.paste(v,(off,34))
        draw.text((off,6),label,fill="black",font=font(20))
        canvas.paste(im.crop(region).resize((208,208),Image.Resampling.NEAREST),(off,272))
    canvas.paste(diff.resize((208,208),Image.Resampling.NEAREST),(722,272))
    draw.text((722,240),"Absolute diff x4",fill="black",font=font(18))
    draw.text((722,55),r["prompt"].title()+" / seed "+r["seed"],fill="black",font=font(20))
    draw.text((722,100),"Scale 11 rank",fill="black",font=font(18))
    draw.text((722,129),"Skip: "+r["skip_rank"],fill="black",font=font(18))
    draw.text((722,155),"Keep: "+r["keep_rank"],fill="black",font=font(18))
    draw.text((722,181),"Cutoff: 160 / 1600",fill="black",font=font(17))
    canvas.save(root/filename)


panel(rows[0], "example.png")
panel(next(r for r in rows if r["skip_selected"]=="0" and r["keep_selected"]=="1"), "first-crossing.png")
