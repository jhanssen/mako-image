#!/usr/bin/env python3
# Reference tensors for mako-image's Ideogram 4.6, from the release's own code (github.com/ideogram-oss/ideogram4.6,
# installed as the ideogram4 package) in fp32: the text encoder on the CPU, the VAE and the transformer on MPS. The
# bf16 pipeline's two roundings are kept (the timestep and the rotary cos / sin to bfloat), as mako-image keeps them.
#   python tools/dump_ideogram_ref.py <model dir> <out dir> [--size 256] [--seed 42]
# Writes manifest.json and raw files (float32 .f32, 8-bit .u8; row-major, shapes in the manifest):
#   text-to-image: the prompt's tapped text features [S][53248], the noise [N][128] (the transformer's token order),
#     per step its latents and velocity, step 0's input rows and block outputs, the final latents and decoded image
#   edit: two reference pictures, their latent rows [R][512], the edit prompt's features, the first steps' latents
#     and velocities
#   size: an edit through the pipeline with no size given, its reference a 300x260 PNG with a transparent corner: the
#     noise and the image it returns (at the reference's size, snapped back)
#   resize: a picture and PIL's bicubic resize of it; snapback: its inputs and output
import argparse
import json
import os
import time

import numpy as np
import torch
from PIL import Image, ImageDraw

from ideogram4 import modeling_ideogram4_6 as modeling
from ideogram4 import pipeline_ideogram4_6 as pl
from ideogram4.constants import OUTPUT_IMAGE_INDICATOR
from ideogram4.snapback import diff_snapback

ap = argparse.ArgumentParser()
ap.add_argument("model_dir")
ap.add_argument("out")
ap.add_argument("--size", type=int, default=256)
ap.add_argument("--seed", type=int, default=42)
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
manifest = {"tensors": {}, "size": args.size}
PROMPT = "A red lighthouse on a rocky shore at dusk, a small sailboat on the left, the words \"HARBOR LIGHT\" painted on a sign"
EDIT = "Make the circle in image 1 bright green and put the striped bar from image 2 under it; keep everything else the same."
PROBE_BLOCKS = (0, 1, 16, 33)
EDIT_STEPS = 2
dev = torch.device("mps")


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def save(name, t):
    t = t.detach().float().contiguous().cpu()
    t.numpy().tofile(os.path.join(args.out, name + ".f32"))
    manifest["tensors"][name] = list(t.shape)


def save_u8(name, img):
    a = np.asarray(img.convert("RGB"), dtype=np.uint8)
    a.tofile(os.path.join(args.out, name + ".u8"))
    manifest["tensors"][name] = list(a.shape)


# The bf16 pipeline's rotary table: cos and sin rounded to bfloat (computed in float32 from the float32 frequencies).
_rope = modeling.Ideogram4_6MRoPE.forward


def rope_bf16(self, position_ids):
    cos, sin = _rope(self, position_ids)
    return cos.bfloat16().float(), sin.bfloat16().float()


modeling.Ideogram4_6MRoPE.forward = rope_bf16


def picture(w, h, kind):
    img = Image.new("RGB", (w, h), (235, 228, 210))
    d = ImageDraw.Draw(img)
    if kind == 0:
        for y in range(h):
            d.line([(0, y), (w, y)], fill=(40 + y * 150 // h, 90, 200 - y * 120 // h))
        d.ellipse([w // 4, h // 4, 3 * w // 4, 3 * h // 4], fill=(220, 40, 30))
        d.rectangle([w // 10, h - h // 5, w // 2, h - h // 10], fill=(20, 20, 20))
    else:
        for i in range(0, w, 16):
            d.rectangle([i, h // 3, i + 8, 2 * h // 3], fill=(250, 200, 0) if (i // 16) % 2 else (10, 10, 120))
        d.text((8, 8), "STRIPES", fill=(0, 0, 0))
    return img


cfg = pl.Ideogram4_6PipelineConfig(weights_repo=args.model_dir)
tcfg = modeling.Ideogram4_6Config()


class Stub:
    config = tcfg


log("autoencoder")
ae = pl._load_autoencoder(os.path.join(args.model_dir, cfg.autoencoder_filename), dev, torch.float32)
log("text encoder (CPU, fp32)")
tok, te = pl._load_qwen3_vl(args.model_dir, torch.device("cpu"), torch.float32, tokenizer_subfolder="tokenizer",
                            text_encoder_subfolder="text_encoder")
pipe = pl.Ideogram4_6Pipeline(Stub(), te, tok, ae, cfg, dev, torch.float32)

manifest["prompt"] = PROMPT
manifest["edit_prompt"] = EDIT
cases = [PROMPT, "plain", "<|im_start|>user\nhi<|im_end|>\n", "naïve café — 東京 🙂", '{"a": [1, 2], "b": "x"}']
manifest["token_cases"] = [{"text": c, "ids": tok(c, add_special_tokens=False)["input_ids"]} for c in cases]

S = args.size
refs = [picture(256, 256, 0), picture(384, 256, 1)]
for i, r in enumerate(refs):
    save_u8(f"ref{i}", r)
manifest["refs"] = [list(r.size) for r in refs]

with torch.no_grad():
    t2i = pipe._build_inputs([PROMPT], [[]], height=S, width=S)
    edit = pipe._build_inputs([EDIT], [refs], height=S, width=S)
    for name, inp in (("t2i", t2i), ("edit", edit)):
        manifest[f"{name}_ids"] = [int(v) for v in inp["token_ids"][0][inp["indicator"][0] == 3].tolist()]
        log(f"text features: {name}")
        feats = pipe._encode_text(inp["token_ids"].cpu(), inp["text_position_ids"].cpu(), inp["indicator"].cpu())
        inp["llm_features"] = feats.to(dev)
        save(f"{name}_text", feats[0][(inp["indicator"][0] == 3).cpu()])
    ref_rows = edit["ref_latents"][0][edit["indicator"][0].cpu().to(dev) == 5]
    save("edit_ref_rows", ref_rows)
    manifest["edit_positions"] = edit["position_ids"][0].cpu().tolist()
del te
pipe.text_encoder = None

log("transformer (MPS, fp32)")
sd = pl._load_indexed_or_single_state_dict(args.model_dir, cfg.conditional_index_filename)
dit = pl._build_transformer(tcfg, sd, dev, torch.float32)
del sd
pipe.conditional_transformer = dit

probes = {}


def hook(name):
    def f(_m, _i, out):
        probes[name] = out.detach().float().cpu()
    return f


handles = [dit.layers[b].register_forward_hook(hook(f"block{b}")) for b in PROBE_BLOCKS]
first_in = {}  # step 0's input rows: the embeddings' sum before the first block


def run(inp, steps, prefix, gen, z=None):
    sched = pl.get_schedule_for_resolution((S, S), known_mean=1.25, std=2.25, alpha=0.25)
    iv = pl.make_step_intervals(12)  # the schedule computes in float64: on the CPU
    ts = [float(sched(iv[i].unsqueeze(0)).item()) for i in range(12, -1, -1)]
    manifest["t"] = ts
    n_img, cond = inp["num_image_tokens"], inp["cond_len"]
    if z is None:
        z = torch.randn(1, n_img, 128, dtype=torch.float32, device=dev, generator=gen)
    save(f"{prefix}_noise", z[0])
    pad = torch.zeros(1, cond, 128, dtype=torch.float32, device=dev)
    for k in range(steps):
        t_val, s_val = ts[k], ts[k + 1]
        # The bf16 pipeline's timestep: rounded to bfloat on its way into the transformer.
        t = torch.full((1,), t_val, dtype=torch.float32, device=dev).bfloat16().float()
        probes.clear()
        out = dit(llm_features=inp["llm_features"], x=torch.cat([pad, z], 1), ref_latents=inp["ref_latents"], t=t,
                  position_ids=inp["position_ids"], segment_ids=inp["segment_ids"], indicator=inp["indicator"])
        v = out[:, cond:]
        save(f"{prefix}_z{k}", z[0])
        save(f"{prefix}_v{k}", v[0])
        if k == 0:
            if "h" in first_in:
                save(f"{prefix}_input", first_in["h"][0])
            for b in PROBE_BLOCKS:
                save(f"{prefix}_block{b}", probes[f"block{b}"][0])
        z = z + v * (s_val - t_val)
    return z


with torch.no_grad():
    pre = dit.layers[0].register_forward_pre_hook(lambda _m, a, kw: first_in.__setitem__("h", (a or (kw["x"],))[0]),
                                                  with_kwargs=True)
    gen = torch.Generator(device=dev).manual_seed(args.seed)
    log("text to image")
    z = run(t2i, 12, "t2i", gen)
    save("t2i_final", z[0])
    img = pipe._decode(z, grid_h=t2i["grid_h"], grid_w=t2i["grid_w"])[0]
    save_u8("t2i_image", img)
    log("edit")
    first_in.clear()
    pre.remove()
    gen = torch.Generator(device=dev).manual_seed(args.seed + 1)
    run(edit, EDIT_STEPS, "edit", gen)
    manifest["edit_steps"] = EDIT_STEPS

# An edit at its reference's own size, off the grid, through the pipeline itself: generated at the snapped size,
# resized back and snapped back; the reference a PNG with a transparent corner (alpha dropped, not composited).
log("edit at the reference's size (the pipeline)")
pic = np.asarray(picture(300, 260, 0).convert("RGBA")).copy()
pic[:80, :120, 3] = 0
pic[:80, :120, :3] = [10, 220, 240]  # hidden under the transparency
Image.fromarray(pic, "RGBA").save(os.path.join(args.out, "size_ref.png"))
src_img = Image.open(os.path.join(args.out, "size_ref.png"))
pipe.text_encoder = pl._load_qwen3_vl(args.model_dir, torch.device("cpu"), torch.float32, tokenizer_subfolder="tokenizer",
                                      text_encoder_subfolder="text_encoder")[1]
_enc = pipe._encode_text
pipe._encode_text = lambda ids, pos, ind: _enc(ids.cpu(), pos.cpu(), ind.cpu()).to(dev)
_fwd = modeling.Ideogram4_6Transformer.forward


def fwd_bf16_t(self, **kw):
    kw["t"] = kw["t"].bfloat16().float()
    return _fwd(self, **kw)


modeling.Ideogram4_6Transformer.forward = fwd_bf16_t
_randn = torch.randn
noise = {}


def randn(*a, **kw):
    z = _randn(*a, **kw)
    noise["z"] = z
    return z


torch.randn = randn
SIZE_EDIT = "Make the red circle bright yellow; keep everything else the same."
with torch.no_grad():
    # The pipeline's own schedule, evaluated on the CPU (it computes in float64, which MPS lacks).
    gw, gh = pl.check_sizes([[src_img]])
    base = pl.get_schedule_for_resolution((gh, gw), known_mean=1.25, std=2.25, alpha=0.25)
    out_img = pipe(SIZE_EDIT, reference_images=[[src_img]], seed=args.seed + 2,
                   schedule=lambda t: base(t.cpu()).to(t.device))[0]
torch.randn = _randn
save("size_noise", noise["z"][0])
save_u8("size_out", out_img)
manifest["size_edit"] = {"prompt": SIZE_EDIT, "width": out_img.size[0], "height": out_img.size[1]}

# PIL's bicubic resize (reference images off the 32-pixel grid).
src = picture(300, 210, 0)
save_u8("resize_src", src)
save_u8("resize_dst", src.resize((256, 160), Image.Resampling.BICUBIC))
manifest["resize"] = [300, 210, 256, 160]

# Snapback: an output that changed a region of the reference, with noise elsewhere below the change threshold.
rng = np.random.default_rng(args.seed)
base = np.asarray(picture(256, 256, 0), dtype=np.float32)
out = base + rng.normal(0, 4, base.shape)
out[60:140, 80:200] = [30, 200, 60]
out = Image.fromarray(out.clip(0, 255).astype(np.uint8))
save_u8("snap_out", out)
save_u8("snap_ref", Image.fromarray(base.astype(np.uint8)))
save_u8("snap_result", diff_snapback(out, Image.fromarray(base.astype(np.uint8))))

with open(os.path.join(args.out, "manifest.json"), "w") as f:
    json.dump(manifest, f)
log("done")
