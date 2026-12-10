#!/usr/bin/env python3
# Reference for mako-image's Ideogram 4.6 magic prompt, from the release's own code (the ideogram4 package's
# Qwen3VlLoraMagicPrompt) in fp32 on the CPU: the brief call's chat for one prompt, its token ids, and a greedy
# continuation of N tokens with the logits before each.
#   python tools/dump_ideogram_magic_ref.py <model dir> <out dir> [--tokens 32]
# Writes magic.json (the system prompt's key, the user turn, the prompt's ids, the tokens) and magic_logits.f32
# [N][vocab].
import argparse
import json
import os

import numpy as np
import torch
from transformers import Qwen3VLModel

from ideogram4.lora_magic_prompt import TEXT_TO_IMAGE_BRIEF, Qwen3VlLoraMagicPrompt, text_to_image_user_turn

ap = argparse.ArgumentParser()
ap.add_argument("model_dir")
ap.add_argument("out")
ap.add_argument("--tokens", type=int, default=32)
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)

te = Qwen3VLModel.from_pretrained(os.path.join(args.model_dir, "text_encoder"), dtype=torch.float32).eval()
mp = Qwen3VlLoraMagicPrompt(te, os.path.join(args.model_dir, "magic_prompt_lora"))
user = text_to_image_user_turn("16:9", "a fox reading a newspaper in a cafe, the headline says FOX NEWS TODAY")
messages = [
    {"role": "system", "content": mp.system_prompts[TEXT_TO_IMAGE_BRIEF]},
    {"role": "user", "content": [{"type": "text", "text": user}]},
]
inputs = mp.processor.apply_chat_template(
    messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
)
with torch.no_grad(), mp._adapter_enabled():
    out = mp.model.generate(
        **inputs,
        do_sample=False,
        max_new_tokens=args.tokens,
        output_logits=True,
        return_dict_in_generate=True,
    )
n = inputs["input_ids"].shape[1]
tokens = out.sequences[0, n:].tolist()
logits = torch.cat([l.float() for l in out.logits], 0)
np.ascontiguousarray(logits.numpy()).tofile(os.path.join(args.out, "magic_logits.f32"))
json.dump(
    {
        "system": TEXT_TO_IMAGE_BRIEF,
        "user": user,
        "ids": inputs["input_ids"][0].tolist(),
        "tokens": tokens,
        "vocab": logits.shape[1],
    },
    open(os.path.join(args.out, "magic.json"), "w"),
)
print(len(inputs["input_ids"][0]), "prompt tokens;", mp.processor.decode(tokens))
