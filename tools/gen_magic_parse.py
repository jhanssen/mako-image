#!/usr/bin/env python3
# Test cases for mako-image's Ideogram 4.6 magic prompt responses (tests/data/magic_parse.json): each response and what
# the release's parsers (the ideogram4 package's parse_brief and parse_text_to_image_caption) make of it, or null
# where they refuse it; and logits with the tokens its sampling settings leave to draw from.
#   python tools/gen_magic_parse.py tests/data/magic_parse.json
import json
import sys

import torch
from transformers.generation.logits_process import TemperatureLogitsWarper, TopKLogitsWarper, TopPLogitsWarper

from ideogram4.lora_magic_prompt import parse_brief, parse_text_to_image_caption


def run(f, s):
    try:
        return f(s)
    except (RuntimeError, ValueError):
        return None


CAPTION = {
    "aspect_ratio": "16:9",
    "high_level_description": "A fox at a café table reading a newspaper.",
    "compositional_deconstruction": {
        "background": "A cafe interior.",
        "elements": [
            {"desc": "A red fox.", "type": "obj", "bbox": [100, 200, 800, 700]},
            {"text": "FOX NEWS", "desc": "Bold serif headline.", "type": "text", "extra": 1, "bbox": [1, 2, 3, 4]},
            {"color_palette": ["#FFFFFF"], "type": "obj", "desc": "A mug."},
            "not an element",
        ],
    },
    "extra_top": True,
}
captions = [
    json.dumps(CAPTION, ensure_ascii=False),
    "```json\n" + json.dumps(CAPTION) + "\n```",
    "  " + json.dumps({"high_level_description": "x", "compositional_deconstruction": {"background": "y"}}) + "\n",
    json.dumps({"high_level_description": "x é \"q\" \\ \n", "aspect_ratio": "1:1"}),
    "[1, 2]",
    "not json",
    "```\n{\"a\": 1.5, \"b\": null}\n```",
]
briefs = [
    json.dumps({"aspect_ratio": "1:1", "prompt": "medium: photograph\nscene: a cafe"}),
    "```json\n" + json.dumps({"prompt": "x"}) + "\n```",
    json.dumps({"prompt": "   "}),
    json.dumps({"prompt": 3}),
    json.dumps({"aspect_ratio": "1:1"}),
    "nope",
]
sampling = []
g = torch.Generator().manual_seed(7)
for scale in (0.5, 2.0, 6.0):
    logits = torch.randn(1, 200, generator=g) * scale
    s = TemperatureLogitsWarper(0.7)(None, logits.clone())
    s = TopKLogitsWarper(20)(None, s)
    s = TopPLogitsWarper(0.8)(None, s)
    kept = sorted(int(i) for i in torch.nonzero(torch.isfinite(s[0])).flatten())
    sampling.append({"logits": logits[0].tolist(), "kept": kept})
json.dump(
    {
        "captions": [{"response": r, "caption": run(parse_text_to_image_caption, r)} for r in captions],
        "briefs": [{"response": r, "brief": run(parse_brief, r)} for r in briefs],
        "sampling": sampling,
    },
    open(sys.argv[1], "w"),
    ensure_ascii=False,
    indent=1,
)
