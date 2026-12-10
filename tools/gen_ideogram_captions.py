#!/usr/bin/env python3
# Test cases for mako-image's Ideogram 4.6 caption check (tests/data/ideogram_captions.json): each prompt and what the
# release's caption verifier (the ideogram4 package's CaptionVerifier, as its pipeline runs it on prompts that start
# with '{') reports for it.
#   python tools/gen_ideogram_captions.py tests/data/ideogram_captions.json
import json
import sys

from ideogram4.caption_verifier import CaptionVerifier

SUNSET = {
    "high_level_description": "A lone sailboat on calm water at sunset.",
    "style_description": {
        "aesthetics": "serene, warm, golden hour",
        "lighting": "golden hour backlighting",
        "photo": "wide angle, f/8",
        "medium": "photograph",
        "color_palette": ["#FF6B35", "#F7C59F", "#004E89"],
    },
    "compositional_deconstruction": {
        "background": "A calm ocean, sky washed in orange.",
        "elements": [
            {"type": "obj", "bbox": [300, 400, 700, 600], "desc": "A sailboat.", "color_palette": ["#FFFFFF"]},
            {"type": "text", "bbox": [50, 100, 150, 900], "text": "SUNSET", "desc": "Bold white title."},
        ],
    },
}
CARD = {
    "high_level_description": "A business card.",
    "style_description": {"aesthetics": "minimal", "lighting": "even", "medium": "graphic_design",
                          "art_style": "flat vector"},
    "compositional_deconstruction": {"background": "Off-white.", "elements": []},
}
EDIT = {"instruction_caption": {
    "high_level_instruction": "Recolor the coat green.",
    "content_change_instructions": [{"type": "recolor", "desc": "The coat becomes deep green."}],
    "content_that_stay_the_same": [{"type": "subject", "desc": "The woman's face and pose."}],
    "style_change_instructions": [],
    "style_that_stay_the_same": [{"type": "style", "desc": "The photographic look."}],
}}


def d(o):
    return json.dumps(o, ensure_ascii=False)


def edit(f):
    o = json.loads(json.dumps(SUNSET))
    f(o)
    return d(o)


def swap_style(o):
    s = o["style_description"]
    o["style_description"] = {"lighting": s["lighting"], "aesthetics": s["aesthetics"], "photo": s["photo"],
                              "medium": s["medium"]}


cases = [
    "a plain prompt { with a brace later",
    d(SUNSET),
    "  \n" + d(SUNSET),
    d(CARD),
    d(EDIT),
    edit(swap_style),
    edit(lambda o: o["style_description"].update(art_style="x")),
    edit(lambda o: o["style_description"].pop("photo")),
    edit(lambda o: o["style_description"].update(extra="x")),
    edit(lambda o: o.update(mood="calm")),
    edit(lambda o: o.pop("compositional_deconstruction")),
    edit(lambda o: o.update(high_level_description=3)),
    edit(lambda o: o["compositional_deconstruction"].pop("background")),
    edit(lambda o: o["compositional_deconstruction"].update(elements={"a": 1})),
    edit(lambda o: o["compositional_deconstruction"]["elements"][0].update(bbox=[1.5, 2, 3, 4])),
    edit(lambda o: o["compositional_deconstruction"]["elements"][0].update(bbox=[700, 400, 300, 1200])),
    edit(lambda o: o["compositional_deconstruction"]["elements"][0].update(bbox=[True, 0, 5, 5])),
    edit(lambda o: o["compositional_deconstruction"]["elements"][0].update(bbox=[1, 2, 3])),
    edit(lambda o: o["compositional_deconstruction"]["elements"][0].update(color_palette=["#ffffff", "#12345", 7])),
    edit(lambda o: o["style_description"].update(color_palette=["#000000"] * 17)),
    edit(lambda o: o["compositional_deconstruction"]["elements"][1].update(type="shape")),
    edit(lambda o: o["compositional_deconstruction"]["elements"][1].pop("text")),
    edit(lambda o: o["compositional_deconstruction"]["elements"].append("not a dict")),
    edit(lambda o: o["compositional_deconstruction"]["elements"][0].update(weight=2)),
    '{"high_level_description": "x", "compositional_deconstruction": {"elements": [], "background": "b"}}',
    '{"high_level_description": "x", "high_level_description": 5, "compositional_deconstruction": '
    '{"background": "b", "elements": []}}',
    '{"high_level_description": "caf\\u00e9", "compositional_deconstruction": {"background": "b", "elements": []}}',
    '{"high_level_description": "caf\\u00e9 café", "compositional_deconstruction": {"background": "b", "elements": []}}',
    '{"high_level_description": "x", ',
    "[1, 2]",
    '{"instruction_caption": {"high_level_instruction": "x"}}',
    '{"instruction_caption": {"high_level_instruction": 1, "content_change_instructions": [{"desc": "a", "type": "b"}, '
    '{"type": 1, "desc": "d"}, "x", {"type": "t"}], "content_that_stay_the_same": {}, "style_change_instructions": [], '
    '"style_that_stay_the_same": []}, "other": 1}',
]
v = CaptionVerifier()
out = []
for c in cases:
    warnings = v.verify_raw(c) if c.lstrip().startswith("{") else []
    out.append({"prompt": c, "warnings": warnings})
with open(sys.argv[1], "w") as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
print(len(out), "cases,", sum(len(o["warnings"]) for o in out), "warnings")
