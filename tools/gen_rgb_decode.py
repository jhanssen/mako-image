#!/usr/bin/env python3
# Transparent pictures and their RGB as PIL converts them (alpha dropped, not composited), for decode_image_rgb's
# test (tests/data/rgb_decode: NAME.EXT and NAME.rgb, 8-bit RGB [h][w][3]; cases.json lists them with their sizes).
#   python tools/gen_rgb_decode.py tests/data/rgb_decode
import json
import os
import sys

import numpy as np
from PIL import Image

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
w, h = 40, 24
y, x = np.mgrid[0:h, 0:w]
rgba = np.zeros((h, w, 4), np.uint8)
rgba[..., 0] = x * 6
rgba[..., 1] = y * 10
rgba[..., 2] = 200 - x * 3
rgba[..., 3] = np.where(x < 10, 0, np.where(x < 20, 90, 255))  # hidden colours, partial and opaque
cases = []


def save(name, img, ext, **kw):
    path = f"{name}.{ext}"
    img.save(os.path.join(out, path), **kw)
    rgb = np.asarray(Image.open(os.path.join(out, path)).convert("RGB"), np.uint8)
    rgb.tofile(os.path.join(out, name + ".rgb"))
    cases.append({"file": path, "width": rgb.shape[1], "height": rgb.shape[0]})


save("rgba", Image.fromarray(rgba, "RGBA"), "png")
pal = Image.fromarray(rgba[..., :3], "RGB").quantize(16)
pal.info["transparency"] = 0
save("palette", pal, "png", transparency=0)
la = Image.fromarray(np.stack([rgba[..., 0], rgba[..., 3]], -1), "LA")
save("gray_alpha", la, "png")
save("rgba_webp", Image.fromarray(rgba, "RGBA"), "webp", lossless=True, exact=True)
save("rgb", Image.fromarray(rgba[..., :3], "RGB"), "png")
with open(os.path.join(out, "cases.json"), "w") as f:
    json.dump(cases, f, indent=1)
print(len(cases), "cases")
