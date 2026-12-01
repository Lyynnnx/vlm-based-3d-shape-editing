"""Recolor the supplied fixed-geometry duck turntable using its OBJ UV atlas.

The source animation was rendered from this exact OBJ with one yellow override
material.  This script projects the OBJ with the original orthographic camera,
uses a CPU depth buffer to identify eye and beak pixels, and retains every
source frame's geometry, lighting, timing and background.
"""

from pathlib import Path
import math
import numpy as np
from PIL import Image, ImageFilter
from numba import njit

ROOT = Path(__file__).resolve().parent.parent
OBJ = ROOT / "data_cache/obj_models/b5c9d06f19be4c92a1708515f6655573.obj"
TEXTURE = ROOT / "data_cache/obj_models/D_Default_1.png"
FRAMES = ROOT / ".presentation-build/duck_frames"
OUTPUT = ROOT / "output/presentation/duck_turntable_colored_new.gif"
PREVIEW = ROOT / ".presentation-build/duck_recolor_preview"


def load_obj(path):
    vertices, uv, faces_v, faces_uv = [], [], [], []
    for line in path.open():
        words = line.split()
        if not words:
            continue
        if words[0] == "v":
            vertices.append(tuple(map(float, words[1:4])))
        elif words[0] == "vt":
            uv.append(tuple(map(float, words[1:3])))
        elif words[0] == "f":
            points = [w.split("/") for w in words[1:]]
            for j in range(1, len(points) - 1):
                tri = (points[0], points[j], points[j + 1])
                faces_v.append(tuple(int(p[0]) - 1 for p in tri))
                faces_uv.append(tuple(int(p[1]) - 1 for p in tri))
    xyz = np.asarray(vertices, dtype=np.float64)
    # Blender's default OBJ import turns OBJ Y-up into Blender Z-up.
    xyz = np.column_stack([xyz[:, 0], -xyz[:, 2], xyz[:, 1]])
    return (xyz, np.asarray(uv, dtype=np.float64),
            np.asarray(faces_v, dtype=np.int32),
            np.asarray(faces_uv, dtype=np.int32))


@njit(cache=True)
def rasterize(projected, uv, faces_v, faces_uv, texture, pupil_faces):
    height = width = 640
    zbuf = np.full((height, width), 1e20, np.float64)
    labels = np.zeros((height, width), np.uint8)
    tex_h, tex_w, _ = texture.shape
    for fi in range(faces_v.shape[0]):
        a, b, c = faces_v[fi]
        x0, y0, z0 = projected[a]
        x1, y1, z1 = projected[b]
        x2, y2, z2 = projected[c]
        den = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(den) < 1e-10:
            continue
        xmin = max(0, int(math.floor(min(x0, x1, x2))))
        xmax = min(width - 1, int(math.ceil(max(x0, x1, x2))))
        ymin = max(0, int(math.floor(min(y0, y1, y2))))
        ymax = min(height - 1, int(math.ceil(max(y0, y1, y2))))
        ta, tb, tc = faces_uv[fi]
        u0, v0 = uv[ta]
        u1, v1 = uv[tb]
        u2, v2 = uv[tc]
        for y in range(ymin, ymax + 1):
            py = y + 0.5
            for x in range(xmin, xmax + 1):
                px = x + 0.5
                w0 = ((y1 - y2) * (px - x2) + (x2 - x1) * (py - y2)) / den
                if w0 < -1e-8:
                    continue
                w1 = ((y2 - y0) * (px - x2) + (x0 - x2) * (py - y2)) / den
                if w1 < -1e-8:
                    continue
                w2 = 1.0 - w0 - w1
                if w2 < -1e-8:
                    continue
                depth = w0 * z0 + w1 * z1 + w2 * z2
                if depth >= zbuf[y, x]:
                    continue
                zbuf[y, x] = depth
                tex_x = min(tex_w - 1, max(0, int((w0*u0+w1*u1+w2*u2)*(tex_w-1))))
                tex_y = min(tex_h - 1, max(0, int((1-(w0*v0+w1*v1+w2*v2))*(tex_h-1))))
                r, g, bb = texture[tex_y, tex_x]
                label = 0
                if r > 205 and g > 205 and bb > 205 and abs(int(r)-int(g)) < 20:
                    label = 1  # White sclera
                elif r > 110 and g > 45 and r > g + 43 and g > bb + 35:
                    label = 2  # Orange bill
                elif pupil_faces[fi] and r < 30 and g < 30 and bb < 30:
                    label = 3  # The atlas's black pupil geometry
                labels[y, x] = label
    return labels


def project(xyz, frame, center):
    angle = 2 * math.pi * frame / 48 + math.radians(-45)
    eye = center + np.array((3.1*math.cos(angle), 3.1*math.sin(angle), .72))
    forward = center - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, np.array((0., 0., 1.)))
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    relative = xyz - center
    x = 320 + relative @ right * (640 / 1.75)
    y = 320 - relative @ up * (640 / 1.75)
    z = (xyz - eye) @ forward
    return np.column_stack((x, y, z))


def recolor(rgb, labels):
    arr = np.asarray(rgb.convert("RGB"), dtype=np.float32).copy()
    # Keep original image shading; change just the UV-identified material.
    lum = 0.2126*arr[..., 0] + 0.7152*arr[..., 1] + 0.0722*arr[..., 2]
    white = np.stack((lum*1.20, lum*1.20, lum*1.20), axis=-1)
    orange = np.stack((lum*1.24, lum*0.71, lum*0.055), axis=-1)
    black = np.stack((lum*0.12, lum*0.12, lum*0.12), axis=-1)
    white = np.clip(white, 0, 255)
    orange = np.clip(orange, 0, 255)
    for label, target in ((1, white), (2, orange), (3, black)):
        mask = Image.fromarray(np.where(labels == label, 255, 0).astype(np.uint8), "L")
        mask = mask.filter(ImageFilter.GaussianBlur(.55))
        alpha = np.asarray(mask, dtype=np.float32)[..., None] / 255
        arr = arr*(1-alpha) + target*alpha
    return Image.fromarray(np.uint8(np.clip(arr + .5, 0, 255)), "RGB")


def main():
    xyz, uv, faces_v, faces_uv = load_obj(OBJ)
    texture = np.asarray(Image.open(TEXTURE).convert("RGB"), dtype=np.uint8)
    center = (xyz.min(axis=0) + xyz.max(axis=0))/2
    face_centres = xyz[faces_v].mean(axis=1)
    pupil_faces = ((face_centres[:, 1] < -.25) &
                   (face_centres[:, 2] > .25) &
                   (np.abs(face_centres[:, 0]) < .15))
    sources = sorted(FRAMES.glob("frame_*.png"))
    assert len(sources) == 48, len(sources)
    PREVIEW.mkdir(exist_ok=True)
    outputs = []
    for i, path in enumerate(sources):
        labels = rasterize(project(xyz, i, center), uv, faces_v, faces_uv, texture, pupil_faces)
        source = Image.open(path).convert("RGB")
        output = recolor(source, labels)
        outputs.append(output)
        if i in (0, 12, 24, 36, 47):
            output.save(PREVIEW / f"frame_{i:02d}.png")
            Image.fromarray(labels*100, "L").save(PREVIEW / f"mask_{i:02d}.png")
        print(i, int((labels==1).sum()), int((labels==2).sum()),
              int((labels==3).sum()), flush=True)
    # A common global palette avoids colour shifts between frames.  The sprite
    # itself remains centred exactly as in the user's 48-frame reference.
    sample = np.concatenate([np.asarray(im.resize((160, 160))) for im in outputs], axis=0)
    palette = Image.fromarray(sample.astype(np.uint8), "RGB").quantize(colors=256, method=Image.Quantize.MEDIANCUT)
    indexed = [im.quantize(palette=palette, dither=Image.Dither.NONE) for im in outputs]
    indexed[0].save(OUTPUT, save_all=True, append_images=indexed[1:], duration=40,
                    loop=0, disposal=2, optimize=False)
    print("Saved", OUTPUT, OUTPUT.stat().st_size)


if __name__ == "__main__":
    main()
