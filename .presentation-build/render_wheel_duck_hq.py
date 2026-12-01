"""High resolution turntable of the edited duck with its attached wheel."""

from io import BytesIO
from pathlib import Path
import math

import numpy as np
from PIL import Image

from render_edited_glb import read_glb, accessor
from render_smoothed_duck_hq import raster

ROOT = Path(__file__).resolve().parent.parent
SOURCE = Path('/Users/marinazaspa/Library/Containers/ru.keepcoder.Telegram/Data/tmp/final_edited_object.glb')
OUT = ROOT / 'output/presentation/final_edited_object_turntable_hq.gif'
PREVIEW = ROOT / '.presentation-build/final_edited_object_turntable_hq_preview.png'
SIZE = 960
RENDER_SIZE = 1440
NFRAMES = 72


def normals_for(xyz, faces):
    pts = xyz[faces]
    face_normals = np.cross(pts[:, 1]-pts[:, 0], pts[:, 2]-pts[:, 0])
    normals = np.zeros_like(xyz)
    for corner in range(3): np.add.at(normals, faces[:, corner], face_normals)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-8)
    return normals


def load_geometry():
    doc, binary = read_glb(SOURCE)
    view = doc['bufferViews'][doc['images'][0]['bufferView']]
    lo = view.get('byteOffset', 0)
    tex = np.asarray(Image.open(BytesIO(binary[lo:lo+view['byteLength']])).convert('RGB'))
    vertices, triangles, colors, normals = [], [], [], []
    for mesh in doc['meshes']:
        for prim in mesh['primitives']:
            attrs = prim['attributes']
            xyz = accessor(doc, binary, attrs['POSITION']).astype(np.float32)
            xyz = xyz[:, [0, 2, 1]]; xyz[:, 1] *= -1
            faces = accessor(doc, binary, prim['indices']).reshape(-1, 3).astype(np.int32)
            ns = normals_for(xyz, faces)
            if 'TEXCOORD_0' in attrs:
                uv = accessor(doc, binary, attrs['TEXCOORD_0'])
                mid = uv[faces].mean(axis=1)
                tx = np.clip((mid[:, 0]*(tex.shape[1]-1)).astype(int), 0, tex.shape[1]-1)
                ty = np.clip((mid[:, 1]*(tex.shape[0]-1)).astype(int), 0, tex.shape[0]-1)
                face_color = tex[ty, tx].astype(np.float32)
                # Duplicate vertices to keep crisp boundaries between UV islands.
                ns = ns[faces].reshape(-1, 3)
                xyz = xyz[faces].reshape(-1, 3)
                rgb = np.repeat(face_color, 3, axis=0)
                faces = np.arange(len(xyz), dtype=np.int32).reshape(-1, 3)
            else:
                rgb = accessor(doc, binary, attrs['COLOR_0']).astype(np.float32)[:, :3]
                if rgb.max() <= 1: rgb *= 255
            offset = sum(len(x) for x in vertices)
            vertices.append(xyz); triangles.append(faces+offset)
            colors.append(rgb); normals.append(ns)
    return tuple(np.concatenate(a) for a in (vertices, triangles, colors, normals))


def main():
    xyz, faces, colors, normals = load_geometry()
    key = np.array([.4, -.5, .77]); key /= np.linalg.norm(key)
    fill = np.array([-.6, .2, .5]); fill /= np.linalg.norm(fill)
    shade = (.54 + .43*np.maximum(0, normals@key)
             + .16*np.maximum(0, normals@fill)).astype(np.float32)
    bounds = np.stack([xyz.min(axis=0), xyz.max(axis=0)])
    center = bounds.mean(axis=0)
    extent = np.linalg.norm(bounds[1]-bounds[0])
    scale = RENDER_SIZE/(extent*1.10)
    frames = []
    for i in range(NFRAMES):
        angle = 2*math.pi*i/NFRAMES-math.pi/4
        eye = center+np.array([2.5*math.cos(angle), 2.5*math.sin(angle), .85])
        forward = center-eye; forward /= np.linalg.norm(forward)
        right = np.cross(forward, [0, 0, 1]); right /= np.linalg.norm(right)
        up = np.cross(right, forward)
        rel = xyz-center
        projected = np.column_stack([RENDER_SIZE/2+rel@right*scale,
                                     RENDER_SIZE/2-rel@up*scale,
                                     (xyz-eye)@forward]).astype(np.float32)
        high = Image.fromarray(raster(projected, faces, colors, shade), 'RGB')
        im = high.resize((SIZE, SIZE), Image.Resampling.LANCZOS)
        frames.append(im)
        if i == 0: im.save(PREVIEW)
        if i % 12 == 0: print('frame', i, flush=True)
    sample = np.concatenate([np.asarray(im.resize((96, 96))) for im in frames], axis=0)
    palette = Image.fromarray(sample, 'RGB').quantize(colors=256, method=Image.Quantize.MEDIANCUT)
    indexed = [im.quantize(palette=palette, dither=Image.Dither.NONE) for im in frames]
    for im in indexed:
        p = im.getpalette(); bg = im.getpixel((0, 0)); p[3*bg:3*bg+3] = [58, 58, 58]; im.putpalette(p)
    indexed[0].save(OUT, save_all=True, append_images=indexed[1:], duration=40,
                    loop=0, disposal=2, optimize=False)
    print('saved', OUT, OUT.stat().st_size, flush=True)


if __name__ == '__main__': main()
