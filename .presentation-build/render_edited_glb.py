"""CPU turntable renderer for the supplied edited GLB."""

from io import BytesIO
from pathlib import Path
import json
import math
import struct
import sys

import numpy as np
from PIL import Image
from numba import njit

SOURCE = Path(sys.argv[1]) if len(sys.argv) > 1 else Path('/Users/marinazaspa/Library/Containers/ru.keepcoder.Telegram/Data/tmp/final_edited_object.glb')
ROOT = Path(__file__).resolve().parent.parent
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / 'output/presentation/final_edited_object_turntable.gif'
PREVIEW = ROOT / '.presentation-build' / (OUT.stem + '_preview.png')
SIZE = 480
NFRAMES = 48


def read_glb(path):
    data = path.read_bytes()
    magic, version, total = struct.unpack_from('<III', data)
    assert magic == 0x46546C67 and version == 2 and total == len(data)
    pos = 12
    chunks = []
    while pos < len(data):
        length, kind = struct.unpack_from('<I4s', data, pos)
        pos += 8
        chunks.append((kind, data[pos:pos+length]))
        pos += length
    doc = json.loads(chunks[0][1])
    return doc, chunks[1][1]


def accessor(doc, binary, index):
    a = doc['accessors'][index]
    v = doc['bufferViews'][a['bufferView']]
    dtype = {5121: np.uint8, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}[a['componentType']]
    cols = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4}[a['type']]
    offset = v.get('byteOffset', 0) + a.get('byteOffset', 0)
    stride = v.get('byteStride', np.dtype(dtype).itemsize*cols)
    arr = np.ndarray((a['count'], cols), dtype=dtype, buffer=binary, offset=offset,
                     strides=(stride, np.dtype(dtype).itemsize)).copy()
    return arr[:, 0] if cols == 1 else arr


def mesh_data(doc, binary):
    texture = None
    if doc.get('images'):
        view = doc['bufferViews'][doc['images'][0]['bufferView']]
        lo = view.get('byteOffset', 0)
        texture = np.asarray(Image.open(BytesIO(binary[lo:lo+view['byteLength']])).convert('RGB'))
    vertices, triangles, colors = [], [], []
    for mesh in doc['meshes']:
        for primitive in mesh['primitives']:
            attrs = primitive['attributes']
            xyz = accessor(doc, binary, attrs['POSITION']).astype(np.float32)
            # glTF is Y-up; the renderer uses Z-up.
            xyz = xyz[:, [0, 2, 1]]
            xyz[:, 1] *= -1
            faces = accessor(doc, binary, primitive['indices']).reshape(-1, 3).astype(np.int32)
            if 'TEXCOORD_0' in attrs:
                uv = accessor(doc, binary, attrs['TEXCOORD_0'])
                uv_face = uv[faces].mean(axis=1)
                tx = np.clip((uv_face[:, 0]*(texture.shape[1]-1)).astype(int), 0, texture.shape[1]-1)
                ty = np.clip((uv_face[:, 1]*(texture.shape[0]-1)).astype(int), 0, texture.shape[0]-1)
                rgb = texture[ty, tx].astype(np.float32)
            else:
                rgba = accessor(doc, binary, attrs['COLOR_0']).astype(np.float32)
                if rgba.max() > 1: rgba /= 255
                rgb = rgba[faces, :3].mean(axis=1)*255
            vertices.append(xyz)
            triangles.append(faces + sum(len(v) for v in vertices[:-1]))
            colors.append(rgb)
    return (np.concatenate(vertices), np.concatenate(triangles),
            np.concatenate(colors))


@njit(cache=True)
def rasterize(projected, faces, colors, shade, width):
    zbuf = np.full((width, width), 1e20, np.float32)
    image = np.full((width, width, 3), 58, np.uint8)
    for fi in range(len(faces)):
        a, b, c = faces[fi]
        x0, y0, z0 = projected[a]
        x1, y1, z1 = projected[b]
        x2, y2, z2 = projected[c]
        den = (y1-y2)*(x0-x2)+(x2-x1)*(y0-y2)
        if abs(den) < 1e-7:
            continue
        xlo = max(0, int(math.floor(min(x0, x1, x2))))
        xhi = min(width-1, int(math.ceil(max(x0, x1, x2))))
        ylo = max(0, int(math.floor(min(y0, y1, y2))))
        yhi = min(width-1, int(math.ceil(max(y0, y1, y2))))
        for yy in range(ylo, yhi+1):
            for xx in range(xlo, xhi+1):
                px = xx+.5; py = yy+.5
                q0 = ((y1-y2)*(px-x2)+(x2-x1)*(py-y2))/den
                q1 = ((y2-y0)*(px-x2)+(x0-x2)*(py-y2))/den
                q2 = 1-q0-q1
                if q0 < -1e-6 or q1 < -1e-6 or q2 < -1e-6:
                    continue
                zz = q0*z0+q1*z1+q2*z2
                if zz >= zbuf[yy, xx]:
                    continue
                zbuf[yy, xx] = zz
                for channel in range(3):
                    image[yy, xx, channel] = np.uint8(min(255, max(0, colors[fi, channel]*shade[fi])))
    return image


def frame(xyz, faces, colors, center, scale, i):
    angle = 2*math.pi*i/NFRAMES - math.pi/4
    eye = center + np.array([2.5*math.cos(angle), 2.5*math.sin(angle), .85])
    forward = center-eye; forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0, 0, 1]); right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    rel = xyz-center
    projected = np.column_stack([SIZE/2+rel@right*scale,
                                 SIZE/2-rel@up*scale,
                                 (xyz-eye)@forward]).astype(np.float32)
    points = xyz[faces]
    normals = np.cross(points[:, 1]-points[:, 0], points[:, 2]-points[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-8)
    light = np.array([.4, -.5, .77]); light /= np.linalg.norm(light)
    shade = np.clip(.58+.52*np.maximum(0, normals@light), .4, 1.1).astype(np.float32)
    return Image.fromarray(rasterize(projected, faces, colors, shade, SIZE), 'RGB')


def main():
    doc, binary = read_glb(SOURCE)
    xyz, faces, colors = mesh_data(doc, binary)
    bounds = np.stack([xyz.min(axis=0), xyz.max(axis=0)])
    center = bounds.mean(axis=0)
    extent = np.linalg.norm(bounds[1]-bounds[0])
    scale = SIZE/(extent*1.10)
    print('vertices', len(xyz), 'faces', len(faces), 'bounds', bounds.tolist(), flush=True)
    frames = []
    for i in range(NFRAMES):
        im = frame(xyz, faces, colors, center, scale, i)
        frames.append(im)
        if i == 0: im.save(PREVIEW)
        if i % 8 == 0: print('frame', i, flush=True)
    sample = np.concatenate([np.asarray(im.resize((96, 96))) for im in frames], axis=0)
    palette = Image.fromarray(sample, 'RGB').quantize(colors=256, method=Image.Quantize.MEDIANCUT)
    indexed = [im.quantize(palette=palette, dither=Image.Dither.NONE) for im in frames]
    for im in indexed:
        p = im.getpalette(); bg = im.getpixel((0, 0)); p[3*bg:3*bg+3] = [58, 58, 58]; im.putpalette(p)
    indexed[0].save(OUT, save_all=True, append_images=indexed[1:], duration=40,
                    loop=0, disposal=2, optimize=False)
    print('saved', OUT, OUT.stat().st_size, flush=True)


if __name__ == '__main__': main()
