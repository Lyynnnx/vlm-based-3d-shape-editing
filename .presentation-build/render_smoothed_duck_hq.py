"""High resolution, antialiased, smooth shaded GIF of the repaired duck GLB."""

from pathlib import Path
import math
import numpy as np
from PIL import Image
from numba import njit

from render_edited_glb import read_glb, accessor

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / 'output/hole_filling/b5c9d06f19be4c92a1708515f6655573/duck_local_patch_smoothed.glb'
OUT = ROOT / 'output/presentation/duck_local_patch_smoothed_turntable_hq.gif'
PREVIEW = ROOT / '.presentation-build/duck_local_patch_smoothed_turntable_hq_preview.png'
SIZE = 960
RENDER_SIZE = 1440
NFRAMES = 72


@njit(cache=True)
def raster(projected, faces, vertex_colors, vertex_shade):
    zbuf = np.full((RENDER_SIZE, RENDER_SIZE), 1e20, np.float32)
    rgb = np.full((RENDER_SIZE, RENDER_SIZE, 3), 58, np.uint8)
    for fi in range(len(faces)):
        a, b, c = faces[fi]
        x0, y0, z0 = projected[a]
        x1, y1, z1 = projected[b]
        x2, y2, z2 = projected[c]
        den = (y1-y2)*(x0-x2)+(x2-x1)*(y0-y2)
        if abs(den) < 1e-7:
            continue
        xlo = max(0, int(math.floor(min(x0, x1, x2))))
        xhi = min(RENDER_SIZE-1, int(math.ceil(max(x0, x1, x2))))
        ylo = max(0, int(math.floor(min(y0, y1, y2))))
        yhi = min(RENDER_SIZE-1, int(math.ceil(max(y0, y1, y2))))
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
                shade = q0*vertex_shade[a]+q1*vertex_shade[b]+q2*vertex_shade[c]
                for channel in range(3):
                    color = (q0*vertex_colors[a, channel]+q1*vertex_colors[b, channel]
                             +q2*vertex_colors[c, channel])*shade
                    rgb[yy, xx, channel] = np.uint8(min(255, max(0, color)))
    return rgb


def main():
    doc, binary = read_glb(SOURCE)
    primitive = doc['meshes'][0]['primitives'][0]
    attrs = primitive['attributes']
    xyz = accessor(doc, binary, attrs['POSITION']).astype(np.float32)
    xyz = xyz[:, [0, 2, 1]]
    xyz[:, 1] *= -1
    faces = accessor(doc, binary, primitive['indices']).reshape(-1, 3).astype(np.int32)
    colors = accessor(doc, binary, attrs['COLOR_0']).astype(np.float32)[:, :3]
    if colors.max() <= 1.0: colors *= 255

    points = xyz[faces]
    face_normals = np.cross(points[:, 1]-points[:, 0], points[:, 2]-points[:, 0])
    normals = np.zeros_like(xyz)
    for corner in range(3):
        np.add.at(normals, faces[:, corner], face_normals)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-8)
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
        image = high.resize((SIZE, SIZE), Image.Resampling.LANCZOS)
        frames.append(image)
        if i == 0: image.save(PREVIEW)
        if i % 12 == 0: print('frame', i, flush=True)

    sample = np.concatenate([np.asarray(im.resize((96, 96))) for im in frames], axis=0)
    palette = Image.fromarray(sample, 'RGB').quantize(colors=256, method=Image.Quantize.MEDIANCUT)
    indexed = [im.quantize(palette=palette, dither=Image.Dither.NONE) for im in frames]
    for im in indexed:
        p = im.getpalette(); bg = im.getpixel((0, 0)); p[3*bg:3*bg+3] = [58, 58, 58]; im.putpalette(p)
    indexed[0].save(OUT, save_all=True, append_images=indexed[1:], duration=40,
                    loop=0, disposal=2, optimize=False)
    print(OUT, OUT.stat().st_size, flush=True)


if __name__ == '__main__': main()
