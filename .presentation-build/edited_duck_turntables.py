"""Render two fixed-geometry turntables from the duck OBJ and its UV atlas."""

from pathlib import Path
import math
import numpy as np
from PIL import Image, ImageFilter
from numba import njit

from recolor_duck_turntable import load_obj, OBJ, TEXTURE, FRAMES, project

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'output/presentation'


def save_gif(frames, path):
    # One palette for every frame avoids flashing at the loop boundary.
    sample = np.concatenate([np.asarray(im.resize((128, 128))) for im in frames], axis=0)
    palette = Image.fromarray(sample, 'RGB').quantize(colors=256, method=Image.Quantize.MEDIANCUT)
    colors = np.asarray(palette.getpalette(), dtype=np.uint8).reshape(-1, 3).copy()
    background_index = np.argmin(np.sum((colors.astype(int)-58)**2, axis=1))
    colors[background_index] = (58, 58, 58)
    palette.putpalette(colors.reshape(-1).tolist())
    indexed = [im.quantize(palette=palette, dither=Image.Dither.NONE) for im in frames]
    for im in indexed:
        colors = im.getpalette()
        bg = im.getpixel((0, 0))
        colors[3*bg:3*bg+3] = [58, 58, 58]
        im.putpalette(colors)
    indexed[0].save(path, save_all=True, append_images=indexed[1:], duration=40,
                    loop=0, disposal=2, optimize=False)


@njit(cache=True)
def bill_labels(proj, uv, faces_v, faces_uv, tex):
    h = w = 640
    depth = np.full((h, w), 1e20)
    labels = np.zeros((h, w), np.uint8)
    th, tw, _ = tex.shape
    for fi in range(len(faces_v)):
        a, b, c = faces_v[fi]
        x0, y0, z0 = proj[a]
        x1, y1, z1 = proj[b]
        x2, y2, z2 = proj[c]
        den = (y1-y2)*(x0-x2)+(x2-x1)*(y0-y2)
        if abs(den) < 1e-9:
            continue
        ta, tb, tc = faces_uv[fi]
        u0, v0 = uv[ta]
        u1, v1 = uv[tb]
        u2, v2 = uv[tc]
        for yy in range(max(0, int(min(y0, y1, y2))), min(h-1, int(max(y0, y1, y2))+1)):
            for xx in range(max(0, int(min(x0, x1, x2))), min(w-1, int(max(x0, x1, x2))+1)):
                px = xx + .5; py = yy + .5
                q0 = ((y1-y2)*(px-x2)+(x2-x1)*(py-y2))/den
                q1 = ((y2-y0)*(px-x2)+(x0-x2)*(py-y2))/den
                q2 = 1-q0-q1
                if q0 < 0 or q1 < 0 or q2 < 0:
                    continue
                zz = q0*z0+q1*z1+q2*z2
                if zz >= depth[yy, xx]:
                    continue
                depth[yy, xx] = zz
                tx = min(tw-1, max(0, int((q0*u0+q1*u1+q2*u2)*(tw-1))))
                ty = min(th-1, max(0, int((1-(q0*v0+q1*v1+q2*v2))*(th-1))))
                r, g, blue = tex[ty, tx]
                labels[yy, xx] = 1 if (100 < r < 235 and 40 < g < 190 and blue < 80) else 0
    return labels


@njit(cache=True)
def raster_bill(proj, faces, face_shade):
    h = w = 480
    zbuf = np.full((h, w), 1e20)
    rgb = np.full((h, w, 3), 58, np.uint8)
    for fi in range(len(faces)):
        a, b, c = faces[fi]
        x0, y0, z0 = proj[a]
        x1, y1, z1 = proj[b]
        x2, y2, z2 = proj[c]
        den = (y1-y2)*(x0-x2)+(x2-x1)*(y0-y2)
        if abs(den) < 1e-9:
            continue
        xlo = max(0, int(min(x0, x1, x2)))
        xhi = min(w-1, int(max(x0, x1, x2))+1)
        ylo = max(0, int(min(y0, y1, y2)))
        yhi = min(h-1, int(max(y0, y1, y2))+1)
        s = face_shade[fi]
        for yy in range(ylo, yhi):
            for xx in range(xlo, xhi):
                px = xx+.5; py = yy+.5
                q0 = ((y1-y2)*(px-x2)+(x2-x1)*(py-y2))/den
                q1 = ((y2-y0)*(px-x2)+(x0-x2)*(py-y2))/den
                q2 = 1-q0-q1
                if q0 < 0 or q1 < 0 or q2 < 0:
                    continue
                zz = q0*z0+q1*z1+q2*z2
                if zz >= zbuf[yy, xx]:
                    continue
                zbuf[yy, xx] = zz
                rgb[yy, xx, 0] = np.uint8(min(255, 255*s))
                rgb[yy, xx, 1] = np.uint8(min(255, 110*s))
                rgb[yy, xx, 2] = np.uint8(min(255, 9*s))
    return rgb


def main():
    xyz, uv, fv, fu = load_obj(OBJ)
    tex = np.asarray(Image.open(TEXTURE).convert('RGB'))
    center = (xyz.min(axis=0)+xyz.max(axis=0))/2
    uv_mid = uv[fu].mean(axis=1)
    tx = np.clip((uv_mid[:, 0]*(tex.shape[1]-1)).astype(int), 0, tex.shape[1]-1)
    ty = np.clip(((1-uv_mid[:, 1])*(tex.shape[0]-1)).astype(int), 0, tex.shape[0]-1)
    face_rgb = tex[ty, tx]
    is_bill = ((face_rgb[:, 0] > 100) & (face_rgb[:, 0] < 235) &
               (face_rgb[:, 1] > 40) & (face_rgb[:, 1] < 190) &
               (face_rgb[:, 2] < 80))
    bill_faces = fv[is_bill]
    bill_xyz = xyz[bill_faces]
    bill_center = (bill_xyz.min(axis=(0, 1))+bill_xyz.max(axis=(0, 1)))/2
    normals = np.cross(bill_xyz[:, 1]-bill_xyz[:, 0], bill_xyz[:, 2]-bill_xyz[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-8)
    light = np.array([.3, -.6, .74]); light /= np.linalg.norm(light)
    shade = np.clip(.45+.7*np.maximum(0, normals @ light), .3, 1.0)
    frames_green, frames_bill = [], []
    for i, source in enumerate(sorted(FRAMES.glob('frame_*.png'))):
        rgb = np.asarray(Image.open(source).convert('RGB'), dtype=np.float32)
        # Original render has a grey background and a yellow duck.
        object_mask = np.clip((rgb[..., 0]-rgb[..., 2]-10)/35, 0, 1)
        object_mask = np.asarray(Image.fromarray(np.uint8(object_mask*255), 'L').filter(ImageFilter.GaussianBlur(.6)))/255
        lum = np.mean(rgb, axis=2)
        grey = np.clip(lum*.9+30, 25, 205)
        color = np.stack([grey, grey, grey], axis=-1)
        labels = bill_labels(project(xyz, i, center), uv, fv, fu, tex)
        alpha = np.asarray(Image.fromarray(labels*255, 'L').filter(ImageFilter.GaussianBlur(.5)))/255
        green = np.stack([grey*.04, np.clip(grey*1.10, 0, 230), grey*.04], axis=-1)
        color = color*(1-alpha[..., None])+green*alpha[..., None]
        final = 58*(1-object_mask[..., None])+color*object_mask[..., None]
        frames_green.append(Image.fromarray(np.uint8(np.clip(final, 0, 255))).crop((80,80,560,560)))

        angle = 2*math.pi*i/48-math.pi/4
        eye = center+np.array([3.1*math.cos(angle), 3.1*math.sin(angle), .72])
        forward = bill_center-eye; forward /= np.linalg.norm(forward)
        right = np.cross(forward, [0,0,1]); right /= np.linalg.norm(right)
        up = np.cross(right, forward)
        rel = xyz-bill_center
        scale = 480/.35
        projected = np.column_stack([240+rel@right*scale, 240-rel@up*scale, (xyz-eye)@forward])
        frames_bill.append(Image.fromarray(raster_bill(projected, bill_faces, shade), 'RGB'))
    OUT.mkdir(exist_ok=True)
    save_gif(frames_green, OUT/'duck_green_beak_turntable.gif')
    save_gif(frames_bill, OUT/'duck_beak_turntable.gif')


if __name__ == '__main__':
    main()
