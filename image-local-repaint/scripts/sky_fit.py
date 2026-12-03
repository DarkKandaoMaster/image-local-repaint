"""用多项式拟合的平滑天空填掉指定区域（去杂斑、去飘发、补天空接缝）。

用法：
  python sky_fit.py --image in.png --fill fill_mask.png --box 700,900,3200,3450 --out out.png [--order 2]
--fill：全图尺寸遮罩，白=要换成天空的像素。
--box：拟合取样框 y0,y1,x0,x1，框内非 fill 的"天空像素"参与拟合，框要包住 fill 且四周留出天空。
天空像素判定：B-R > --min-br 且亮度 < --max-lum（默认 110 / 215，适合晴天蓝天；云不参与）。
填的区域里本来有云时，不要用这个（会把云抹掉），改用"从上一版还原"。
"""
import argparse
import sys

sys.stdout.reconfigure(encoding='utf-8')

import cv2
import numpy as np


def imread(p, flag=cv2.IMREAD_COLOR):
    return cv2.imdecode(np.fromfile(p, np.uint8), flag)


def imwrite(p, img):
    cv2.imencode('.png', img)[1].tofile(p)


ap = argparse.ArgumentParser()
ap.add_argument('--image', required=True)
ap.add_argument('--fill', required=True)
ap.add_argument('--box', required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--order', type=int, default=2, choices=[1, 2, 3])
ap.add_argument('--min-br', type=float, default=110)
ap.add_argument('--max-lum', type=float, default=215)
ap.add_argument('--feather', type=float, default=1.0)
a = ap.parse_args()

img = imread(a.image)
y0, y1, x0, x1 = [int(v) for v in a.box.split(',')]
reg = img[y0:y1, x0:x1].astype(float)
fill = imread(a.fill, cv2.IMREAD_GRAYSCALE)[y0:y1, x0:x1] > 127
B, R = reg[..., 0], reg[..., 2]
sky = (~cv2.dilate(fill.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)) \
    & ((B - R) > a.min_br) & (reg.mean(2) < a.max_lum)
assert sky.sum() > 200, f'取样框里天空像素太少（{sky.sum()}），扩大 --box 或调 --min-br/--max-lum'
ys, xs = np.mgrid[0:y1 - y0, 0:x1 - x0] / 100.0
terms = [np.ones_like(xs)]
for d in range(1, a.order + 1):
    for k in range(d + 1):
        terms.append(xs ** (d - k) * ys ** k)
F = np.stack(terms, -1)
fit = np.zeros_like(reg)
for c in range(3):
    co, *_ = np.linalg.lstsq(F[sky], reg[..., c][sky], rcond=None)
    fit[..., c] = F @ co
res = np.abs(fit - reg)[sky].mean()
al = cv2.GaussianBlur(fill.astype(np.float32), (0, 0), a.feather)[..., None] if a.feather > 0 else fill[..., None].astype(float)
out = img.copy()
out[y0:y1, x0:x1] = (reg * (1 - al) + fit * al).clip(0, 255).astype(np.uint8)
imwrite(a.out, out)
print(f'已写 {a.out}；天空取样 {sky.sum()} 像素，拟合残差 {res:.2f}（>3 说明取样里混了云或渐变太复杂，可升 --order）')
