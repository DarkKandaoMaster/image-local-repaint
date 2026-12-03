"""把模型候选对齐回原图并只贴回遮罩区域。

用法：
  python align_composite.py --image base.png --mask mask.png --x0 2900 --y0 560 \
      --cand "work/rA_{}.png" --n 4 --out work/oA [--view y0,y1,x0,x1]
产出：<out>_i.png（候选 i 贴回后的整图）、<out>_cmp.png（各候选在 view 框内的拼图）。
打印每张在遮罩外的平均误差：≈4～8 是没漂的，挑最小的；>15 说明模型改了遮罩外或对齐失败。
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
ap.add_argument('--mask', required=True)
ap.add_argument('--x0', type=int, required=True)
ap.add_argument('--y0', type=int, required=True)
ap.add_argument('--crop', type=int, default=640)
ap.add_argument('--cand', required=True, help='候选文件名模板，含 {}')
ap.add_argument('--n', type=int, default=4)
ap.add_argument('--out', required=True)
ap.add_argument('--view', help='拼图取景框 y0,y1,x0,x1（默认裁剪框）')
ap.add_argument('--feather', type=float, default=2.5, help='贴回羽化 sigma')
a = ap.parse_args()

S, X0, Y0 = a.crop, a.x0, a.y0
src = imread(a.image)
orig = src[Y0:Y0 + S, X0:X0 + S]
m = (imread(a.mask, cv2.IMREAD_GRAYSCALE)[Y0:Y0 + S, X0:X0 + S] > 127).astype(np.uint8) * 255
valid = (cv2.dilate(m, np.ones((41, 41), np.uint8)) == 0).astype(np.uint8) * 255
sift = cv2.SIFT_create(4000)
k1, d1 = sift.detectAndCompute(cv2.cvtColor(orig, cv2.COLOR_BGR2GRAY), valid)
alpha = cv2.GaussianBlur(cv2.dilate(m, np.ones((5, 5), np.uint8)).astype(np.float32) / 255, (0, 0), a.feather)[..., None]
vy0, vy1, vx0, vx1 = [int(v) for v in a.view.split(',')] if a.view else (Y0, Y0 + S, X0, X0 + S)
tiles = []
for i in range(a.n):
    try:
        r = imread(a.cand.format(i))
    except FileNotFoundError:
        r = None
    if r is None:
        print(i, '缺文件')
        continue
    k2, d2 = sift.detectAndCompute(cv2.cvtColor(r, cv2.COLOR_BGR2GRAY), None)
    good = [p for p, q in cv2.BFMatcher().knnMatch(d2, d1, k=2) if p.distance < 0.75 * q.distance]
    if len(good) < 10:
        print(i, '匹配点太少，跳过')
        continue
    A, _ = cv2.estimateAffine2D(np.float32([k2[g.queryIdx].pt for g in good]),
                                np.float32([k1[g.trainIdx].pt for g in good]), ransacReprojThreshold=2.0)
    ra = cv2.warpAffine(r, A, (S, S), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REFLECT)
    err = np.abs(ra.astype(int) - orig.astype(int)).mean(2)[valid > 0].mean()
    print(i, '遮罩外误差', round(float(err), 2))
    out = src.copy()
    out[Y0:Y0 + S, X0:X0 + S] = (orig * (1 - alpha) + ra * alpha).clip(0, 255).astype(np.uint8)
    imwrite(f'{a.out}_{i}.png', out)
    t = out[vy0:vy1, vx0:vx1].copy()
    cv2.putText(t, str(i), (10, 40), 0, 1.4, (0, 0, 255), 3)
    tiles.append(t)
if tiles:
    while len(tiles) % 2:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[j:j + 2]) for j in range(0, len(tiles), 2)]
    imwrite(f'{a.out}_cmp.png', np.vstack(rows))
    print(f'拼图：{a.out}_cmp.png')
