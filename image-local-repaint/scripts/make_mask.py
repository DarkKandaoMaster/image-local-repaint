"""画全图尺寸的遮罩：白(255)=要改，黑(0)=不动。

用法：
  python make_mask.py --like base.png --out mask.png \
      --poly "3100,800 3300,780 3350,1000 3120,1050" --circle 3260,730,40 [--dilate 9]
--poly / --circle 可重复；--add 可叠加已有遮罩。
"""
import argparse
import sys

sys.stdout.reconfigure(encoding='utf-8')
import cv2
import numpy as np


def imread(p, flag=cv2.IMREAD_COLOR):
    return cv2.imdecode(np.fromfile(p, np.uint8), flag)


def imwrite(p, img):
    cv2.imencode('.' + p.rsplit('.', 1)[-1], img)[1].tofile(p)


ap = argparse.ArgumentParser()
ap.add_argument('--like', required=True, help='取尺寸的原图')
ap.add_argument('--out', required=True)
ap.add_argument('--poly', action='append', default=[], help='"x,y x,y ..."')
ap.add_argument('--circle', action='append', default=[], help='"x,y,r"')
ap.add_argument('--add', action='append', default=[], help='叠加已有遮罩文件')
ap.add_argument('--dilate', type=int, default=0, help='整体外扩像素')
a = ap.parse_args()

h, w = imread(a.like).shape[:2]
m = np.zeros((h, w), np.uint8)
for p in a.poly:
    pts = np.array([[int(v) for v in xy.split(',')] for xy in p.split()], np.int32)
    cv2.fillPoly(m, [pts], 255)
for c in a.circle:
    x, y, r = (int(v) for v in c.split(','))
    cv2.circle(m, (x, y), r, 255, -1)
for f in a.add:
    m |= (imread(f, cv2.IMREAD_GRAYSCALE) > 127).astype(np.uint8) * 255
if a.dilate:
    k = 2 * a.dilate + 1
    m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
imwrite(a.out, m)
ys, xs = np.nonzero(m)
print(f'遮罩 {a.out}：{len(xs)} 像素，范围 x {xs.min()}-{xs.max()}, y {ys.min()}-{ys.max()}' if len(xs) else '遮罩为空')
