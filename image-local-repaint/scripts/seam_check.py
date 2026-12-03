"""查接缝：把亮度对比放大后输出，天空里的细缝、色块边界一眼可见。也输出同框原色放大图。

用法：
  python seam_check.py --image out.png --box 350,1150,3000,3600 --out work/seam [--gain 4] [--zoom 1]
产出：<out>_amp.png（对比放大）、<out>_rgb.png（原色）。
"""
import argparse
import sys

sys.stdout.reconfigure(encoding='utf-8')

import cv2
import numpy as np


def imread(p):
    return cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)


def imwrite(p, img):
    cv2.imencode('.png', img)[1].tofile(p)


ap = argparse.ArgumentParser()
ap.add_argument('--image', required=True)
ap.add_argument('--box', required=True, help='y0,y1,x0,x1')
ap.add_argument('--out', required=True)
ap.add_argument('--gain', type=float, default=4)
ap.add_argument('--zoom', type=float, default=1)
a = ap.parse_args()

img = imread(a.image)
y0, y1, x0, x1 = [int(v) for v in a.box.split(',')]
c = img[y0:y1, x0:x1]
g = c.astype(float).mean(2)
amp = ((g - g.mean()) * a.gain + 128).clip(0, 255).astype(np.uint8)
if a.zoom != 1:
    c = cv2.resize(c, None, fx=a.zoom, fy=a.zoom, interpolation=cv2.INTER_LANCZOS4)
    amp = cv2.resize(amp, None, fx=a.zoom, fy=a.zoom, interpolation=cv2.INTER_LANCZOS4)
imwrite(a.out + '_amp.png', amp)
imwrite(a.out + '_rgb.png', c)
print(f'已写 {a.out}_amp.png / {a.out}_rgb.png')
