"""把旧版本某块区域原样拿回来（用户说"这里改回那一版"）。不调接口。

做法：两版逐像素做差 → 只保留 --box 框内的差异 → 外扩 + 羽化 → 旧版贴回当前版。
框外的差异（别处的修改）保持当前版。

用法：
  python restore_from_old.py --old v2.png --cur cur.png --box 785,2160,0,3840 --out new.png [--view y0,y1,x0,x1]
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
ap.add_argument('--old', required=True)
ap.add_argument('--cur', required=True)
ap.add_argument('--box', required=True, help='y0,y1,x0,x1：只取这个框里的差异')
ap.add_argument('--out', required=True)
ap.add_argument('--thresh', type=int, default=2)
ap.add_argument('--dilate', type=int, default=25)
ap.add_argument('--sigma', type=float, default=4)
ap.add_argument('--view', help='额外输出这个框的预览图 <out>_view.png')
a = ap.parse_args()

old, cur = imread(a.old), imread(a.cur)
assert old.shape == cur.shape, '两版尺寸不同'
diff = (np.abs(old.astype(int) - cur.astype(int)).max(2) > a.thresh).astype(np.uint8) * 255
y0, y1, x0, x1 = [int(v) for v in a.box.split(',')]
d = np.zeros_like(diff)
d[y0:y1, x0:x1] = diff[y0:y1, x0:x1]
n, _, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(diff, np.ones((15, 15), np.uint8)))
print('两版全部差异块 (x, y, w, h, 面积)：')
for s in st[1:]:
    if s[4] > 200:
        print('  ', s.tolist())
al = cv2.GaussianBlur(cv2.dilate(d, np.ones((a.dilate, a.dilate), np.uint8)).astype(np.float32) / 255, (0, 0), a.sigma)[..., None]
out = (old * al + cur * (1 - al)).round().astype(np.uint8)
imwrite(a.out, out)
print(f'已写 {a.out}')
if a.view:
    vy0, vy1, vx0, vx1 = [int(v) for v in a.view.split(',')]
    imwrite(a.out.rsplit('.', 1)[0] + '_view.png', out[vy0:vy1, vx0:vx1])
