"""裁局部 + 遮罩，并发调 images.edit 出 N 张候选。

用法：
  python crop_edit.py --image base.png --mask mask.png --x0 2900 --y0 560 \
      --prompt-file prompt.txt --ref ref1.png --ref ref2.png --n 4 --prefix work/rA \
      --env .env
产出：<prefix>_in.png（裁剪放大图）、<prefix>_mask.png（RGBA 遮罩）、<prefix>_0..N-1.png（候选）
--dry-run 只做裁剪和遮罩，不调接口。
"""
import argparse
import sys

sys.stdout.reconfigure(encoding='utf-8')
import base64
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np


def imread(p, flag=cv2.IMREAD_COLOR):
    return cv2.imdecode(np.fromfile(p, np.uint8), flag)


def imwrite(p, img):
    cv2.imencode('.png', img)[1].tofile(p)


def load_env(p):
    env = {}
    for line in Path(p).read_text(encoding='utf-8').splitlines():
        line = line.strip()
        if line and not line.startswith('#') and '=' in line:
            k, v = line.split('=', 1)
            env[k.strip()] = v.strip().strip('"').strip("'")
    return env


ap = argparse.ArgumentParser()
ap.add_argument('--image', required=True)
ap.add_argument('--mask', required=True, help='全图尺寸，白=要改')
ap.add_argument('--x0', type=int, required=True)
ap.add_argument('--y0', type=int, required=True)
ap.add_argument('--crop', type=int, default=640, help='原图裁剪边长')
ap.add_argument('--up', type=int, default=1024, help='送模型的边长')
ap.add_argument('--prompt-file', required=True)
ap.add_argument('--ref', action='append', default=[], help='参考图，可重复')
ap.add_argument('--n', type=int, default=4)
ap.add_argument('--prefix', required=True)
ap.add_argument('--env', required=True, help='含 OPENAI_API_KEY / OPENAI_BASE_URL 的 .env')
ap.add_argument('--model', default='gpt-image-2.6-sunburst')
ap.add_argument('--quality', default='max')
ap.add_argument('--dry-run', action='store_true')
a = ap.parse_args()

S, U = a.crop, a.up
img = imread(a.image)
m = imread(a.mask, cv2.IMREAD_GRAYSCALE)
H, W = img.shape[:2]
assert 0 <= a.x0 <= W - S and 0 <= a.y0 <= H - S, f'裁剪框越界：图 {W}x{H}，框 ({a.x0},{a.y0})+{S}'
crop = cv2.resize(img[a.y0:a.y0 + S, a.x0:a.x0 + S], (U, U), interpolation=cv2.INTER_LANCZOS4)
mc = cv2.resize(m[a.y0:a.y0 + S, a.x0:a.x0 + S], (U, U), interpolation=cv2.INTER_NEAREST)
assert (mc > 127).any(), '裁剪框里没有遮罩'
pre = a.prefix
Path(pre).parent.mkdir(parents=True, exist_ok=True)
imwrite(f'{pre}_in.png', crop)
rgba = np.dstack([crop, np.where(mc > 127, 0, 255).astype(np.uint8)])  # alpha 0 = 要改
imwrite(f'{pre}_mask.png', rgba)
print(f'已写 {pre}_in.png / {pre}_mask.png')
if a.dry_run:
    raise SystemExit

from openai import OpenAI  # noqa: E402

env = load_env(a.env)
client = OpenAI(api_key=env['OPENAI_API_KEY'], base_url=env.get('OPENAI_BASE_URL') or None, timeout=600)
prompt = Path(a.prompt_file).read_text(encoding='utf-8')


def one(i):
    fs = [open(f'{pre}_in.png', 'rb')] + [open(r, 'rb') for r in a.ref]
    try:
        with open(f'{pre}_mask.png', 'rb') as mk:
            # 该模型不支持 input_fidelity，不要加
            r = client.images.edit(model=a.model, image=fs if a.ref else fs[0], mask=mk,
                                   prompt=prompt, size=f'{U}x{U}', quality=a.quality)
    finally:
        for f in fs:
            f.close()
    Path(f'{pre}_{i}.png').write_bytes(base64.b64decode(r.data[0].b64_json))
    print(f'[{i}] 完成', flush=True)


with ThreadPoolExecutor(a.n) as pool:
    futs = {pool.submit(one, i): i for i in range(a.n)}
    for f, i in futs.items():
        try:
            f.result()
        except Exception as e:
            print(f'[{i}] 失败：{e}')
