# -*- coding: utf-8 -*-
"""
1스테이지 배경 레이어 만들기 (원본 background1, background3.png 는 건드리지 않아요)

 background1.png : 하늘 + 들판  →  하늘은 색(그라데이션)만 쓰고, 들판만 잘라 'stage1/ground.png'
                                    (산이 하늘과 들판 '사이'에 들어가야 해서 둘을 나눠요)
 (구름은 background2-1.png 를 게임이 그대로 불러와 구름 하나하나를 따로 띄워요 — 여기서 만들 필요 없음)
 background3.png : 산          →  그림이 있는 부분만 잘라 'stage1/mountains.png'

사용법 (propeller-sky 폴더에서):  python tools/make_stage1_bg.py
마지막에 출력되는 값을 index.html 의 STAGE1_LAYERS 에 넣어요.
"""
import os, json
import numpy as np
from PIL import Image
from scipy import ndimage

OUT_SCALE = 0.8      # 저장 크기 배율 (원본 높이 1024 → 819)
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
out_dir = os.path.join(root, 'stage1')
os.makedirs(out_dir, exist_ok=True)

def load(name):
    return np.array(Image.open(os.path.join(root, name)).convert('RGBA')).astype(np.int16)

def crop_save(arr, name):
    """투명하지 않은 줄만 잘라서 저장하고, 잘린 위치(원본 기준 y, 높이)를 돌려줌"""
    rows = np.where(arr[..., 3].max(1) > 0)[0]
    y0, y1 = int(rows[0]), int(rows[-1]) + 1
    im = Image.fromarray(arr[y0:y1].astype(np.uint8), 'RGBA')
    im = im.resize((round(im.width * OUT_SCALE), round(im.height * OUT_SCALE)), Image.LANCZOS)
    im.save(os.path.join(out_dir, name), optimize=True)
    return y0, y1 - y0

meta = {}

# ---------- 1) background1: 하늘과 들판 나누기 ----------
b1 = load('background1.png')
H1, W1 = b1.shape[:2]
r, g, b = b1[..., 0], b1[..., 1], b1[..., 2]
skyish = (b >= g - 2) & (b - r > 18)                     # 파란 하늘색
lab, _ = ndimage.label(skyish)
top_ids = set(np.unique(lab[:40])) - {0}                  # 맨 위에서 이어지는 하늘만
sky = np.isin(lab, list(top_ids))
sky = ndimage.binary_closing(sky, iterations=2) | sky
# 하늘 그라데이션 색 뽑기 (하늘인 픽셀만 평균)
stops = []
for fy in [0.0, 0.2, 0.4, 0.55]:
    y = min(H1 - 1, int(fy * H1))
    band = b1[max(0, y - 3):y + 4][sky[max(0, y - 3):y + 4]]
    if len(band): stops.append([round(fy, 2), '#%02x%02x%02x' % tuple(int(v) for v in band[:, :3].mean(0))])
meta['skyStops'] = stops
ground = b1.copy()
edge = ndimage.binary_dilation(sky, iterations=1) & ~sky          # 경계 1픽셀은 반투명으로 부드럽게
ground[..., 3] = np.where(sky, 0, np.where(edge, 140, 255))
meta['ground'] = crop_save(ground, 'ground.png')

# ---------- 2) background3: 산 ----------
b3 = load('background3.png')
meta['mountains'] = crop_save(b3, 'mountains.png')

meta['srcW'], meta['srcH'] = W1, H1
print('저장 폴더:', out_dir)
print('STAGE1_LAYERS 값:', json.dumps(meta, ensure_ascii=False))
