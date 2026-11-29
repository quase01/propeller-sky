# -*- coding: utf-8 -*-
"""
체력 회복 아이템 그림 만들기 (원본 torayaki.png 는 건드리지 않아요)
 - 회색 배경을 투명하게 지우고
 - 왼쪽(통째로) 그림 → items/heal.png       : 날아오는 아이템
 - 오른쪽(반으로 쪼갠) 그림 → items/heal_bite.png : 먹었을 때 잠깐 보이는 그림

사용법 (propeller-sky 폴더에서):  python tools/make_item.py
"""
import os
import numpy as np
from PIL import Image
from scipy import ndimage

OUT_W = 256          # 저장할 그림 폭(픽셀)
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
out_dir = os.path.join(root, 'items')
os.makedirs(out_dir, exist_ok=True)

im = np.array(Image.open(os.path.join(root, 'torayaki.png')).convert('RGBA')).astype(np.int16)
rgb = im[..., :3]
mx, mn = rgb.max(-1), rgb.min(-1)
# 배경 후보: 밝은 회색(무채색) — 테두리와 이어진 부분만 배경으로
cand = (mn > 200) & (mx - mn < 22)
lab, _ = ndimage.label(cand)
border = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))) - {0}
bg = np.isin(lab, list(border))
# 가장자리의 옅은 테두리(헤일로)도 정리
soft = (mn > 175) & (mx - mn < 30)
for _ in range(2):
    bg |= ndimage.binary_dilation(bg) & soft
alpha = np.where(bg, 0, 255).astype(np.uint8)
alpha = (ndimage.binary_opening(alpha > 0, iterations=2) * 255).astype(np.uint8)
# 가장자리 1픽셀은 반투명으로 부드럽게
edge = (alpha > 0) & ndimage.binary_dilation(alpha == 0)
alpha[edge] = 150

# 그림 덩어리 찾기 → 큰 것 2개를 왼쪽/오른쪽 순서로
objs, n = ndimage.label(alpha > 0)
sizes = ndimage.sum(alpha > 0, objs, index=np.arange(1, n + 1))
big = [i + 1 for i in np.argsort(sizes)[::-1] if sizes[i] > 20000]
groups = []   # 오른쪽 그림은 두 조각이라 x 위치로 묶어요
H, W = alpha.shape
for side, (x0, x1) in enumerate([(0, W // 2), (W // 2, W)]):
    ids = [i for i in big if x0 <= ndimage.center_of_mass(objs == i)[1] < x1]
    groups.append(ids)

rgba = np.dstack([rgb.astype(np.uint8), alpha])
for name, ids in zip(['heal.png', 'heal_bite.png'], groups):
    mask = np.isin(objs, ids)
    ys, xs = np.where(mask)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    piece = rgba[y0:y1, x0:x1].copy()
    piece[..., 3] = np.where(mask[y0:y1, x0:x1], piece[..., 3], 0)
    out = Image.fromarray(piece, 'RGBA')
    out = out.resize((OUT_W, round(out.height * OUT_W / out.width)), Image.LANCZOS)
    out.save(os.path.join(out_dir, name), optimize=True)
    print('저장:', name, out.size)
