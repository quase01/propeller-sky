# -*- coding: utf-8 -*-
"""
캐릭터 스프라이트 정리 도구
 - character1.png (4칸 x 3줄, 바둑판 무늬 배경이 그림에 박혀 있음)을 읽어서
 - 바둑판 배경을 투명하게 지우고
 - 프레임마다 캐릭터 몸 중심을 같은 자리에 맞춰
 - 게임에서 쓰는 character1_sheet.png 로 저장합니다. (원본 파일은 건드리지 않아요)

사용법 (propeller-sky 폴더에서):  python tools/make_sprite.py
다른 그림을 쓰려면:              python tools/make_sprite.py 새그림.png
"""
import sys, json, os
import numpy as np
from PIL import Image
from scipy import ndimage

COLS, ROWS = 4, 3          # 가로 4칸, 세로 3줄 (1줄 이동, 2줄 공격, 3줄 피격)
OUT_SCALE = 0.5            # 저장할 때 크기 배율 (파일을 가볍게)

here = os.path.dirname(os.path.abspath(__file__))
root = os.path.dirname(here)
src = sys.argv[1] if len(sys.argv) > 1 else os.path.join(root, 'character1.png')
out_png = os.path.join(root, 'character1_sheet.png')

im = np.array(Image.open(src).convert('RGBA')).astype(np.int16)
H, W = im.shape[:2]
rgb = im[..., :3]
mx, mn = rgb.max(-1), rgb.min(-1)

# 1) 배경 후보: 밝고(흰색/연회색) 색이 거의 없는 픽셀
cand = (mn > 185) & (mx - mn < 28)
lab, n = ndimage.label(cand)
bg = np.zeros((H, W), bool)
border = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))) - {0}
grayish = (mn > 195) & (mx < 238)       # 바둑판의 회색 칸
gray_cnt = ndimage.sum(grayish, lab, index=np.arange(1, n + 1))
size_cnt = ndimage.sum(np.ones_like(cand), lab, index=np.arange(1, n + 1))
for i in range(1, n + 1):
    # 테두리와 이어진 배경 + 팔·다리 사이에 갇힌 바둑판 조각(회색 칸이 섞여 있음)
    if i in border or (size_cnt[i - 1] > 40 and gray_cnt[i - 1] / size_cnt[i - 1] > 0.12):
        bg |= lab == i

# 2) 테두리에 남는 연한 테두리(헤일로) 지우기: 배경 옆의 밝은 무채색 픽셀
soft = (mn > 150) & (mx - mn < 40)
for _ in range(2):
    grow = ndimage.binary_dilation(bg) & soft
    bg |= grow

alpha = np.where(bg, 0, 255).astype(np.uint8)
alpha = ndimage.binary_opening(alpha > 0, iterations=1).astype(np.uint8) * 255   # 작은 점 없애기

# 3) 덩어리(캐릭터, 물줄기 등)를 찾아서 칸에 배정
objs, m = ndimage.label(alpha > 0, structure=np.ones((3, 3)))
cw, ch = W / COLS, H / ROWS
frames = {(r, c): [] for r in range(ROWS) for c in range(COLS)}
sizes = ndimage.sum(np.ones((H, W)), objs, index=np.arange(1, m + 1))
coms = ndimage.center_of_mass(np.ones((H, W)), objs, index=np.arange(1, m + 1))
slices = ndimage.find_objects(objs)
for i in range(m):
    if sizes[i] < 40:
        continue
    cy, cx = coms[i]
    r, c = min(ROWS - 1, int(cy // ch)), min(COLS - 1, int(cx // cw))
    frames[(r, c)].append(i + 1)

# 4) 프레임마다 가장 큰 덩어리(캐릭터 몸)의 중심을 기준점으로
info = {}
for key, ids in frames.items():
    main = max(ids, key=lambda k: sizes[k - 1])
    ay, ax = coms[main - 1]
    ys = [slices[k - 1][0] for k in ids]; xs = [slices[k - 1][1] for k in ids]
    info[key] = dict(ids=ids, ax=ax, ay=ay,
                     x0=min(s.start for s in xs), x1=max(s.stop for s in xs),
                     y0=min(s.start for s in ys), y1=max(s.stop for s in ys),
                     main_h=slices[main - 1][0].stop - slices[main - 1][0].start)
L = max(v['ax'] - v['x0'] for v in info.values()) + 4
R = max(v['x1'] - v['ax'] for v in info.values()) + 4
T = max(v['ay'] - v['y0'] for v in info.values()) + 4
B = max(v['y1'] - v['ay'] for v in info.values()) + 4
fw, fh = int(np.ceil(L + R)), int(np.ceil(T + B))

rgba = np.dstack([im[..., :3].astype(np.uint8), alpha])
sheet = Image.new('RGBA', (fw * COLS, fh * ROWS), (0, 0, 0, 0))
for (r, c), v in info.items():
    mask = np.isin(objs, v['ids'])
    piece = rgba.copy(); piece[..., 3] = np.where(mask, alpha, 0)
    crop = Image.fromarray(piece[v['y0']:v['y1'], v['x0']:v['x1']])
    px = int(round(c * fw + L - (v['ax'] - v['x0'])))
    py = int(round(r * fh + T - (v['ay'] - v['y0'])))
    sheet.alpha_composite(crop, (px, py))

ow, oh = int(sheet.width * OUT_SCALE), int(sheet.height * OUT_SCALE)
sheet = sheet.resize((ow, oh), Image.LANCZOS)
sheet.save(out_png, optimize=True)
meta = dict(cols=COLS, rows=ROWS, fw=ow // COLS, fh=oh // ROWS,
            ax=round(L * OUT_SCALE, 1), ay=round(T * OUT_SCALE, 1),
            bodyH=round(float(np.median([v['main_h'] for v in info.values()])) * OUT_SCALE, 1))
print('저장:', out_png, sheet.size)
print('게임 설정용 값:', json.dumps(meta))
