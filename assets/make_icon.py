# -*- coding: utf-8 -*-
"""生成程序图标：深色圆角方块 + 蓝色声波 + 绿色修正对勾。"""
import os

from PIL import Image, ImageDraw

# 图标保存在本脚本所在目录（assets/），与调用时的当前工作目录无关。
# setup.bat 是从项目根目录调本脚本的，直接写相对路径会把图标生成到项目根目录，
# 而 f5_edit.spec 读的是 assets/icon.png / assets/icon.ico。
HERE = os.path.dirname(os.path.abspath(__file__))

SIZE = 512
BG = (30, 32, 40, 255)
WAVE = (90, 140, 255, 255)
CHECK = (60, 220, 130, 255)

img = Image.new("RGBA", (SIZE, SIZE), (0, 0, 0, 0))
d = ImageDraw.Draw(img)
# 圆角方块
d.rounded_rectangle([8, 8, SIZE - 8, SIZE - 8], radius=96, fill=BG)
# 声波：中间高、两边低的竖条
import math
bars = 13
for i in range(bars):
    x = 70 + i * 30
    h = int(150 * (0.45 + 0.55 * math.sin(math.pi * i / (bars - 1)))) + 40
    y0 = SIZE // 2 - h // 2 - 20
    d.rounded_rectangle([x, y0, x + 16, y0 + h], radius=8, fill=WAVE)
# 右下角绿色对勾圆徽
cx, cy, r = 392, 392, 78
d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(24, 28, 34, 255), outline=CHECK, width=8)
d.line([cx - 36, cy + 2, cx - 8, cy + 30, cx + 42, cy - 30], fill=CHECK, width=16, joint="curve")
img.save(os.path.join(HERE, "icon.png"))
img.save(os.path.join(HERE, "icon.ico"), sizes=[(256, 256), (128, 128), (64, 64), (48, 48), (32, 32), (16, 16)])
print("icon.png / icon.ico 已生成")
