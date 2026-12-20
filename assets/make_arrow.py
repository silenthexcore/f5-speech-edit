# -*- coding: utf-8 -*-
"""生成下拉框箭头图标 assets/arrow_down.png。

为什么要自绘：Qt 的 Fusion 风格自带箭头是浅灰色小三角，放在深色输入框上
几乎看不见（实测与背景亮度差不到 20/255）。这里画一个 V 形箭头，
透明背景、4 倍超采样后缩小，边缘才平滑。
"""
import os

from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))

SIZE = 20          # 逻辑尺寸（QSS 里也用 20px）
SCALE = 4          # 超采样倍数
COLOR = (174, 180, 196, 255)     # #aeb4c4，与次要文字同色系，深底上清晰但不过亮

big = SIZE * SCALE
img = Image.new("RGBA", (big, big), (0, 0, 0, 0))
d = ImageDraw.Draw(img)

# V 形：两段粗线，交点在下三分之一处
w = 2.2 * SCALE
m = 5.2 * SCALE                 # 左右留白
top = 7.0 * SCALE
bottom = 13.4 * SCALE
cx = big / 2
d.line([(m, top), (cx, bottom)], fill=COLOR, width=int(round(w)))
d.line([(cx, bottom), (big - m, top)], fill=COLOR, width=int(round(w)))
# 圆头：两段线的端点各补一个圆，避免尖角发虚
r = w / 2
for px, py in ((m, top), (cx, bottom), (big - m, top)):
    d.ellipse([px - r, py - r, px + r, py + r], fill=COLOR)

img = img.resize((SIZE, SIZE), Image.LANCZOS)
out = os.path.join(HERE, "arrow_down.png")
img.save(out)
print("arrow_down.png 已生成：", out, os.path.getsize(out), "bytes")
