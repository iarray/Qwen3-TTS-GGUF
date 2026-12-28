"""生成应用 Logo（assets/logo.png / logo_64.png / logo.ico）
运行：.venv/Scripts/python make_logo.py
"""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"


def _rounded_mask(size: int, radius: int) -> Image.Image:
    mask = Image.new("L", (size, size), 0)
    d = ImageDraw.Draw(mask)
    d.rounded_rectangle([0, 0, size - 1, size - 1], radius=radius, fill=255)
    return mask


def make_logo(size: int = 256) -> Image.Image:
    S = size * 4  # supersample
    # 渐变背景（清新薄荷绿 → 湖水青，与 minty-light 皮肤呼应）
    grad = Image.new("RGB", (S, S), (52, 211, 153))
    px = grad.load()
    c1 = (52, 211, 153)   # #34d399
    c2 = (13, 148, 136)   # #0d9488
    for y in range(S):
        for x in range(S):
            t = (x + y) / (2 * S)
            px[x, y] = (
                int(c1[0] + (c2[0] - c1[0]) * t),
                int(c1[1] + (c2[1] - c1[1]) * t),
                int(c1[2] + (c2[2] - c1[2]) * t),
            )

    mask = _rounded_mask(S, int(S * 0.22))
    canvas = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    canvas.paste(grad, (0, 0), mask)
    d = ImageDraw.Draw(canvas)

    # 波形条（白色，5 根圆角竖条，模拟声波）
    bars = [0.30, 0.55, 0.82, 0.55, 0.30]
    n = len(bars)
    left = S * 0.18
    right = S * 0.82
    gap = (right - left) / (n - 1)
    bar_w = S * 0.085
    cy = S * 0.5
    for i, h_ratio in enumerate(bars):
        cx = left + gap * i
        bh = S * 0.52 * h_ratio
        x0, x1 = cx - bar_w / 2, cx + bar_w / 2
        y0, y1 = cy - bh / 2, cy + bh / 2
        d.rounded_rectangle([x0, y0, x1, y1], radius=bar_w / 2, fill=(255, 255, 255, 240))

    # 顶部小圆点（装饰）
    r = S * 0.035
    d.ellipse([S * 0.78 - r, S * 0.18 - r, S * 0.78 + r, S * 0.18 + r], fill=(255, 255, 255, 200))

    return canvas.resize((size, size), Image.LANCZOS)


def main() -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    big = make_logo(256)
    big.save(ASSETS / "logo.png")
    make_logo(64).save(ASSETS / "logo_64.png")
    big.save(ASSETS / "logo.ico", format="ICO",
             sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
    print("logo 已生成：", ASSETS)


if __name__ == "__main__":
    main()
