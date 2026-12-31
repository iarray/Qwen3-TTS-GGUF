"""视频成片后期素材：右上角水印图（PNG）与白字黑边字幕（ASS）。

设计：
  · 水印与截图一致：右上角半透明深色圆角底框 + 白色文字，支持多行、右对齐（可改居中/左对齐）；
    日期单独一个小底框叠在下方、与主框右边缘对齐；日期默认今天（YYYY.MM.DD），可自定义。
  · 字幕：白字 + 黑色描边、底部居中、微软雅黑加粗；用 ASS 交给 ffmpeg(libass) 烧录。
  · 所有尺寸按成片高度等比缩放，1080p / 720p / 竖屏都保持相同观感。
"""
from __future__ import annotations

import datetime
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional

# 水印配色（RGBA）：半透明深灰底 + 白字（与参考截图一致）
_WM_BG = (32, 32, 32, 190)
_WM_FG = (255, 255, 255, 255)

_WIN_FONTS_BOLD = (
    r"C:\Windows\Fonts\msyhbd.ttc",
    r"C:\Windows\Fonts\msyh.ttc",
    r"C:\Windows\Fonts\simhei.ttf",
    r"C:\Windows\Fonts\arialbd.ttf",
)


@dataclass
class WatermarkSpec:
    """右上角水印配置"""
    text: str = ""                 # 内容，支持多行（\n 换行）
    show_date: bool = True         # 是否显示日期行
    date_text: str = ""            # 日期文字；为空 = 渲染当天 YYYY.MM.DD
    align: str = "right"           # right / center / left（文字在底框内的对齐方式）

    def resolved_date(self) -> str:
        d = (self.date_text or "").strip()
        return d if d else datetime.date.today().strftime("%Y.%m.%d")

    def lines(self) -> List[str]:
        return [ln.rstrip() for ln in (self.text or "").replace("\r\n", "\n")
                .replace("\r", "\n").split("\n")]

    def is_empty(self) -> bool:
        if self.show_date:
            return False
        return not any(ln.strip() for ln in self.lines())


def _load_font(size: int, bold: bool = True):
    from PIL import ImageFont
    for path in _WIN_FONTS_BOLD:
        try:
            if Path(path).exists():
                return ImageFont.truetype(path, size)
        except Exception:
            continue
    try:
        return ImageFont.load_default(size=size)
    except Exception:
        return ImageFont.load_default()


def build_watermark_png(spec: WatermarkSpec, width: int, height: int,
                        out_path: str,
                        log: Optional[Callable[[str], None]] = None) -> Optional[str]:
    """生成与成片同尺寸的透明 PNG（水印画在右上角）。空水印返回 None。"""
    if spec.is_empty():
        return None
    from PIL import Image, ImageDraw

    width = int(width) if width and width > 0 else 1920
    height = int(height) if height and height > 0 else 1080
    ss = 2  # 2x 超采样，缩小后圆角与文字更干净

    fs = max(14, round(height * 0.030)) * ss
    line_h = round(fs * 1.26)
    pad_x = round(fs * 0.42)
    pad_y = round(fs * 0.30)
    radius = round(fs * 0.24)
    margin = round(height * 0.014) * ss
    box_gap = round(fs * 0.24)
    text_lines = [ln for ln in spec.lines() if ln.strip() or len(spec.lines()) == 1]
    # 去掉首尾空行，但保留中间的空行
    while text_lines and not text_lines[0].strip():
        text_lines.pop(0)
    while text_lines and not text_lines[-1].strip():
        text_lines.pop()
    show_date = bool(spec.show_date)
    date_txt = spec.resolved_date() if show_date else ""
    if not text_lines and not show_date:
        return None

    font = _load_font(fs, bold=True)
    img = Image.new("RGBA", (width * ss, height * ss), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    def measure(text: str) -> int:
        try:
            return int(round(draw.textlength(text, font=font)))
        except Exception:
            return int(len(text) * fs * 0.9)

    align = (spec.align or "right").strip().lower()
    if align not in ("right", "center", "left"):
        align = "right"
    anchor_for = {"right": "rm", "center": "mm", "left": "lm"}[align]

    right_edge = width * ss - margin
    cursor_y = margin

    def draw_box(texts: List[str], pad_top: int, pad_bottom: int,
                 line_step: int, lh: int) -> int:
        """在 cursor_y 处画一个右边缘对齐 right_edge 的圆角底框，返回框底 y。"""
        nonlocal cursor_y
        if not texts:
            return cursor_y
        max_w = max(measure(t) for t in texts)
        box_w = max_w + pad_x * 2
        box_h = lh * len(texts) + pad_top + pad_bottom
        left = right_edge - box_w
        top = cursor_y
        draw.rounded_rectangle([left, top, right_edge, top + box_h],
                               radius=radius, fill=_WM_BG)
        # 文本区域：文字按 align 在底框内对齐
        if align == "right":
            tx = right_edge - pad_x
        elif align == "left":
            tx = left + pad_x
        else:
            tx = left + box_w / 2.0
        for i, t in enumerate(texts):
            cy = top + pad_top + lh * (i + 0.5)
            draw.text((tx, cy), t, font=font, fill=_WM_FG, anchor=anchor_for)
        cursor_y = top + box_h
        return cursor_y

    if text_lines:
        draw_box(text_lines, pad_y, pad_y, line_h, line_h)
        if show_date:
            cursor_y += box_gap
    if show_date:
        # 日期单独一个小底框（高度更紧凑），同样右对齐
        date_pad_y = round(fs * 0.22)
        date_lh = round(fs * 1.40)
        draw_box([date_txt], date_pad_y, date_pad_y, date_lh, date_lh)

    img = img.resize((width, height), Image.LANCZOS)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, format="PNG")
    if log:
        n_line = len(text_lines) + (1 if show_date else 0)
        log(f"水印图已生成：{n_line} 行（对齐={align}，"
            f"{'含日期 ' + date_txt if show_date else '不含日期'}）")
    return out_path


# ---------------------------------------------------------------- ASS 字幕

def _ass_escape(text: str) -> str:
    """ASS 文本转义：换行→\\N，花括号替换为全角避免被当作样式覆盖。"""
    s = (text or "").replace("\r\n", "\n").replace("\r", "\n")
    s = s.replace("{", "｛").replace("}", "｝")
    s = s.replace("\n", r"\N")
    return s.strip()


def _ass_time(sec: float) -> str:
    sec = max(0.0, float(sec))
    cs = int(round(sec * 100))
    h, rem = divmod(cs, 360000)
    m, rem = divmod(rem, 6000)
    s, cs = divmod(rem, 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def build_ass(items, width: int, height: int, out_path: str,
              log: Optional[Callable[[str], None]] = None) -> Optional[str]:
    """把字幕项写成 ASS（白字黑边、底部居中、微软雅黑加粗）。无字幕内容返回 None。"""
    rows = []
    for it in items or []:
        txt = _ass_escape(getattr(it, "text", "") or "")
        start = float(getattr(it, "start", 0.0) or 0.0)
        end = float(getattr(it, "end", 0.0) or 0.0)
        if not txt or end <= start + 0.01:
            continue
        rows.append((start, end, txt))
    if not rows:
        return None
    rows.sort(key=lambda r: r[0])

    w = int(width) if width and width > 0 else 1920
    h = int(height) if height and height > 0 else 1080
    fs = max(18, round(h * 0.053))
    outline = max(2, round(fs * 0.095))
    mv = round(h * 0.055)
    ml = round(w * 0.05)

    lines = [
        "[Script Info]",
        "ScriptType: v4.00+",
        f"PlayResX: {w}",
        f"PlayResY: {h}",
        "WrapStyle: 0",
        "ScaledBorderAndShadow: yes",
        "YCbCr Matrix: TV.709",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, "
        "OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, "
        "ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, "
        "MarginR, MarginV, Encoding",
        # 白色文字 + 纯黑描边（&H00FFFFFF 白，&H00000000 黑），无阴影，底部居中(2)
        f"Style: Default,Microsoft YaHei,{fs},&H00FFFFFF,&H00FFFFFF,&H00000000,"
        f"&H80000000,-1,0,0,0,100,100,0,0,1,{outline},0,2,{ml},{ml},{mv},1",
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]
    for start, end, txt in rows:
        lines.append(
            f"Dialogue: 0,{_ass_time(start)},{_ass_time(end)},Default,,0,0,0,,{txt}")
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text("\n".join(lines) + "\n", encoding="utf-8-sig")
    if log:
        log(f"字幕样式已生成：{len(rows)} 条（白字黑边，字号 {fs}px，"
            f"描边 {outline}px）")
    return out_path
