"""中文数字转换（移植自 ChineseNumberHelper.cs）：年份逐字、区间横杠转"至/负"、独立数字转中文"""
from __future__ import annotations

import re
from decimal import Decimal
from typing import Optional, Tuple

_LOWER_DIGITS = "零一二三四五六七八九"
_UPPER_DIGITS = "零壹贰叁肆伍陆柒捌玖"
_UNITS = ["", "十", "百", "千"]
_BIG_UNITS = ["", "万", "亿", "兆"]
_UPPER_UNITS = ["", "拾", "佰", "仟"]
_UPPER_BIG_UNITS = ["", "万", "亿", "兆"]

_YEAR_RE = re.compile(r"(?P<num>\d+)年")
_SINGLE_NUM_RE = re.compile(r"[\d\.]+%?")


def _number_to_chinese(token: str, num: Decimal, is_upper: bool = False) -> str:
    digits = _UPPER_DIGITS if is_upper else _LOWER_DIGITS
    unit4 = _UPPER_UNITS if is_upper else _UNITS
    big_unit = _UPPER_BIG_UNITS if is_upper else _BIG_UNITS

    if num == 0:
        return digits[0]
    negative = num < 0
    num = abs(num)

    integer_part = int(num)
    frac_part = num - integer_part

    int_str = _convert_integer(integer_part, digits, unit4, big_unit)
    frac_str = ""
    if frac_part == 0 and ".0" in token:
        frac_str += "点零"
    if frac_part > 0:
        frac_str += "点"
        frac_text = f"{frac_part:.6f}".split(".")[1]
        for c in frac_text:
            frac_str += digits[int(c)]
        frac_str = frac_str.rstrip("零")
    res = int_str + frac_str
    if negative:
        res = "负" + res

    if res.startswith("一十"):
        return res[1:]
    return res


def _percent_to_chinese(percent_value: Decimal, is_upper: bool = False) -> str:
    num_text = _number_to_chinese("", percent_value, is_upper)
    return f"百分之{num_text}"


def _convert_integer(num: int, digits: str, unit4: list, big_units: list) -> str:
    if num == 0:
        return digits[0]
    parts = []
    big_idx = 0
    while num > 0:
        seg = num % 10000
        num //= 10000
        seg_str = _convert_four(seg, digits, unit4)
        if seg_str:
            seg_str += big_units[big_idx]
        parts.append(seg_str)
        big_idx += 1
    parts.reverse()
    result = "".join(parts)
    result = result.replace("零零", "零").replace("零零", "零")
    return result.strip("零")


def _convert_four(num: int, digits: str, units: list) -> str:
    if num == 0:
        return ""
    sb = []
    pos = 0
    last_zero = False
    n = num
    for _ in range(4):
        d = n % 10
        n //= 10
        if d != 0:
            if last_zero:
                sb.insert(0, digits[0])
            sb.insert(0, units[pos])
            sb.insert(0, digits[d])
            last_zero = False
        else:
            last_zero = True
        pos += 1
    return "".join(sb)


def _try_parse_number_or_percent(text: str) -> Tuple[Optional[Decimal], bool]:
    is_percent = False
    if text.endswith("%"):
        is_percent = True
        text = text[:-1]
    try:
        return Decimal(text), is_percent
    except Exception:
        return None, is_percent


def _number_one_by_one(num_str: str) -> str:
    return "".join(_LOWER_DIGITS[int(c)] for c in num_str)


def _convert_single_token(token: str, next_char: Optional[str], force_convert: bool) -> str:
    val, is_pct = _try_parse_number_or_percent(token)
    if val is None:
        return token

    if not force_convert and not is_pct:
        if not token.startswith("0") and len(token) != 4:
            return _number_to_chinese(token, val)
        else:
            if len(token) == 4 and (token.startswith("19") or token.startswith("20") or token.startswith("18")):
                if next_char and (next_char in _UNITS or next_char in _BIG_UNITS):
                    return _number_to_chinese(token, val)
                return _number_one_by_one(token)
            if token.startswith("0") and "." not in token and not is_pct:
                return _number_one_by_one(token)
            return _number_to_chinese(token, val)

    if is_pct:
        return _percent_to_chinese(val)
    else:
        if len(token) == 4 and (token.startswith("19") or token.startswith("20") or token.startswith("18")):
            return _number_one_by_one(token)
        return _number_to_chinese(token, val)


def _convert_year_digit_by_digit(text: str) -> str:
    if not text:
        return text

    def _repl(m):
        num_str = m.group("num")
        if len(num_str) == 4 or num_str[0] == "0":
            return _number_one_by_one(num_str) + "年"
        else:
            if len(num_str) == 2 and num_str.startswith("9"):
                return _number_one_by_one(num_str) + "年"
            return _number_to_chinese(num_str, Decimal(int(num_str))) + "年"

    return _YEAR_RE.sub(_repl, text)


def _replace_dash_to_zhi(text: str) -> str:
    if not text:
        return text
    chars = list(text)
    for i, ch in enumerate(chars):
        if ch in ("-", "‑", "－"):
            if i > 0:
                prev = chars[i - 1]
                if prev.isdigit() or prev in ("%", "％"):
                    chars[i] = "至"
                    continue
            if len(chars) > 1:
                if i == 0 or (i + 1 < len(chars) and chars[i + 1].isdigit()):
                    chars[i] = "负"
    return "".join(chars)


def process_text(text: str) -> str:
    """处理文本：年份逐字、横杠转至/负、独立数字转中文"""
    text = _convert_year_digit_by_digit(text)
    text = _replace_dash_to_zhi(text)

    def _repl(m):
        token = m.group(0)
        after_index = m.end()
        next_char = text[after_index] if after_index < len(text) else None
        return _convert_single_token(token, next_char, force_convert=False)

    # 注意：_repl 里引用的 text 是替换前的原文，与 C# 版行为一致
    result = _SINGLE_NUM_RE.sub(_repl, text)
    result = result.replace("，", ". ")

    end_char = result[-1] if len(result) > 1 else " "
    if end_char in ("，", "。", "；", "：", "？", "、", ",", "?"):
        return result[:-1]
    return result