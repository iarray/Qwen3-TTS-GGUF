"""71-Build-Pinyin-Data.py - 生成多音字同音替换候选表（仅常用字）

输出：
  dubbing/data/homophones.json      { "hang2": ["航", ...], ... }
  dubbing/data/reading_shares.json  { "行": {"main": "xing2", "shares": {...}}, ... }

规则：
  - homophones：候选字只收《通用规范汉字表》一级常用字（3500 字，
    来源 models/g2pw/level1.txt）；每个字只归入默认读音（pypinyin 首音），
    单音字优先、再按 jieba 字频降序
  - reading_shares：用 jieba 全部中文词条 + 词频，统计每个多音字各读音占比，
    main 即「最常用读音」；运行时只有 g2pW 读音 ≠ main 才替换（只钉死非默认读音）

用法：
    .venv\\Scripts\\python 71-Build-Pinyin-Data.py
"""
from __future__ import annotations

import json
import math
import shutil
from collections import defaultdict
from pathlib import Path

from pypinyin import Style, pinyin

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "dubbing" / "data"
OUT_HOMO = DATA_DIR / "homophones.json"
OUT_SHARES = DATA_DIR / "reading_shares.json"
LEVEL1_SRC = ROOT / "models" / "g2pw" / "level1.txt"
LEVEL1_DST = DATA_DIR / "level1.txt"

# 每个音节保留的候选字数
TOP_N = 12


def load_level1() -> list[str]:
    path = LEVEL1_SRC if LEVEL1_SRC.exists() else LEVEL1_DST
    if not path.exists():
        raise FileNotFoundError(
            f"找不到常用字表：{LEVEL1_SRC}（《通用规范汉字表》一级 3500 字，一行一字）")
    chars = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
    chars = [c for c in chars if c and len(c) == 1 and "\u4e00" <= c <= "\u9fff"]
    if len(chars) < 3000:
        raise ValueError(f"常用字表数量异常：{len(chars)}")
    return chars


def scan_char_weights(level1: set[str]) -> dict[str, float]:
    """按 jieba 词频统计字频（只统计常用字表内的字）"""
    import jieba

    jieba.initialize()
    char_weight: dict[str, float] = defaultdict(float)
    for word, freq in jieba.dt.FREQ.items():
        if not word or len(word) > 4:
            continue
        if not all("\u4e00" <= ch <= "\u9fff" for ch in word):
            continue
        w = math.log(freq + 1)
        for ch in word:
            if ch in level1:
                char_weight[ch] += w
    return char_weight


def scan_reading_weights() -> dict[str, dict[str, float]]:
    """用 jieba 全部中文词条 + 词频，统计每个字各读音的权重（用于判断最常用读音）"""
    import jieba

    jieba.initialize()
    rw: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for word, freq in jieba.dt.FREQ.items():
        if not word or len(word) > 4:
            continue
        if not all("\u4e00" <= c <= "\u9fff" for c in word):
            continue
        w = math.log(freq + 1)
        rs = pinyin(word, style=Style.TONE3, heteronym=False)
        for i, ch in enumerate(word):
            if i < len(rs) and rs[i]:
                py = rs[i][0]
                if any(c.isdigit() for c in py):
                    rw[ch][py] += w
    return rw


def build_reading_shares(rw: dict[str, dict[str, float]]) -> dict[str, dict]:
    """每个多音字的最常用读音（main = pypinyin 默认读音，规范词典口径）+ 各读音语料占比"""
    shares: dict[str, dict] = {}
    for ch, d in rw.items():
        if len(d) < 2:
            continue
        total = sum(d.values())
        if total <= 0:
            continue
        items = sorted(d.items(), key=lambda kv: -kv[1])
        default = pinyin(ch, style=Style.TONE3, heteronym=True)[0]
        main = default[0] if default else items[0][0]
        shares[ch] = {
            "main": main,
            "shares": {k: round(v / total, 3) for k, v in items},
        }
    return dict(sorted(shares.items()))


def build_homophones(chars: list[str], char_weight: dict[str, float]) -> dict[str, list[str]]:
    buckets: dict[str, list[tuple[int, float, str]]] = defaultdict(list)
    for ch in chars:
        py = pinyin(ch, style=Style.TONE3, heteronym=True)
        if not py or not py[0]:
            continue
        tone3 = py[0][0]  # 默认读音
        if not any(c.isdigit() for c in tone3) or tone3.endswith("5"):
            continue
        is_mono = 1 if len(py[0]) == 1 else 0
        buckets[tone3].append((is_mono, char_weight.get(ch, 0.0), ch))

    result: dict[str, list[str]] = {}
    for tone3, items in buckets.items():
        # 单音字优先（避免替换字本身又被上下文读成别的音），再按字频降序
        items.sort(key=lambda x: (-x[0], -x[1], x[2]))
        result[tone3] = [ch for _, _, ch in items[:TOP_N]]
    return dict(sorted(result.items()))


def main() -> None:
    chars = load_level1()
    level1 = set(chars)
    char_weight = scan_char_weights(level1)
    shares = build_reading_shares(scan_reading_weights())
    homo = build_homophones(chars, char_weight)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(LEVEL1_SRC if LEVEL1_SRC.exists() else LEVEL1_DST, LEVEL1_DST)
    OUT_HOMO.write_text(json.dumps(homo, ensure_ascii=False, indent=0), encoding="utf-8")
    OUT_SHARES.write_text(json.dumps(shares, ensure_ascii=False, indent=0), encoding="utf-8")

    print(f"常用字 {len(chars)} 个 → 写入 {OUT_HOMO}：{len(homo)} 个音节")
    print(f"写入 {OUT_SHARES}：{len(shares)} 个多音字的最常用读音")
    for py in ("hang2", "chong2", "zhang3", "jue2", "yue4", "chu3", "yu4",
               "qiang3", "jiao4", "qu3", "she4", "zhong4", "le5", "me5"):
        print(f"  {py}: {homo.get(py, [])}")
    for ch in "行重长乐处为会没说角强解曾宿都中种空还给便数":
        info = shares.get(ch)
        if info:
            print(f"  {ch}: main={info['main']} shares={info['shares']}")


if __name__ == "__main__":
    main()
