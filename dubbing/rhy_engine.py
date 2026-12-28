"""ERNIE 韵律边界预测引擎（PaddleSpeech rhy 模型，ONNX 纯 CPU 推理）

模型来源：PaddlePaddle/PaddleSpeech（Apache-2.0）`examples/other/rhy`
  权重：ernie-1.0_aishellcsmsc_ckpt_1.3.0.zip（训练数据 AISHELL-3 / CSMSC 韵律标注）
  结构：ERNIE-1.0 base（12 层 / 768 / 12 头 / relu / post-LN / vocab 18000 / pos 513）
        + Linear(768, 5) 逐字符 5 分类（无 CRF）
  标签：0=无边界，1/2/3/4 对应 #1/#2/#3/#4
        （官方 README 的 F1：#1 0.91、#2 0.64、#3 0.87、#4 0.87）
  输入：[CLS] + 逐字符 token + [SEP]，token_type_ids 全 0；
        文本先按官方预处理清洗：小写，仅保留 [a-z0-9 汉字]（标点/空格不送模型）

模型目录需要包含：
  rhy.int8.onnx（QUInt8 per-channel 量化，约 100MB；也兼容 rhy.onnx / rhy.fp32.onnx）
  vocab.txt（ERNIE-1.0 词表，17964 行）

说明：官方 tokenizer 把文本拆成逐字符 word 再 WordPiece，因此每个字符严格对应
一个 token；这里直接逐字符查词表（不在表内用 [UNK]），省掉整条分词流水线。
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from .prosody import _ALL_PUNCT, _STRONG_PUNCT, _WEAK_PUNCT

MODEL_CANDIDATES = ("rhy.int8.onnx", "rhy.onnx", "rhy.fp32.onnx")
# 单次前向最多送 500 个字符（ERNIE position 513，留出 [CLS]/[SEP]）
_MAX_CHARS_PER_CALL = 500


def _is_keep_char(ch: str) -> Optional[str]:
    """官方 _clean_text 口径：小写后仅保留 a-z0-9 与汉字，返回小写字符；丢弃返回 None"""
    low = ch.lower()
    if len(low) != 1:
        return None
    c = low
    if ("a" <= c <= "z") or ("0" <= c <= "9") or ("\u4e00" <= c <= "\u9fa5"):
        return c
    return None


class RhyEngine:
    """ERNIE 韵律模型 ONNX 推理封装（线程内单次调用，自身线程安全由 onnxruntime 保证）"""

    def __init__(self, model_dir: str, threads: int = 4):
        self.model_dir = Path(model_dir)
        self.model_path = self._find_model(self.model_dir)
        if self.model_path is None:
            raise FileNotFoundError(
                f"韵律模型文件不存在（需 {MODEL_CANDIDATES} 之一）：{self.model_dir}")
        vocab_path = self.model_dir / "vocab.txt"
        if not vocab_path.exists():
            raise FileNotFoundError(f"韵律模型词表不存在：{vocab_path}")

        self.vocab: Dict[str, int] = {}
        with open(vocab_path, "r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                tok = line.rstrip("\n")
                if tok not in self.vocab:
                    self.vocab[tok] = i
        self.cls_id = self.vocab.get("[CLS]", 1)
        self.sep_id = self.vocab.get("[SEP]", 2)
        self.unk_id = self.vocab.get("[UNK]", len(self.vocab) - 1)

        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = max(1, int(threads))
        so.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(
            str(self.model_path), sess_options=so,
            providers=["CPUExecutionProvider"])
        self._input_names = [i.name for i in self.sess.get_inputs()]

    @staticmethod
    def _find_model(model_dir: Path) -> Optional[Path]:
        for name in MODEL_CANDIDATES:
            p = model_dir / name
            if p.exists():
                return p
        return None

    def _run(self, char_ids: List[int]) -> List[int]:
        """一次前向：返回每个字符位置（0..len-1）的标签（0~4）"""
        n = len(char_ids)
        if n == 0:
            return []
        ids = [self.cls_id] + char_ids + [self.sep_id]
        input_ids = np.asarray([ids], dtype=np.int64)
        tt = np.zeros_like(input_ids)
        feed = {"input_ids": input_ids, "token_type_ids": tt}
        if len(self._input_names) < 2:  # 兼容只接受 input_ids 的导出
            feed = {"input_ids": input_ids}
        out = self.sess.run(None, feed)[0]  # [1, T, 5]
        logits = np.asarray(out)[0, 1:1 + n]  # 去掉 [CLS] / [SEP]
        return [int(x) for x in logits.argmax(axis=-1)]

    def predict_boundaries(self, text: str) -> List[int]:
        """预测每个字符之后的韵律边界等级（与 text 等长；0=无，1~4=#1~#4）

        后处理（在模型逐字符标签之上）：
          - 原文自带的标点按强弱标 #3/#4（优先于模型，避免重复加标点）
          - 字符后紧跟已有标点时，忽略该字符的模型标签（交给标点）
          - ASCII 字母/数字字符之后的模型 #3/#4 忽略（不在英文/数字词内或词后插
            中文标点）；ASCII 字符后紧跟英文字母/数字时也忽略，避免把英文词切开
        """
        n = len(text)
        bounds = [0] * n
        if n == 0:
            return bounds

        # 1) 原文字符 -> 送模型的字符（只保留 [a-z0-9汉字]）
        keep: List[int] = []
        char_ids: List[int] = []
        for i, ch in enumerate(text):
            low = _is_keep_char(ch)
            if low is not None:
                keep.append(i)
                char_ids.append(self.vocab.get(low, self.unk_id))
        if not keep:
            return bounds

        # 2) 分段前向（超长文本按窗口切）
        labels: List[int] = []
        for s in range(0, len(char_ids), _MAX_CHARS_PER_CALL):
            labels.extend(self._run(char_ids[s:s + _MAX_CHARS_PER_CALL]))

        # 3) 标点规则优先：原文标点字符位置按强弱标级
        for i, ch in enumerate(text):
            if ch in _STRONG_PUNCT:
                bounds[i] = 4
            elif ch in _WEAK_PUNCT:
                bounds[i] = 3

        # 4) 模型标签映射回原文位置（带过滤）
        for k, pos in enumerate(keep):
            lv = labels[k]
            if lv <= 0:
                continue
            ch = text[pos]
            nxt = pos + 1
            while nxt < n and text[nxt].isspace():
                nxt += 1
            nxt_ch = text[nxt] if nxt < n else ""
            # 后面紧跟已有标点：交给标点规则（不重复加标点）
            if nxt_ch and nxt_ch in _ALL_PUNCT:
                continue
            # 中文韵律标点不落在英文/数字字符之后
            if ch.isascii() and ch.isalnum():
                continue
            # 不在英文/数字词的开始位置前插中文标点（如 "使用。iPhone"）
            if lv >= 3 and nxt_ch and nxt_ch.isascii() and nxt_ch.isalnum():
                continue
            if bounds[pos] < lv:
                bounds[pos] = lv
        return bounds
