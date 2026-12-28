"""g2pW 多音字消歧引擎（BERT 基座 ONNX 模型，纯 CPU 离线推理）

模型与推理流程来自 INTERSPEECH 2022 论文 g2pW（GitYCC/g2pW, Apache-2.0）：
  - 输入：一句话（繁体）+ 一个多音字在句中的下标，取以该字为中心的 32 字窗口
  - 输出：该多音字在上下文中的注音（转成带数字声调的拼音，如 hang2）及置信度

为减小依赖，这里不依赖 torch / transformers / g2pw 包，直接：
  - 用 onnxruntime 的 CPUExecutionProvider 跑 ONNX 模型
  - 用 vocab.txt 自行实现 BERT WordPiece 分词与「字 -> token」映射
  - 简繁转换用官方 g2pW 包内的逐字映射表（bert-base-chinese_s2t_dict.txt）
  - 注音转拼音用官方 bopomofo_to_pinyin_wo_tune_dict.json

模型目录需要包含：
  g2pw.int8.onnx（或 g2pw.onnx / g2pW.onnx）
  vocab.txt
  POLYPHONIC_CHARS.txt
  bopomofo_to_pinyin_wo_tune_dict.json
  bert-base-chinese_s2t_dict.txt
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# 32 字窗口（与论文 / 官方配置一致）
WINDOW_SIZE = 32
MAX_SEQ_LEN = 512
# 官方 TextDataset.POS_TAGS 未用（POS 头对推理不是必需）
_ASCII_ALNUM_RE = re.compile(r"^[a-zA-Z0-9]+$")


def _load_vocab(path: Path) -> Dict[str, int]:
    vocab: Dict[str, int] = {}
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            tok = line.rstrip("\n")
            if tok not in vocab:
                vocab[tok] = i
    return vocab


def _wordpiece(word: str, vocab: Dict[str, int], unk: str = "[UNK]") -> List[str]:
    """BERT WordPiece 贪心最长匹配（word 已小写）"""
    if word in vocab:
        return [word]
    sub_tokens: List[str] = []
    start = 0
    n = len(word)
    while start < n:
        end = n
        cur: Optional[str] = None
        while start < end:
            piece = word[start:end]
            if start > 0:
                piece = "##" + piece
            if piece in vocab:
                cur = piece
                break
            end -= 1
        if cur is None:
            return [unk]
        sub_tokens.append(cur)
        start = end
    return sub_tokens


def _wordize_and_map(text: str) -> Tuple[List[str], List[Optional[int]], List[Tuple[int, int]]]:
    """把文本切成「词」：连续英文/数字串为一个词，其他每个字符一个词，空格跳过"""
    words: List[str] = []
    text2word: List[Optional[int]] = []
    word2text: List[Tuple[int, int]] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == " ":
            j = i
            while j < n and text[j] == " ":
                j += 1
            text2word.extend([None] * (j - i))
            i = j
            continue
        if _ASCII_ALNUM_RE.match(ch):
            j = i
            while j < n and _ASCII_ALNUM_RE.match(text[j]):
                j += 1
            word2text.append((i, j))
            text2word.extend([len(words)] * (j - i))
            words.append(text[i:j])
            i = j
            continue
        word2text.append((i, i + 1))
        text2word.append(len(words))
        words.append(ch)
        i += 1
    return words, text2word, word2text


def tokenize_and_map(text: str, vocab: Dict[str, int]
                     ) -> Tuple[List[str], List[Optional[int]], List[Tuple[int, int]]]:
    """复刻 g2pw.utils.tokenize_and_map：返回 (tokens, text2token, token2text)"""
    words, text2word, word2text = _wordize_and_map(text)
    tokens: List[str] = []
    token2text: List[Tuple[int, int]] = []
    for word, (ws, we) in zip(words, word2text):
        if word.isascii():
            pieces = _wordpiece(word.lower(), vocab)
        else:
            pieces = [word if word in vocab else "[UNK]"]
        if pieces == ["[UNK]"]:
            token2text.append((ws, we))
            tokens.append("[UNK]")
        else:
            cur = ws
            for t in pieces:
                length = len(t[2:]) if t.startswith("##") else len(t)
                token2text.append((cur, cur + length))
                cur += length
                tokens.append(t)
    text2token: List[Optional[int]] = list(text2word)
    for ti, (ts, te) in enumerate(token2text):
        for pos in range(ts, min(te, len(text2token))):
            text2token[pos] = ti
    return tokens, text2token, token2text


def _truncate_to_max_len(text: str, query_id: int,
                         tokens: List[str], text2token: List[Optional[int]],
                         token2text: List[Tuple[int, int]],
                         max_len: int = MAX_SEQ_LEN):
    """超过模型最大长度时按官方逻辑截断（以 query 为中心保留 510 个 token）"""
    truncate_len = max_len - 2
    if len(tokens) <= truncate_len:
        return text, query_id, tokens, text2token, token2text
    token_position = text2token[query_id]
    if token_position is None:
        token_position = 0
    token_start = token_position - truncate_len // 2
    token_end = token_start + truncate_len
    if token_start < 0:
        token_end -= token_start
        token_start = 0
    elif token_end > len(tokens):
        token_start -= token_end - len(tokens)
        token_end = len(tokens)
    token_start = max(0, token_start)
    start = token2text[token_start][0]
    end = token2text[token_end - 1][1]
    return (
        text[start:end],
        query_id - start,
        tokens[token_start:token_end],
        [i - token_start if i is not None else None for i in text2token[start:end]],
        [(s - start, e - start) for s, e in token2text[token_start:token_end]],
    )


class G2PWEngine:
    """g2pW ONNX 推理封装（线程不安全；请在单一后台线程中使用）"""

    def __init__(self, model_dir: str | Path, threads: int = 4):
        import onnxruntime as ort

        self.model_dir = Path(model_dir)
        if not self.model_dir.exists():
            raise FileNotFoundError(f"多音字模型目录不存在：{self.model_dir}")

        onnx_path = None
        for name in ("g2pw.int8.onnx", "g2pw.onnx", "g2pW.onnx"):
            p = self.model_dir / name
            if p.exists():
                onnx_path = p
                break
        if onnx_path is None:
            raise FileNotFoundError(
                f"未找到 g2pW ONNX 模型（g2pw.int8.onnx / g2pw.onnx / g2pW.onnx）：{self.model_dir}")

        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        so.intra_op_num_threads = max(1, int(threads))
        # int8 量化模型在 DirectML EP 上会崩，固定 CPU（BERT 很小，CPU 已足够快）
        self.session = ort.InferenceSession(
            str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])

        self.vocab = _load_vocab(self.model_dir / "vocab.txt")

        poly_path = self.model_dir / "POLYPHONIC_CHARS.txt"
        rows: List[Tuple[str, str]] = []
        with open(poly_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split("\t")
                if len(parts) >= 2:
                    rows.append((parts[0], parts[1]))
        self.labels: List[str] = sorted({ph for _, ph in rows})
        self.char2phonemes: Dict[str, List[int]] = {}
        for ch, ph in rows:
            self.char2phonemes.setdefault(ch, []).append(self.labels.index(ph))
        self.chars: List[str] = sorted(self.char2phonemes.keys())
        self.char2id: Dict[str, int] = {c: i for i, c in enumerate(self.chars)}
        self.poly_chars: set = set(self.chars)

        with open(self.model_dir / "bopomofo_to_pinyin_wo_tune_dict.json",
                  "r", encoding="utf-8") as f:
            self.bopo2py: Dict[str, str] = json.load(f)

        self.s2t: Dict[str, str] = {}
        s2t_path = self.model_dir / "bert-base-chinese_s2t_dict.txt"
        if s2t_path.exists():
            with open(s2t_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.rstrip("\n")
                    if "\t" not in line:
                        continue
                    s_ch, t_ch = line.split("\t", 1)
                    self.s2t[s_ch] = t_ch

    # ---------- 文本预处理 ----------

    def to_traditional(self, text: str) -> str:
        return "".join(self.s2t.get(ch, ch) for ch in text)

    # ---------- 推理 ----------

    def predict(self, context: str, positions: Sequence[int],
                batch_size: int = 32) -> List[Tuple[Optional[str], float]]:
        """对 context 中 positions 位置的字符做读音消歧。

        返回与 positions 等长的列表 [(拼音(带调数字) 或 None, 置信度), ...]，
        非多音字/无法判断时返回 (None, 0.0)。
        """
        if not positions:
            return []
        text = self.to_traditional(context).lower()
        n = len(text)
        items: List[Tuple[int, Optional[str], float]] = []  # (pos, pinyin, conf)

        # 收集需要推理的样本（只处理多音字，位置必须在文本内）
        samples = []  # dict per sample
        query_slots = []
        for slot, raw_pos in enumerate(positions):
            items.append((raw_pos, None, 0.0))
            if raw_pos is None or raw_pos < 0 or raw_pos >= n:
                continue
            q_char = text[raw_pos]
            if q_char not in self.poly_chars:
                continue
            start = max(0, raw_pos - WINDOW_SIZE // 2)
            end = min(n, raw_pos + WINDOW_SIZE // 2)
            win = text[start:end]
            qid = raw_pos - start
            tokens, text2token, token2text = tokenize_and_map(win, self.vocab)
            win, qid, tokens, text2token, token2text = _truncate_to_max_len(
                win, qid, tokens, text2token, token2text)
            q_char = win[qid]
            processed = ["[CLS]"] + tokens + ["[SEP]"]
            ids = [self.vocab.get(t, self.vocab.get("[UNK]", 0)) for t in processed]
            allowed = set(self.char2phonemes[q_char])
            phoneme_mask = [1.0 if i in allowed else 0.0 for i in range(len(self.labels))]
            pos_id = (text2token[qid] or 0) + 1
            samples.append({
                "input_ids": ids,
                "attention_mask": [1] * len(ids),
                "phoneme_mask": phoneme_mask,
                "char_id": self.char2id[q_char],
                "position_id": pos_id,
            })
            query_slots.append(slot)

        if not samples:
            return [(p, c) for _, p, c in items]

        labels = self.labels
        for b0 in range(0, len(samples), max(1, batch_size)):
            chunk = samples[b0:b0 + batch_size]
            max_len = max(len(s["input_ids"]) for s in chunk)
            bs = len(chunk)
            input_ids = np.zeros((bs, max_len), dtype=np.int64)
            token_type_ids = np.zeros((bs, max_len), dtype=np.int64)
            attention_mask = np.zeros((bs, max_len), dtype=np.int64)
            phoneme_mask = np.zeros((bs, len(labels)), dtype=np.float32)
            char_ids = np.zeros((bs,), dtype=np.int64)
            position_ids = np.zeros((bs,), dtype=np.int64)
            for r, s in enumerate(chunk):
                L = len(s["input_ids"])
                input_ids[r, :L] = s["input_ids"]
                attention_mask[r, :L] = 1
                phoneme_mask[r] = s["phoneme_mask"]
                char_ids[r] = s["char_id"]
                position_ids[r] = s["position_id"]
            probs = self.session.run(
                [],
                {
                    "input_ids": input_ids,
                    "token_type_ids": token_type_ids,
                    "attention_mask": attention_mask,
                    "phoneme_mask": phoneme_mask,
                    "char_ids": char_ids,
                    "position_ids": position_ids,
                },
            )[0]
            for r in range(bs):
                row = probs[r]
                idx = int(np.argmax(row))
                conf = float(row[idx])
                bopo = labels[idx]
                py = self._bopo_to_pinyin(bopo)
                slot = query_slots[b0 + r]
                raw_pos = items[slot][0]
                items[slot] = (raw_pos, py, conf)
        return [(p, c) for _, p, c in items]

    def _bopo_to_pinyin(self, bopo: str) -> Optional[str]:
        if not bopo or bopo[-1] not in "12345":
            return None
        comp = self.bopo2py.get(bopo[:-1])
        if not comp:
            return None
        return comp + bopo[-1]
