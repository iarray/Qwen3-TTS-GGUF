"""SpanPSP 韵律树预测引擎（纯 onnxruntime CPU，无 torch/transformers 依赖）。

权重来源：thuhcsi/SpanPSP（ICASSP 2022）的 pretrained_SpanPSP_Databaker.pt，
已从原始 PyTorch 复刻导出为 ONNX。模型结构：bert-base-chinese + 投影 +
8 层 PartitionedTransformer + span 打分头，再用 CKY 解码韵律树，
最后把树中每个 span 的标签（#1~#4 及复合标签）折算成逐字符边界等级。
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

MAX_CHARS = 480  # timing_table 为 512，预留 [CLS]/[SEP] 与余量

# label_vocab: {"":0, "#1":1, "#2":2, "#2::#1":3, "#3":4, "#3::#2":5,
#               "#3::#2::#1":6, "S":7}；复合标签取其中最高韵律级别
_LABEL_LEVEL = (0, 1, 2, 2, 3, 3, 3, 0)
_ASCII_ALNUM = re.compile(r"[A-Za-z0-9]")
# 连续 ASCII 字母/数字串（含 Wi-Fi、don't、iPhone 15 等内部连接符）
_EN_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:['\-][A-Za-z0-9]+)*")
# SpanPSP 把边界标在标点之前（如「涨了#3，」），与 ERNIE/规则版（「涨了，#3」）相反
_PUNCT = set("，。；：、！？…“”‘’\"'（）()《》〈〉【】[]—-–~～·「」『』,.!?;:")


def _load_vocab(path: Path) -> Dict[str, int]:
    return {w.rstrip("\r\n"): i for i, w in enumerate(
        open(path, encoding="utf-8"))}


def _wordpiece(word: str, vocab: Dict[str, int], unk: str = "[UNK]") -> List[str]:
    if word in vocab:
        return [word]
    out: List[str] = []
    start = 0
    n = len(word)
    while start < n:
        end = n
        cur = None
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
        out.append(cur)
        start = end
    return out


def _basic_tokens(s: str) -> List[Tuple[str, int, int]]:
    """复刻 BERT BasicTokenizer 的切分与字符偏移（小写、CJK 逐字、ASCII 连续串成词）"""
    toks: List[Tuple[str, int, int]] = []
    i = 0
    n = len(s)
    while i < n:
        ch = s[i]
        if _ASCII_ALNUM.match(ch):
            j = i + 1
            while j < n and _ASCII_ALNUM.match(s[j]):
                j += 1
            toks.append((s[i:j].lower(), i, j))
            i = j
        else:
            toks.append((ch, i, i + 1))
            i += 1
    return toks


def _tokenize_with_offsets(s: str, vocab: Dict[str, int]
                           ) -> Tuple[List[int], List[Tuple[int, int]]]:
    """返回 (subword_ids, 每个 subword 在 s 中的字符偏移)"""
    ids: List[int] = []
    offsets: List[Tuple[int, int]] = []
    for word, ws, we in _basic_tokens(s):
        pieces = _wordpiece(word, vocab)
        if pieces == ["[UNK]"]:
            ids.append(vocab["[UNK]"])
            offsets.append((ws, we))
            continue
        cur = ws
        for piece in pieces:
            raw = piece[2:] if piece.startswith("##") else piece
            length = len(raw)
            ids.append(vocab[piece])
            offsets.append((cur, min(cur + length, we)))
            cur += length
    return ids, offsets


def _encode(text: str, vocab: Dict[str, int]):
    """复刻官方 Retokenizer(retain_start_stop=True) + retokenize 的 words_from_tokens"""
    # 去掉空白，保留每个有效字符在原 text 中的下标
    clean_chars: List[str] = []
    orig_pos: List[int] = []
    for i, ch in enumerate(text):
        if ch.isspace():
            continue
        clean_chars.append(ch)
        orig_pos.append(i)
    s = "".join(clean_chars)
    n = len(s)
    if n == 0:
        return None
    sub_ids, offsets = _tokenize_with_offsets(s, vocab)
    # 官方 retokenize：每个 word 对应 token_end <= word_end 的最后一个 token
    words_from_tokens = [-100] * n
    ti = 0
    token_start, token_end = offsets[ti]
    for wi in range(n):
        ws, we = wi, wi + 1
        while token_end <= ws:
            ti += 1
            token_start, token_end = offsets[ti]
        if token_end > we:
            words_from_tokens[wi] = ti
        while token_end <= we:
            words_from_tokens[wi] = ti
            if wi == n - 1:
                break
            ti += 1
            token_start, token_end = offsets[ti]
    input_ids = [101] + sub_ids + [102]
    wft = [0] + [x + 1 for x in words_from_tokens] + [len(input_ids) - 1]
    return {
        "input_ids": np.asarray([input_ids], dtype=np.int64),
        "token_type_ids": np.zeros((1, len(input_ids)), dtype=np.int64),
        "bert_mask": np.zeros((1, len(input_ids)), dtype=np.float32),
        "words_from_tokens": np.asarray([wft], dtype=np.int64),
        "valid_mask": np.zeros((1, n + 2), dtype=np.float32),
        "valid_float": np.ones((1, n + 2), dtype=np.float32),
        "clean": s,
        "orig_pos": orig_pos,
    }


def _cky_chart(scores: np.ndarray, force_root: bool = True) -> np.ndarray:
    """最大生成树 CKY 解码，输出 chart[i, j] = 闭区间 [i, j] 的标签索引"""
    n = scores.shape[0]
    s = scores - scores[:, :, 0:1]
    if force_root and n > 0:
        s[0, n - 1, 0] = -1e9
    total = np.zeros((n, n), dtype=np.float64)
    chart = np.zeros((n, n), dtype=np.int32)
    for length in range(1, n + 1):
        for i in range(0, n - length + 1):
            j = i + length - 1
            ls = s[i, j]
            if length == n and force_root:
                best_l = 1 + int(np.argmax(ls[1:]))
            else:
                best_l = int(np.argmax(ls))
            label_score = float(ls[best_l])
            if length == 1:
                total[i, j] = label_score
                chart[i, j] = best_l
            else:
                best_split = i
                best_comb = -1e30
                for k in range(i, j):
                    comb = total[i, k] + total[k + 1, j]
                    if comb > best_comb:
                        best_comb = comb
                        best_split = k
                total[i, j] = label_score + best_comb
                chart[i, j] = best_l
    return chart


def _chart_to_boundaries(chart: np.ndarray) -> List[int]:
    """每个字符之后的边界等级（取覆盖该右端点所有 span 标签中的最高级）"""
    n = chart.shape[0]
    out = [0] * n
    for j in range(n):
        lv = 0
        for i in range(j + 1):
            lab = int(chart[i, j])
            if lab == 7:  # 'S' 根节点，不是韵律边界
                continue
            l = _LABEL_LEVEL[lab] if 0 <= lab < len(_LABEL_LEVEL) else 0
            if l > lv:
                lv = l
        out[j] = lv
    return out


class SpanPSPEngine:
    """SpanPSP ONNX 推理器：predict_boundaries(text) -> 逐字符 0~4 边界等级"""

    def __init__(self, model_dir: str, threads: int = 4):
        import onnxruntime as ort
        model_dir = Path(model_dir)
        candidates = ("spanpsp.int8.onnx", "spanpsp.onnx", "spanpsp.fp32.onnx")
        path = next((model_dir / f for f in candidates if (model_dir / f).exists()), None)
        vocab_path = model_dir / "spanpsp_vocab.txt"
        if path is None or not vocab_path.exists():
            raise FileNotFoundError(
                f"SpanPSP 模型不完整：需要 {candidates[0]} 与 spanpsp_vocab.txt（{model_dir}）")
        self.model_path = str(path)
        self.vocab = _load_vocab(vocab_path)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(
            self.model_path, sess_options=opts, providers=["CPUExecutionProvider"])
        self._input_names = [x.name for x in self.sess.get_inputs()]

    def predict_boundaries(self, text: str) -> List[int]:
        if not text:
            return []
        enc = _encode(text, self.vocab)
        if enc is None:
            return [0] * len(text)
        scores = self.sess.run(
            ["span_scores"],
            {name: enc[name] for name in self._input_names})[0][0]
        n = len(enc["clean"])
        chart = _cky_chart(scores[:n, :n])
        bounds = _chart_to_boundaries(chart)
        out = [0] * len(text)
        for k, level in enumerate(bounds):
            out[enc["orig_pos"][k]] = level
        # SpanPSP 在中文语料上训练：_encode 把整个英文词映射到同一个 WordPiece
        # token，CKY 会给词内子 span 打高分，导致「Hello, world」被误判成
        # 「H[#3]e[#3]l[#1]l[#1]o,[#3]」，送 TTS 变成「H，e，llo, world」。
        # 连续 ASCII 字母/数字串内部（词尾之后除外）一律不产生韵律边界。
        for m in _EN_WORD_RE.finditer(text):
            for k in range(m.start(), m.end() - 1):
                out[k] = 0
        # 把标点前的边界落到标点字符本身（原文标点已承担停顿，不重复插标点；
        # 若配置了「分段合成」，仍可在标点后正确切段）。
        shifted = [0] * len(text)
        for i, lv in enumerate(out):
            if lv <= 0:
                continue
            k = i + 1
            if k < len(text) and text[k] in _PUNCT:
                shifted[k] = max(shifted[k], lv)
            else:
                shifted[i] = max(shifted[i], lv)
        return shifted
