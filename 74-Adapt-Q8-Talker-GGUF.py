"""
74-Adapt-Q8-Talker-GGUF.py - 原地适配社区 Q8_0 Qwen3-TTS GGUF 到本引擎格式

背景：
  下载的 qwen3_tts_talker.q8_0.gguf 实际上包含完整 1.7B base 模型
  （talker.* / code_pred.* / spk_enc.* 共 480 个张量），元数据为
  general.architecture="qwen3-tts"，general.file_type="Q8_0"(字符串)，
  而本项目定制 llama.dll 只认 qwen3vl + blk.*/token_embd/output 命名。

本脚本只重写 GGUF 文件头（KV + tensor info，约 6MB），
  - 保留 talker.* 对应的 311 个张量的数据绝对位置不变
  - 丢弃 code_pred.* / spk_enc.* / text_embd / text_proj 的索引（数据原样留在文件里）
  - 调整每个保留张量的相对 offset，使绝对文件偏移完全不变
  - 2GB 权重数据一字不动，无大文件拷贝

用法：
    .venv/Scripts/python 74-Adapt-Q8-Talker-GGUF.py [--path model-base/qwen3_tts_talker.q8_0.gguf]
"""
from __future__ import annotations

import argparse
import shutil
import struct
from pathlib import Path

import gguf

ROOT = Path(__file__).resolve().parent
ALIGNMENT = 32
SCALAR_FMT = {
    0: ("B", 1), 1: ("b", 1), 2: ("H", 2), 3: ("h", 2),
    4: ("I", 4), 5: ("i", 4), 6: ("f", 4), 7: ("?", 1),
    10: ("Q", 8), 11: ("q", 8), 12: ("d", 8),
}
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9


def _str(raw: bytes, off: int):
    n = struct.unpack_from("<Q", raw, off)[0]
    return raw[off + 8: off + 8 + n].decode("utf-8"), off + 8 + n


def _pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _parse_kv(raw: bytes, off: int, count: int):
    """返回 (entries, end_off)，entry = (key, vtype, value_bytes)"""
    out = []
    for _ in range(count):
        key, off = _str(raw, off)
        vtype = struct.unpack_from("<I", raw, off)[0]
        vstart = off + 4
        vlen, val = _value_bytes(raw, vstart, vtype)
        out.append((key, vtype, val))
        off = vstart + vlen
    return out, off


def _value_bytes(raw: bytes, off: int, vtype: int):
    """返回 (value_encoded_len, value_raw_bytes)"""
    start = off
    if vtype == GGUF_TYPE_STRING:
        n = struct.unpack_from("<Q", raw, off)[0]
        off = off + 8 + n
    elif vtype == GGUF_TYPE_ARRAY:
        etype = struct.unpack_from("<I", raw, off)[0]
        off += 4
        n = struct.unpack_from("<Q", raw, off)[0]
        off += 8
        for _ in range(n):
            if etype == GGUF_TYPE_STRING:
                slen = struct.unpack_from("<Q", raw, off)[0]
                off += 8 + slen
            else:
                off += SCALAR_FMT[etype][1]
    else:
        off += SCALAR_FMT[vtype][1]
    return off - start, raw[start:off]


def _pack_kv(key: str, vtype: int, val: bytes) -> bytes:
    return _pack_str(key) + struct.pack("<I", vtype) + val


def _parse_tensor_infos(raw: bytes, off: int, count: int):
    """返回 (infos, end_off)，info = dict(name, n_dims, dims_bytes, dtype, offset)"""
    out = []
    for _ in range(count):
        name, off = _str(raw, off)
        n_dims = struct.unpack_from("<I", raw, off)[0]
        off += 4
        dims_bytes = raw[off: off + 8 * n_dims]
        off += 8 * n_dims
        dtype = struct.unpack_from("<I", raw, off)[0]
        off += 4
        offset = struct.unpack_from("<Q", raw, off)[0]
        off += 8
        out.append(dict(name=name, n_dims=n_dims, dims_bytes=dims_bytes,
                        dtype=dtype, offset=offset))
    return out, off


def _pack_tensor_info(info: dict) -> bytes:
    return (_pack_str(info["name"])
            + struct.pack("<I", info["n_dims"])
            + info["dims_bytes"]
            + struct.pack("<I", info["dtype"])
            + struct.pack("<Q", info["offset"]))


def _tensor_map(name: str) -> str | None:
    """社区 Q8_0 talker 张量名 -> 本项目 qwen3vl 格式张量名"""
    if name == "talker.codec_embd.weight":
        return "token_embd.weight"
    if name == "talker.codec_head.weight":
        return "output.weight"
    if name == "talker.output_norm.weight":
        return "output_norm.weight"
    if name.startswith("talker.blk."):
        return name[len("talker."):]
    return None


def adapt(path: Path, ref_q5k: Path, dry_run: bool = False) -> None:
    reader = gguf.GGUFReader(str(path))
    old_tensors = reader.tensors
    old_data_offset = int(reader.data_offset)
    old_kv_count = int(reader.fields["GGUF.kv_count"].parts[-1][0])
    old_tensor_count = int(reader.fields["GGUF.tensor_count"].parts[-1][0])
    raw_header = path.open("rb").read(old_data_offset)
    assert len(raw_header) == old_data_offset

    kv_entries, kv_end = _parse_kv(raw_header, 24, old_kv_count)
    _, ti_end = _parse_tensor_infos(raw_header, kv_end, old_tensor_count)
    assert ti_end <= old_data_offset

    # 读取参考 Q5_K 的 qwen3vl.* 元数据（确保定制 llama.dll 识别架构）
    ref = gguf.GGUFReader(str(ref_q5k))
    ref_kv = []
    for key, field in ref.fields.items():
        if key.startswith("qwen3vl.") or key.startswith("tokenizer."):
            vtype = field.types[0].value
            val = b"".join(bytes(p) for p in field.parts[3:])
            ref_kv.append((key, vtype, val))

    new_kv = []
    for key, vtype, val in kv_entries:
        if key == "general.architecture":
            new_kv.append((key, GGUF_TYPE_STRING,
                           struct.pack("<Q", 7) + b"qwen3vl"))
        elif key in ("general.file_type", "general.File_type"):
            # 字符串 "Q8_0" 非法，改为 u32=7 (MOSTLY_Q8_0)
            new_kv.append(("general.file_type", 4, struct.pack("<I", 7)))
        elif key.startswith("qwen3-tts.") or key.startswith("tokenizer."):
            continue  # 原模型专用键 + 151676 文本词表（本引擎只需 3072 音频码本词表）
        else:
            new_kv.append((key, vtype, val))
    existing = {k for k, _, _ in new_kv}
    for key, vtype, val in ref_kv:
        if key not in existing:
            new_kv.append((key, vtype, val))
            existing.add(key)
    new_kv.append(("general.alignment", 4, struct.pack("<I", ALIGNMENT)))

    infos, _ = _parse_tensor_infos(raw_header, kv_end, old_tensor_count)
    new_infos = []
    for info in infos:
        mapped = _tensor_map(info["name"])
        if mapped is not None:
            info = dict(info, name=mapped)
            new_infos.append(info)

    # llama.cpp 要求第一个张量相对偏移为 0 且张量数据连续。
    # 社区 Q8_0 中 talker.* 数据连续排在 spk_enc/code_pred 之后，
    # 因此把文件头用合法填充 KV 补到 talker 数据起点：
    #   - talker 权重绝对位置完全不变（一字不动）
    #   - 仅覆盖本引擎用不到的 spk_enc/code_pred 数据区
    #   - 文件大小不变，无 2GB 拷贝
    first_abs = old_data_offset + min(i["offset"] for i in new_infos)
    if first_abs % ALIGNMENT:
        raise RuntimeError(f"talker 数据起点未对齐: {first_abs}")
    new_data_offset = first_abs
    delta = old_data_offset - new_data_offset
    for info in new_infos:
        info["offset"] += delta
    assert min(i["offset"] for i in new_infos) == 0

    new_ti_bytes = b"".join(_pack_tensor_info(i) for i in new_infos)
    base = 24 + len(b"".join(_pack_kv(k, t, v) for k, t, v in new_kv)) + len(new_ti_bytes)
    gap = new_data_offset - base
    if gap < 32:
        raise RuntimeError(f"填充空间不足 ({gap} bytes)，无法原地适配")
    pad_key = "_compat_pad"
    pad_entry = _pack_kv(pad_key, GGUF_TYPE_STRING, struct.pack("<Q", 0) + b"")
    pad_value_len = gap - len(pad_entry)
    if pad_value_len < 0:
        raise RuntimeError("填充 KV 过长")
    new_kv.append((pad_key, GGUF_TYPE_STRING,
                   struct.pack("<Q", pad_value_len) + b"\0" * pad_value_len))

    new_kv_bytes = b"".join(_pack_kv(k, t, v) for k, t, v in new_kv)
    new_header_end = 24 + len(new_kv_bytes) + len(new_ti_bytes)
    assert new_header_end == new_data_offset, (new_header_end, new_data_offset)
    assert (new_header_end % ALIGNMENT) == 0

    new_header = (struct.pack("<4sIQQ", b"GGUF", 3, len(new_infos), len(new_kv))
                  + new_kv_bytes + new_ti_bytes)
    assert len(new_header) == new_data_offset

    print(f"原 header: {old_data_offset} bytes, tensors={old_tensor_count}, kv={old_kv_count}")
    print(f"新 header: {new_header_end} bytes (padding 到 {old_data_offset}), "
          f"tensors={len(new_infos)}, kv={len(new_kv)}, offset_delta={delta}")
    if dry_run:
        return

    backup = path.with_name(path.name + ".header.bak")
    if not backup.exists() or backup.stat().st_size > old_data_offset + 1024:
        with path.open("rb") as src, backup.open("wb") as dst:
            dst.write(src.read(old_data_offset))  # 只备份文件头，不碰 2GB 权重
        print(f"已备份原文件头: {backup.name} ({old_data_offset} bytes)")
    with path.open("r+b") as f:
        f.write(new_header)
    print(f"✅ 已原地适配 {path.name}，权重数据未改动")

    # 校验
    r2 = gguf.GGUFReader(str(path))
    old_abs = {t.name: int(t.data_offset) for t in old_tensors}
    err = 0
    mapped_from = {_tensor_map(i["name"]): i["name"] for i in infos}
    for t in r2.tensors:
        orig_name = mapped_from.get(t.name)
        if orig_name is None or old_abs.get(orig_name) != int(t.data_offset):
            err += 1
    print(f"校验：{len(r2.tensors)} 个张量，绝对偏移异常 {err} 个")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", default="model-base/qwen3_tts_talker.q8_0.gguf")
    ap.add_argument("--ref", default="model-base/qwen3_tts_talker.q5_k.gguf")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    adapt(ROOT / args.path, ROOT / args.ref, args.dry_run)


if __name__ == "__main__":
    main()
