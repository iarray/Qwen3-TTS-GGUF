"""wav 队列播放器：边配音边播放（移植自 AudioListQueuePlayer.cs / NativeWavQueuePlayer）"""
from __future__ import annotations

import queue
import threading
import time
from pathlib import Path
from typing import Optional


class WavQueuePlayer:
    """后台线程顺序播放 wav 文件队列；支持暂停/恢复/清空"""

    def __init__(self):
        self._q: "queue.Queue[Optional[str]]" = queue.Queue()
        # _paused 语义：set = 允许播放（未暂停）；clear = 暂停。
        # 初始必须 set，否则 worker 的 wait() 会一直阻塞导致无声。
        self._paused = threading.Event()
        self._paused.set()
        self._stopped = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._current: Optional[str] = None

    def _worker(self) -> None:
        try:
            import sounddevice as sd
            import soundfile as sf
        except ImportError:
            return
        while not self._stopped.is_set():
            try:
                item = self._q.get(timeout=0.2)
            except queue.Empty:
                continue
            if item is None:  # 清空信号
                continue
            self._paused.wait()
            if self._stopped.is_set():
                continue
            self._current = item
            try:
                data, sr = sf.read(item, dtype="float32")
                # sounddevice 0.5.x 的 OutputStream 没有 get_position()；
                # 用 blocking=True 让 play() 阻塞到播放结束（内部走 wait()）。
                # 注意：stop()/dispose() 时无法中断 blocking 播放，但队列停止场景
                # 下最多等完当前片段，符合"边生成边播"的预期。
                sd.play(data, samplerate=sr, blocking=True)
            except Exception:
                pass
            finally:
                self._current = None

    def start(self) -> None:
        if self._thread is None or not self._thread.is_alive():
            self._stopped.clear()
            self._thread = threading.Thread(target=self._worker, daemon=True)
            self._thread.start()

    def add_audio(self, path: str) -> None:
        self.start()
        self._q.put(str(path))

    def pause(self) -> None:
        self._paused.clear()   # 暂停：阻塞 worker

    def resume(self) -> None:
        self._paused.set()     # 恢复：放行 worker

    def clear_queue(self) -> None:
        # 排空队列
        while not self._q.empty():
            try:
                self._q.get_nowait()
            except queue.Empty:
                break

    def stop(self) -> None:
        self._stopped.set()
        self._paused.set()   # 放行可能阻塞在 wait() 的 worker，让它检查 _stopped 退出
        self.clear_queue()

    def dispose(self) -> None:
        self.stop()
        if self._thread is not None:
            self._thread.join(timeout=1.0)