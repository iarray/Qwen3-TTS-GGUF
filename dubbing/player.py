"""wav 队列播放器：边配音边播放（移植自 AudioListQueuePlayer.cs / NativeWavQueuePlayer）"""
from __future__ import annotations

import queue
import threading
from typing import Optional


class WavQueuePlayer:
    """后台线程顺序播放 wav 文件队列；支持启用/关闭、清空队列、立即停止当前播放。"""

    def __init__(self):
        self._q: "queue.Queue[Optional[str]]" = queue.Queue()
        # _enabled 语义：set = 允许播放；clear = 不播放（自动播放开关关闭）。
        self._enabled = threading.Event()
        self._enabled.set()
        self._shutdown = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._current: Optional[str] = None

    def _worker(self) -> None:
        try:
            import sounddevice as sd
            import soundfile as sf
        except ImportError:
            return
        while not self._shutdown.is_set():
            try:
                item = self._q.get(timeout=0.2)
            except queue.Empty:
                continue
            if item is None or not self._enabled.is_set():
                continue
            self._current = item
            try:
                data, sr = sf.read(item, dtype="float32")
                if not self._enabled.is_set():
                    continue
                # sounddevice 0.5.x 的 OutputStream 没有 get_position()；
                # blocking=True 会阻塞到播放结束（内部走 wait()），sd.stop() 可中断。
                sd.play(data, samplerate=sr, blocking=True)
            except Exception:
                pass
            finally:
                self._current = None

    def start(self) -> None:
        if self._thread is None or not self._thread.is_alive():
            self._shutdown.clear()
            self._thread = threading.Thread(target=self._worker, daemon=True)
            self._thread.start()

    def set_enabled(self, enabled: bool) -> None:
        """自动播放开关：关闭时立即停止当前播放并丢弃队列。"""
        if enabled:
            self._enabled.set()
        else:
            self._enabled.clear()
            self.stop_playback()

    def add_audio(self, path: str) -> None:
        if not self._enabled.is_set():
            return
        self.start()
        self._q.put(str(path))

    def pause(self) -> None:
        self.set_enabled(False)

    def resume(self) -> None:
        self._enabled.set()

    def clear_queue(self) -> None:
        while not self._q.empty():
            try:
                self._q.get_nowait()
            except queue.Empty:
                break

    def stop_playback(self) -> None:
        """立即停止当前正在播放的音频并清空队列（可重复调用）。"""
        self.clear_queue()
        try:
            import sounddevice as sd
            sd.stop()
        except Exception:
            pass

    def stop(self) -> None:
        self._shutdown.set()
        self._enabled.set()  # 放行阻塞中的 worker，让它检查 _shutdown 后退出
        self.stop_playback()

    def dispose(self) -> None:
        self.stop()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
