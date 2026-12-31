"""wav 播放队列：配音完成的音频逐条入队，前一条真正播完才切下一条。

关键实现：不使用 sounddevice.play()（全局单例流，任何外部 sd.play()/sd.stop()
都会把当前播放掐断），而是为每条音频自建 OutputStream，按帧写完后由
finished_callback 通知本条播放结束，再取队列中的下一条。

结尾必须用 CallbackStop（paComplete）而不是 CallbackAbort（paAbort）：
paAbort 在写完最后一个回调缓冲区后立即中止流，设备缓冲区里尚未播放的
尾部（本机 MME 默认 latency≈0.18s）会被直接丢弃，听感上就是每条音频
被「强制切断」；paComplete 会把已提交给设备的缓冲全部播完才触发
finished_callback。配合首尾几毫秒淡入淡出，避免重开流时的爆音。
"""
from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass
from typing import Callable, Optional


@dataclass
class PlayItem:
    path: str
    index: Optional[int] = None
    duration_hint: float = 0.0
    title: str = ""            # 自定义显示名（为空时退回 #index / 文件名）
    manual: bool = False       # True = 手动点播（不受自动播放开关影响）

    @property
    def label(self) -> str:
        if self.title:
            return self.title
        return f"#{self.index}" if self.index is not None else self.path.rsplit("\\", 1)[-1]


class WavQueuePlayer:
    """后台单线程 FIFO 播放队列；逐条等待播放真正结束后才播放下一条。"""

    def __init__(self, on_log: Optional[Callable[[str], None]] = None):
        self._q: "queue.Queue[Optional[PlayItem]]" = queue.Queue()
        # _enabled：set = 允许播放；clear = 自动播放关闭（停止并丢弃队列）
        self._enabled = threading.Event()
        self._enabled.set()
        self._shutdown = threading.Event()
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._stream = None
        self._stop_ev: Optional[threading.Event] = None
        self._current: Optional[PlayItem] = None
        self._played = 0
        self._on_log = on_log

    # ---------- 状态 ----------

    def queue_status(self) -> tuple:
        """返回 (当前播放标签或空串, 待播条数, 已完成条数)"""
        with self._lock:
            cur = self._current.label if self._current is not None else ""
            n = self._q.qsize()
            done = self._played
        return cur, n, done

    def _log(self, msg: str) -> None:
        cb = self._on_log
        if cb is None:
            return
        try:
            cb(msg)
        except Exception:
            pass

    # ---------- 播放核心 ----------

    def _play_one(self, item: PlayItem) -> None:
        """播放单条音频，阻塞直到该条真正播完（或显式停止）"""
        import numpy as np
        import sounddevice as sd
        import soundfile as sf

        data, sr = sf.read(item.path, dtype="float32", always_2d=True)
        if data.size == 0 or sr <= 0:
            self._log(f"[播放队列] {item.label} 音频为空，跳过。")
            return
        data = data.copy(order="C")
        total_frames = len(data)
        channels = data.shape[1]
        expected = total_frames / sr
        # 首尾极短淡入淡出，消除每条重开输出流时的咔哒声；不超过音频自身长度
        fade = min(int(sr * 0.008), max(1, total_frames // 8))
        if fade > 1:
            ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)[:, None]
            data[:fade] *= ramp
            data[-fade:] *= ramp[::-1]
        done = threading.Event()
        stop_ev = threading.Event()
        written = [0]

        def _callback(outdata, frames, time_info, status):
            n = min(frames, total_frames - written[0])
            if n > 0:
                outdata[:n] = data[written[0]:written[0] + n]
                written[0] += n
            if n < frames:
                outdata[n:] = 0
                # CallbackStop (paComplete)：播完已提交的缓冲后结束，
                # 不用 CallbackAbort，否则设备缓冲尾部会被强行丢掉。
                raise sd.CallbackStop

        stream = sd.OutputStream(
            samplerate=sr, channels=channels, dtype="float32",
            callback=_callback, finished_callback=done.set,
        )
        with self._lock:
            self._stream = stream
            self._stop_ev = stop_ev
        try:
            stream.start()
            # 超时兜底：防止设备异常导致永久卡住；正常情况由 finished_callback 唤醒。
            # 同时每 50ms 检查 stop_ev：被手动点播/停止抢占时立即切走，不等设备回调。
            # paComplete 会额外排空设备缓冲（约 0.2s），超时留足余量。
            timeout = max(6.0, expected * 2 + 4.0)
            deadline = time.monotonic() + timeout
            finished = False
            while True:
                if done.wait(0.05):
                    finished = True
                    break
                if stop_ev.is_set() or time.monotonic() >= deadline:
                    break
            with self._lock:
                self._played += 1
            played_sec = written[0] / sr
            if stop_ev.is_set():
                self._log(f"[播放队列] {item.label} 已中断（{played_sec:.2f}s/{expected:.2f}s）。")
            elif not finished:
                self._log(f"[播放队列] {item.label} 播放超时（{played_sec:.2f}s/{expected:.2f}s），切下一条。")
            elif played_sec + 0.05 < expected:
                self._log(f"[播放队列] {item.label} 播放被中断（{played_sec:.2f}s/{expected:.2f}s）。")
            else:
                self._log(f"[播放队列] {item.label} 播放完成（{played_sec:.2f}s）。")
        except Exception as e:
            self._log(f"[播放队列] {item.label} 播放失败：{e}")
        finally:
            with self._lock:
                self._stream = None
                self._stop_ev = None
            # 自然播完时 finished_callback 已触发，close() 即可；
            # 只有外部强制停止才需要 stop()，避免再次截断尾音。
            try:
                stream.close()
            except Exception:
                pass

    def _worker(self) -> None:
        try:
            import sounddevice as sd  # noqa: F401  # 提前确认依赖可用
            import soundfile as sf  # noqa: F401
        except ImportError as e:
            self._log(f"[播放队列] 播放依赖不可用：{e}")
            return
        while not self._shutdown.is_set():
            try:
                item = self._q.get(timeout=0.2)
            except queue.Empty:
                continue
            if item is None:
                continue
            if (not item.manual) and not self._enabled.is_set():
                continue
            with self._lock:
                self._current = item
            try:
                self._play_one(item)
            except Exception as e:
                self._log(f"[播放队列] {item.label} 异常：{e}")
            finally:
                with self._lock:
                    self._current = None
                self._q.task_done()

    def start(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._shutdown.clear()
            self._thread = threading.Thread(target=self._worker, daemon=True)
            self._thread.start()

    # ---------- 外部接口 ----------

    def set_enabled(self, enabled: bool) -> None:
        """自动播放开关：关闭时立即停止当前播放并丢弃队列。"""
        if enabled:
            self._enabled.set()
            return
        self._enabled.clear()
        self.stop_playback()

    def add_audio(self, path: str, index: Optional[int] = None,
                  duration_hint: float = 0.0) -> None:
        """把一条已完成的配音加入播放队列（不打断当前正在播放的音频）。"""
        if not self._enabled.is_set():
            return
        item = PlayItem(path=str(path), index=index, duration_hint=float(duration_hint))
        self.start()
        with self._lock:
            self._q.put(item)
            pending = self._q.qsize()
        self._log(f"[播放队列] {item.label} 入队（待播 {pending} 条）")

    def pause(self) -> None:
        self.set_enabled(False)

    def resume(self) -> None:
        self._enabled.set()

    def clear_queue(self) -> None:
        with self._lock:
            while True:
                try:
                    self._q.get_nowait()
                    self._q.task_done()
                except queue.Empty:
                    break

    def _interrupt_current(self) -> None:
        """立刻打断当前播放并清空待播队列（供手动点播抢占使用）。"""
        self.clear_queue()
        with self._lock:
            stream = self._stream
            ev = self._stop_ev
        if ev is not None:
            ev.set()
        if stream is not None:
            for name in ("abort", "stop", "close"):
                fn = getattr(stream, name, None)
                if fn is None:
                    continue
                try:
                    fn()
                except Exception:
                    pass

    def play_files(self, items) -> None:
        """抢占式播放：取消当前播放与待播队列，然后按顺序播放给定音频。

        items: [(path, label), ...]；均为手动点播（不受自动播放开关影响）。
        """
        items = [(str(p), str(t or "")) for p, t in items if p]
        if not items:
            return
        self._interrupt_current()
        self.start()
        with self._lock:
            for path, title in items:
                self._q.put(PlayItem(path=path, title=title, manual=True))
        self._log(f"[播放队列] 开始播放 {len(items)} 段：{items[0][1] or items[0][0]}")

    def stop_playback(self) -> None:
        """立即停止当前正在播放的音频并清空队列（可重复调用）。"""
        self.clear_queue()
        with self._lock:
            stream = self._stream
            ev = self._stop_ev
        if ev is not None:
            ev.set()
        if stream is not None:
            for name in ("stop", "close"):
                fn = getattr(stream, name, None)
                if fn is None:
                    continue
                try:
                    fn()
                except Exception:
                    pass

    def stop(self) -> None:
        self._shutdown.set()
        self._enabled.set()
        self.stop_playback()

    def dispose(self) -> None:
        self.stop()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
