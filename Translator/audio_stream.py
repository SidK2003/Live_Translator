"""Low-latency streaming audio playback for 24 kHz float32 TTS chunks."""

from __future__ import annotations

import threading
from queue import Queue
from typing import Optional, Union

import numpy as np
import sounddevice as sd


class StreamingAudioPlayer:
    """Play 24 kHz mono float32 chunks asynchronously as TTS generates them."""

    def __init__(
        self,
        sample_rate: int = 24000,
        device: Optional[Union[int, str]] = None,
    ) -> None:
        self.sample_rate = sample_rate
        self.device = device
        self._queue: Queue[Optional[np.ndarray]] = Queue()
        self._stream = sd.OutputStream(
            samplerate=self.sample_rate,
            channels=1,
            dtype="float32",
            device=self.device,
        )
        self._stream.start()
        self._closed = False
        self._thread = threading.Thread(target=self._playback_loop, daemon=True)
        self._thread.start()

    @property
    def device_name(self) -> str:
        dev_idx = self._stream.device
        info = sd.query_devices(dev_idx)
        return str(info["name"])

    def _playback_loop(self) -> None:
        while True:
            chunk = self._queue.get()
            try:
                if chunk is None:
                    return
                if len(chunk) == 0:
                    continue
                pcm = np.ascontiguousarray(chunk, dtype=np.float32).reshape(-1, 1)
                self._stream.write(pcm)
            except Exception as exc:
                print(f"\n[AUDIO PLAYBACK ERROR] {type(exc).__name__}: {exc}")
            finally:
                self._queue.task_done()

    def push(self, chunk: np.ndarray) -> None:
        """Enqueue a mono float32 audio chunk for immediate playback."""
        if self._closed:
            raise RuntimeError("StreamingAudioPlayer is already closed.")
        self._queue.put(chunk)

    def wait(self) -> None:
        """Block until all currently queued chunks have finished playing."""
        self._queue.join()

    def close(self) -> None:
        """Drain queued audio and close the output stream."""
        if self._closed:
            return
        self._closed = True
        self._queue.join()
        self._queue.put(None)
        self._thread.join(timeout=5.0)
        self._stream.stop()
        self._stream.close()
