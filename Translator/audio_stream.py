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
        self._stream_rate = sample_rate
        try:
            self._stream = sd.OutputStream(
                samplerate=self.sample_rate,
                channels=1,
                dtype="float32",
                device=self.device,
            )
        except sd.PortAudioError:
            dev_info = sd.query_devices(
                sd.default.device[1] if self.device is None else self.device,
                kind="output",
            )
            fallback_rate = int(dev_info["default_samplerate"])
            self._stream_rate = fallback_rate
            self._stream = sd.OutputStream(
                samplerate=fallback_rate,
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

    @property
    def stream_sample_rate(self) -> int:
        return self._stream_rate

    def _resample_if_needed(self, audio: np.ndarray) -> np.ndarray:
        if self._stream_rate == self.sample_rate or len(audio) < 2:
            return audio
        out_len = max(1, int(round(len(audio) * self._stream_rate / self.sample_rate)))
        x_old = np.linspace(0.0, 1.0, len(audio), endpoint=False)
        x_new = np.linspace(0.0, 1.0, out_len, endpoint=False)
        return np.interp(x_new, x_old, audio).astype(np.float32)

    def _playback_loop(self) -> None:
        while True:
            chunk = self._queue.get()
            try:
                if chunk is None:
                    return
                if len(chunk) == 0:
                    continue
                mono = np.ascontiguousarray(chunk, dtype=np.float32).reshape(-1)
                mono = self._resample_if_needed(mono)
                self._stream.write(mono.reshape(-1, 1))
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


def list_output_devices() -> None:
    """Print available audio output devices for configuring AUDIO_OUTPUT_DEVICE."""
    apis = sd.query_hostapis()
    for idx, dev in enumerate(sd.query_devices()):
        if dev["max_output_channels"] > 0:
            api_name = apis[dev["hostapi"]]["name"]
            print(f"{idx:2d}: {dev['name']} [{api_name}] ({int(dev['default_samplerate'])} Hz)")


if __name__ == "__main__":
    list_output_devices()
