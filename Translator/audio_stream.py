"""Low-latency streaming audio playback for 24 kHz float32 TTS chunks."""

from __future__ import annotations

from collections import deque
import threading
from typing import Optional, Union

import numpy as np
import sounddevice as sd


def _resolve_output_device(device: Optional[Union[int, str]]) -> Optional[Union[int, str]]:
    """Resolve a device name/substring safely, preferring WASAPI over MME."""
    if device is None or isinstance(device, int):
        return device

    query = device.lower()
    apis = sd.query_hostapis()
    matches = []
    for idx, dev in enumerate(sd.query_devices()):
        if dev["max_output_channels"] > 0 and query in dev["name"].lower():
            api_name = apis[dev["hostapi"]]["name"]
            matches.append((idx, api_name))

    if not matches:
        return device

    preferred_order = ("Windows WASAPI", "Windows DirectSound", "MME")
    for api in preferred_order:
        for idx, api_name in matches:
            if api_name == api:
                return idx
    return matches[0][0]


class StreamingAudioPlayer:
    """Play 24 kHz mono float32 chunks smoothly via a continuous audio callback."""

    def __init__(
        self,
        sample_rate: int = 24000,
        device: Optional[Union[int, str]] = None,
    ) -> None:
        self.sample_rate = sample_rate
        self.device = _resolve_output_device(device)
        dev_idx = sd.default.device[1] if self.device is None else self.device
        dev_info = sd.query_devices(dev_idx, kind="output")

        # Virtual audio cables (e.g., VAC WASAPI) require stereo when out=2;
        # sending mono to a 2-ch WASAPI virtual cable causes severe buzzing distortion.
        self._channels = 2 if int(dev_info["max_output_channels"]) >= 2 else 1
        self._stream_rate = sample_rate
        self._lock = threading.Lock()
        self._chunks: deque[np.ndarray] = deque()
        self._offset = 0
        self._drained = threading.Event()
        self._drained.set()
        self._closed = False

        try:
            self._stream = sd.OutputStream(
                samplerate=self._stream_rate,
                channels=self._channels,
                dtype="float32",
                device=self.device,
                latency="high",
                callback=self._audio_callback,
            )
        except sd.PortAudioError:
            self._stream_rate = int(dev_info["default_samplerate"])
            self._stream = sd.OutputStream(
                samplerate=self._stream_rate,
                channels=self._channels,
                dtype="float32",
                device=self.device,
                latency="high",
                callback=self._audio_callback,
            )

        self._stream.start()

    @property
    def device_name(self) -> str:
        info = sd.query_devices(self._stream.device)
        return str(info["name"])

    @property
    def stream_sample_rate(self) -> int:
        return self._stream_rate

    @property
    def stream_channels(self) -> int:
        return self._channels

    def _prepare_pcm(self, chunk: np.ndarray) -> np.ndarray:
        mono = np.ascontiguousarray(chunk, dtype=np.float32).reshape(-1)
        if self._stream_rate != self.sample_rate and len(mono) >= 2:
            out_len = max(1, int(round(len(mono) * self._stream_rate / self.sample_rate)))
            x_old = np.linspace(0.0, 1.0, len(mono), endpoint=False)
            x_new = np.linspace(0.0, 1.0, out_len, endpoint=False)
            mono = np.interp(x_new, x_old, mono).astype(np.float32)

        if self._channels == 2:
            return np.column_stack([mono, mono]).astype(np.float32, copy=False)
        return mono.reshape(-1, 1)

    def _audio_callback(self, outdata: np.ndarray, frames: int, time_info, status) -> None:
        written = 0
        with self._lock:
            while written < frames and self._chunks:
                head = self._chunks[0]
                avail = len(head) - self._offset
                take = min(frames - written, avail)
                outdata[written : written + take] = head[self._offset : self._offset + take]
                written += take
                self._offset += take
                if self._offset >= len(head):
                    self._chunks.popleft()
                    self._offset = 0
            if not self._chunks:
                self._drained.set()

        if written < frames:
            outdata[written:] = 0.0

    def push(self, chunk: np.ndarray) -> None:
        """Enqueue a mono float32 audio chunk for continuous playback."""
        if self._closed:
            raise RuntimeError("StreamingAudioPlayer is already closed.")
        if len(chunk) == 0:
            return
        pcm = self._prepare_pcm(chunk)
        with self._lock:
            self._chunks.append(pcm)
            self._drained.clear()

    def wait(self) -> None:
        """Block until all currently queued chunks have finished playing."""
        self._drained.wait()

    def close(self) -> None:
        """Drain queued audio and close the output stream."""
        if self._closed:
            return
        self._closed = True
        self._drained.wait(timeout=10.0)
        self._stream.stop()
        self._stream.close()


def list_output_devices() -> None:
    """Print available audio output devices for configuring AUDIO_OUTPUT_DEVICE."""
    apis = sd.query_hostapis()
    for idx, dev in enumerate(sd.query_devices()):
        if dev["max_output_channels"] > 0:
            api_name = apis[dev["hostapi"]]["name"]
            print(
                f"{idx:2d}: {dev['name']} [{api_name}] "
                f"({int(dev['default_samplerate'])} Hz, ch={dev['max_output_channels']})"
            )


if __name__ == "__main__":
    list_output_devices()
