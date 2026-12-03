import sounddevice as sd
import soundfile as sf
import numpy as np
import keyboard
import threading

from pathlib import Path
from datetime import datetime


class PushToTalk:

    def __init__(
        self,
        on_recording_complete,
        output_dir="recordings",
        sample_rate=16000,
        channels=1,
        save_recordings=True,
    ):

        self.sample_rate = sample_rate
        self.channels = channels
        self.save_recordings = save_recordings

        self.output_dir = Path(output_dir)
        if self.save_recordings:
            self.output_dir.mkdir(parents=True, exist_ok=True)

        self.on_recording_complete = on_recording_complete

        self.recording = False
        self.audio_chunks = []

        self.lock = threading.Lock()
        self.stream = None

        self.press_hook = None
        self.release_hook = None

    # Microphone callback
    def audio_callback(self, indata, frames, time_info, status):

        if status:
            print("Audio status:", status)

        with self.lock:

            if self.recording:
                self.audio_chunks.append(indata.copy())

    # Start recording
    def start_recording(self, event=None):

        with self.lock:

            if self.recording:
                return

            self.audio_chunks = []
            self.recording = True

        print("\nRecording...")

    # Stop recording
    def stop_recording(self, event=None):

        with self.lock:

            if not self.recording:
                return

            self.recording = False

            chunks = list(self.audio_chunks)

        if not chunks:
            print("No audio recorded.")
            return

        audio = np.concatenate(chunks, axis=0)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        duration = len(audio) / self.sample_rate

        if self.save_recordings:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            filename = self.output_dir / f"recording_{timestamp}.wav"
            sf.write(str(filename), audio, self.sample_rate, subtype="PCM_16")
            print(f"Recording saved: {filename}")
            print(f"Duration: {duration:.2f} seconds")
            self.on_recording_complete(filename)
            return

        print(f"Duration: {duration:.2f} seconds")
        mono_audio = (
            audio[:, 0]
            if audio.ndim == 2 and audio.shape[1] == 1
            else audio.mean(axis=1) if audio.ndim == 2 else audio
        )
        # Notify the main application with in-memory 16 kHz float32 audio.
        self.on_recording_complete(
            {
                "audio": np.ascontiguousarray(mono_audio, dtype=np.float32),
                "stem": f"recording_{timestamp}",
            }
        )

    # Start Push-to-Talk listener
    def run(self):

        print("\n================================")
        print("       PUSH TO TALK")
        print("================================")
        print("Hold SPACE : Record")
        print("Release    : Stop")
        print("ESC        : Exit")
        print("================================")

        self.stream = sd.InputStream(
            samplerate=self.sample_rate,
            channels=self.channels,
            dtype="float32",
            callback=self.audio_callback,
        )

        try:

            self.stream.start()

            self.press_hook = keyboard.on_press_key("space", self.start_recording)

            self.release_hook = keyboard.on_release_key("space", self.stop_recording)

            keyboard.wait("esc")

        finally:

            # Remove only our keyboard hooks

            for hook in (self.press_hook, self.release_hook):
                if hook:
                    try:
                        keyboard.unhook(hook)
                    except (KeyError, ValueError):
                        pass

            # Save any unfinished recording
            self.stop_recording()

            self.stream.stop()
            self.stream.close()

            print("\nPush-to-Talk stopped.")
