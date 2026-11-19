"""Record a spoken command while Space is held, then transcribe it locally."""

import os
import select
import sys
import time


SAMPLE_RATE = 16000
MAX_SECONDS = 15
WHISPER_MODEL = "base.en"


def _record_while_held():
    if sys.platform != "darwin" or not sys.stdin.isatty():
        raise RuntimeError("Push-to-talk requires an interactive macOS terminal")

    import ctypes
    import termios
    import tty

    import numpy as np
    import sounddevice as sd

    # The terminal reports key presses. macOS supplies the physical release.
    quartz = ctypes.CDLL("/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics")
    key_is_down = quartz.CGEventSourceKeyState
    key_is_down.argtypes = (ctypes.c_int32, ctypes.c_uint16)
    key_is_down.restype = ctypes.c_bool
    session_state, space = 0, 49

    fd = sys.stdin.fileno()
    settings = termios.tcgetattr(fd)
    frames = []

    def collect(indata, frame_count, time_info, status):
        frames.append(indata.copy())

    try:
        tty.setcbreak(fd)
        print("Hold Space to speak. Release it to finish. Press Esc to cancel.",
              file=sys.stderr, flush=True)
        while True:
            select.select([fd], [], [])
            key = os.read(fd, 1)
            if key in (b"\x1b", b""):
                return np.empty(0, dtype="float32")
            if key == b" " and key_is_down(session_state, space):
                break

        with sd.InputStream(
            samplerate=SAMPLE_RATE, channels=1, dtype="float32",
            callback=collect,
        ):
            print("Recording…", file=sys.stderr, flush=True)
            deadline = time.monotonic() + MAX_SECONDS
            while key_is_down(session_state, space) and time.monotonic() < deadline:
                time.sleep(0.01)
    finally:
        termios.tcsetattr(fd, termios.TCSAFLUSH, settings)

    if not frames:
        return np.empty(0, dtype="float32")
    return np.concatenate(frames, axis=0).ravel()[:MAX_SECONDS * SAMPLE_RATE]


def transcription():
    """Return one transcript, or an empty string if recording was cancelled."""
    import whisper

    print(f"Loading Whisper ({WHISPER_MODEL})…", file=sys.stderr, flush=True)
    whisper_model = whisper.load_model(WHISPER_MODEL, device="cpu")
    audio = _record_while_held()
    if not audio.size:
        return ""
    result = whisper_model.transcribe(audio, language="en", fp16=False)
    return result["text"].strip()


def read_transcript():
    transcript = transcription()
    if transcript:
        print(f"Transcript: {transcript}", flush=True)
    return transcript


def main():
    if len(sys.argv) != 1:
        raise SystemExit("Transcription takes no arguments. Hold Space to talk.")
    try:
        read_transcript()
    except Exception as exc:
        raise SystemExit(f"Error: {exc}") from None


if __name__ == "__main__":
    main()
