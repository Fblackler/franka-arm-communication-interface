"""Record a short microphone command and transcribe it locally."""
import argparse
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=5, help="Recording duration (default: 5)")
    parser.add_argument("--devices", action="store_true", help="List audio devices")
    parser.add_argument("--device", type=int, help="Input device number from --devices")
    parser.add_argument("--model", default="base.en", help="Whisper model (default: base.en)")
    args = parser.parse_args()
    if args.devices:
        import sounddevice as sd
        print(sd.query_devices())
        return
    if not 0 < args.seconds <= 60:
        parser.error("--seconds must be between 0 and 60")
    try:
        import whisper
        print(f"Loading {args.model} (first run downloads model weights)…", flush=True)
        model = whisper.load_model(args.model, device="cpu")
        import sounddevice as sd
        input("Press Enter when ready to speak…")
        print(f"Recording for {args.seconds:g} seconds…", flush=True)
        samples = sd.rec(round(args.seconds * 16000), samplerate=16000,
                         channels=1, dtype="float32", device=args.device)
        sd.wait()
        start = time.perf_counter()
        result = model.transcribe(samples.flatten(), language="en", fp16=False)
        print(f"Transcript: {result['text'].strip()}")
        print(f"Transcription took {time.perf_counter() - start:.2f}s")
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
