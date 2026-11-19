"""Transcribe a spoken arm command and print the selected model's response."""

import argparse

from dotenv import load_dotenv
from haiku import call_haiku
from luna import call_luna
from transcription import read_transcript


def main():
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__)
    models = parser.add_mutually_exclusive_group(required=True)
    models.add_argument("--luna", dest="call_model", action="store_const",
                        const=call_luna, help="Use GPT-6 Luna")
    models.add_argument("--haiku", dest="call_model", action="store_const",
                        const=call_haiku, help="Use Claude Haiku 5.5")
    args = parser.parse_args()

    try:
        transcript = read_transcript()
        if transcript:
            print(f"Response: {args.call_model(transcript)}")
    except Exception as exc:
        raise SystemExit(f"Error: {exc}") from None


if __name__ == "__main__":
    main()
