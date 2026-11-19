# Arm Voice

Hold Space to record a spoken command, transcribe it locally with Whisper, and print the language model's reply in the terminal.

## Setup

uv is required. The project uses Python 3.13 on this Apple Silicon Mac; uv manages the Python environment and dependencies.

```sh
uv sync
```

`uv.lock` records the resolved dependency versions. Keep it with the project and use `uv sync --locked` to install those versions. No environment activation is needed.

## Run the voice pipeline

Choose one model. Set `OPENAI_API_KEY` in `.env` for `--luna`, or `ANTHROPIC_API_KEY` for `--haiku`.

```sh
uv run --env-file .env arm-voice --luna
```

When prompted, hold Space in the macOS terminal while speaking. Release it to transcribe and send your command to the model. The terminal prints the transcript and the reply. Press Esc while waiting to cancel. Each recording is limited to 15 seconds.

For transcription only, run `uv run python src/transcription.py`.

Audio is processed locally in memory and is not saved. Whisper model weights are cached in `~/.cache/whisper`.

Upstream: https://github.com/openai/whisper
