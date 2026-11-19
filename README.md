# Arm Voice

First milestone: record a spoken command and transcribe it locally using OpenAI Whisper. No API key is needed. Robot control and LLM integration are future steps.

## Setup

uv is required. The project uses Python 3.13 on this Apple Silicon Mac; uv manages the Python environment and dependencies.

```sh
uv sync
```

`uv.lock` records the resolved dependency versions. Keep it with the project and use `uv sync --locked` to install those versions. No environment activation is needed.

## Try your microphone

From this directory:

```sh
uv run arm-voice --seconds 5
```

The default English model (`base.en`) downloads on its first use. Once loaded, press Enter and say a command such as “move the arm to the home position”. Recording stops after five seconds and the transcript appears. macOS may ask for microphone access for your terminal or Codex; enable it in System Settings → Privacy & Security → Microphone if needed.

Audio is processed locally in memory and is not saved. Whisper model weights are cached in `~/.cache/whisper`.

To select a different microphone:

```sh
uv run arm-voice --devices
uv run arm-voice --device 0
```

Replace `0` with the input device number listed on your machine.

Use `--model tiny.en` for a smaller model, or `--model small.en` to try a larger one. The initial implementation uses CPU inference for a straightforward baseline.

Upstream: https://github.com/openai/whisper
