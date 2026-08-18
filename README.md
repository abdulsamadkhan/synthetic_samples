# DGX Spark synthetic-speech experiment

Codex/GPT supervises the workflow; local `qwen3.6:35b-a3b-q8_0` does most of
the planning, script creation, batch analysis, and retry recommendations.
Dedicated TTS models generate audio. Qwen has no shell tool and can only act
through the bounded workflow in this repo.

## Dynamic supervisor loop

1. Qwen proposes a controlled experiment and scripts as validated JSON.
2. Python enforces speaker/condition allowlists, a 90-sample ceiling, script
   length, path confinement, and reproducible metadata. Script IDs include the
   proposal fingerprint, so a revised plan cannot collide with older audio.
3. Codex reviews and approves the exact proposal hash.
4. TTS runs at most 15 samples, measures the outputs, then stops.
5. Qwen analyzes the batch and recommends continue, pause, revise, or retries.
6. Codex reviews the checkpoint and decides whether another batch may run.

Changing an approved proposal or checkpoint invalidates its approval.

## Pilot

- 3 synthetic speaker profiles: adult male, adult female, older adult
- 5 conditions: normal, long pauses, word repetition, hesitation, slow speech
- 3 controlled base scripts, 2 replicates = 90 samples
- target duration 10 seconds; acceptable range 8–12 seconds
- primary backend: `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice`
- the 0.6B backend is retained only as a failed feasibility artifact because
  normal and slow-speech outputs were byte-identical
- later comparison: the 1.7B VoiceDesign model for acoustic conditions that a
  preset voice cannot reliably produce

Slurred articulation is deliberately excluded from the first automated pilot:
it needs acoustic/style validation and must not be inferred from punctuation.

## Install and run

```bash
./scripts/preflight.sh
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env
.venv/bin/python experiment_agent.py propose
.venv/bin/python experiment_agent.py plan
# Ask Codex to review experiment/reports/phase1_plan.md before approval:
.venv/bin/python experiment_agent.py approve-plan
.venv/bin/python experiment_agent.py pilot --dry-run --batch-size 3
.venv/bin/python experiment_agent.py status
# Ask Codex to review experiment/reports/qwen_checkpoint.json:
.venv/bin/python experiment_agent.py approve-checkpoint
.venv/bin/python experiment_agent.py pilot
.venv/bin/python experiment_agent.py report
```

Model weights download on first real generation. Set `HF_HOME` in `.env` to
keep the cache in a deliberate location. `--dry-run` creates metadata without
loading TTS weights.

On this DGX Spark, Triton also needs Python development headers. They are
extracted without sudo under `.system-deps/python-dev`; the controller adds
that local include directory to `CPATH` automatically. Installing the system
packages `python3.12-dev` and `sox` remains the cleaner alternative when sudo
access is available.

The Ollama server must be listening on `127.0.0.1:11434`. Override the model or
URL with `OLLAMA_MODEL` and `OLLAMA_URL`.

## Outputs

All mutable results are confined to `experiment/`. Calls and decisions are
appended to `experiment/logs/agent.jsonl`; sample records go to
`experiment/metadata/samples.jsonl`. Existing audio is never overwritten: an
existing sample is skipped.

Voice cloning is not enabled. The pilot uses built-in synthetic voices and
does not imitate real people.

## Eight-class generation pipeline

The current staged v2 pipeline creates 160 case bundles for normal speech, word
and phrase repetition, long internal pauses, dead air, truncation, speaker
overlap, and scheduling-tool loops. GPT-5.6-sol supplies the 20-dialogue source
batch, local Qwen3.8 gates scripts and audits evidence, Kokoro synthesizes
speech, Whisper-small transcribes isolated agent tracks, and librosa measures
signal evidence.

```bash
# Gate the source dialogues and create the 160-clip manifest
.venv/bin/python staged_voice_experiment.py gate
.venv/bin/python staged_voice_experiment.py plan

# Optional eight-class smoke run
.venv/bin/python staged_voice_experiment.py run --smoke 8

# Generate, audit, and report the complete set
.venv/bin/python staged_voice_experiment.py generate
.venv/bin/python staged_voice_experiment.py audit
.venv/bin/python staged_voice_experiment.py report
```

Each generated case is stored under `dataset/eight_class_v2/cases/` with
aligned agent/user/mixed WAVs, transcript, turn timing, tool events, metadata,
agent ASR with word timestamps, deterministic evidence, a Qwen audit verdict,
and the exact injected incident interval. Human review is not part of this
experiment. The older `voice_failure_generator.py` smoke pipeline is retained
only for provenance.
