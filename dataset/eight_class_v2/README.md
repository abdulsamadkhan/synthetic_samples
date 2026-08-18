# Eight-class synthetic voice-agent dataset

This dataset contains 160 synthetic appointment-scheduling clips: 20 accepted
clips for each of eight voice-agent behavior classes.

## Classes

- `normal`
- `word_repetition_loop`
- `phrase_repetition_loop`
- `long_intra_utterance_pause`
- `dead_air_before_response`
- `truncated_response`
- `talking_over_user`
- `tool_failure_loop`

All text and appointment scenarios are synthetic and de-identified. No voice
cloning or real patient information was used.

## Generation and audit

1. GPT-5.6-sol generated 20 scheduling dialogues in one batch.
2. Local `qwen3.8:27b-q5` gated every script for plausibility and contamination.
3. Kokoro-82M synthesized fixed agent/patient voice pairs per dialogue.
4. Text transformations and deterministic DSP created one isolated class per case.
5. Whisper `small.en` transcribed isolated agent tracks with word timestamps.
6. Librosa and deterministic rules measured timing, level, repetition, overlap,
   truncation, and tool-event evidence.
7. Local Qwen audited the structured evidence for every clip.

All 160 clips passed. Human review was deliberately excluded from this
experiment.

## Layout

```text
manifest.jsonl
accepted_manifest.jsonl
script_gate.jsonl
experiment_summary.md
cases/<clip_id>/
  user.wav
  agent.wav
  mixed.wav
  transcript.json
  turns.json
  tool_events.jsonl
  metadata.json
  agent_asr.json
  agent_signal_and_label_audit.json
  audit.json
```

The manifest is the dataset index. `metadata.json` records the exact injection
parameters and incident interval; `audit.json` contains the final automated
verdict and its supporting evidence.
