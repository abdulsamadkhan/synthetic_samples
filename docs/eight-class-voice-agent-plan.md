# Eight-Class Voice-Agent Failure Detection Plan

## Objective

Build a monitoring system for an ElevenLabs appointment-scheduling voice agent
that detects these eight classes:

1. `normal`
2. `word_repetition_loop`
3. `phrase_repetition_loop`
4. `long_intra_utterance_pause`
5. `dead_air_before_response`
6. `truncated_response`
7. `talking_over_user`
8. `tool_failure_loop`

These labels describe failures of the AI agent and its supporting systems.
They must not be interpreted as diagnoses of a patient's speech.

## Key design decision

Use **multi-label incident detection**, not only an eight-way audio classifier.
A real call can contain multiple simultaneous failures—for example, a failed
scheduling tool can cause dead air followed by a repeated phrase.

The first synthetic dataset should contain one injected failure per case so
that causality is controlled. Combined failures should be introduced only
after single-class detectors have passed validation.

## Detection levels

| Class | Detection level | Required evidence |
|---|---|---|
| `normal` | Conversation | Audio, transcript, timing, and successful tool outcome |
| `word_repetition_loop` | Utterance | Agent audio and transcript |
| `phrase_repetition_loop` | Utterance or turn | Agent audio and transcript |
| `long_intra_utterance_pause` | Utterance | Agent audio and voice-activity timing |
| `dead_air_before_response` | Between turns | User end time and agent start time |
| `truncated_response` | Utterance | Agent audio, transcript, and expected response boundary |
| `talking_over_user` | Between speakers | User and agent activity intervals |
| `tool_failure_loop` | Conversation | Tool calls, tool results, and transcript |

An audio-only model cannot reliably solve all eight classes. The system should
combine audio, transcript, turn timing, and scheduling-tool events.

## Data inputs

For every case, store as many of the following as are available:

- Agent audio
- User audio or user voice-activity intervals
- Mixed call audio
- Turn-level transcript
- Start and end timestamps for every turn
- Scheduling-tool request and response events
- ElevenLabs agent, version, and conversation identifiers
- Telephone/network metrics when supplied by the telephony provider
- Expected appointment outcome

ElevenLabs post-call audio and transcription webhooks are delivered separately
and can be joined using `conversation_id`:

- [ElevenLabs post-call webhooks](https://elevenlabs.io/docs/eleven-agents/workflows/post-call-webhooks)

## Label definitions

### 1. `normal`

The agent speaks clearly, responds within the approved latency window, does
not overlap the patient unexpectedly, uses the scheduling tool correctly, and
confirms the appointment once.

Do not define normal as merely “no injected corruption.” A normal case must
also complete the expected scheduling workflow.

### 2. `word_repetition_loop`

One complete word repeats abnormally within an agent utterance.

Example:

```text
Your appointment is is is is scheduled for Tuesday.
```

Vary the repeated word, its position, and the repetition count. Suggested
severity bands:

- Low: 2 repetitions
- Medium: 3–4 repetitions
- High: 5 or more repetitions

### 3. `phrase_repetition_loop`

A multi-word phrase or full clause repeats consecutively or returns multiple
times in the same response.

Example:

```text
I can schedule that for Tuesday. I can schedule that for Tuesday.
```

Keep this separate from `word_repetition_loop`; phrase loops often originate
in LLM streaming, response buffering, or replay logic rather than TTS alone.

### 4. `long_intra_utterance_pause`

An abnormal silence occurs after the agent begins an utterance and before it
finishes the same utterance.

Initial synthetic pause bands:

- Low: 1.5–2.5 seconds
- Medium: 2.5–5 seconds
- High: more than 5 seconds

Final thresholds must be calibrated against real calls, languages, and normal
punctuation pauses.

### 5. `dead_air_before_response`

The patient finishes speaking, but the agent produces neither speech nor an
approved waiting cue for an excessive period.

This differs from an intra-utterance pause because it occurs between turns.
Measure it from detected user-turn completion to first agent audio. Account for
approved soft-timeout or “one moment while I check” audio.

ElevenLabs exposes silence, timeout, interruption, and turn-taking settings:

- [ElevenLabs conversation flow](https://elevenlabs.io/docs/eleven-agents/customization/conversation-flow)

### 6. `truncated_response`

Agent audio ends before the intended sentence or response is complete.

Create separate variants:

- Abrupt sample cut
- Missing final words
- Playback interrupted after tool transition
- Call ending before appointment confirmation

Transcript incompleteness and call events should support the acoustic signal;
a short but grammatically complete response is not necessarily truncated.

### 7. `talking_over_user`

The agent begins speaking while the patient is still speaking, outside an
approved brief acknowledgement or barge-in policy.

Measure:

- Overlap duration
- Percentage of the user turn covered
- Whether the user attempted an interruption
- Whether the agent stopped after interruption

This requires separate speaker activity intervals or reliable diarization of
the mixed recording.

### 8. `tool_failure_loop`

The scheduling tool repeatedly fails or returns an unusable result, and the
agent keeps issuing equivalent calls or repeating the same response without a
safe fallback.

Variants should include:

- Repeated identical tool request
- Timeout followed by immediate identical retries
- Invalid appointment slot loop
- Authentication or server-error loop
- Repeated apology without escalation
- Tool succeeds, but the agent calls it again unnecessarily

This is a conversation-level system failure. It cannot be labeled reliably
from audio alone.

ElevenLabs agent tests support multi-turn simulations and mocked tool behavior:

- [ElevenLabs agent testing](https://elevenlabs.io/docs/eleven-agents/customization/agent-testing)

## Pilot dataset

Create **160 controlled cases** from 20 approved scheduling dialogues:

```text
20 approved dialogues
× 8 isolated classes
= 160 cases
```

Every class receives exactly 20 cases. The 20 dialogues cover five scheduling
intents with four distinct scripts per intent. Three synthetic agent/patient
voice pairs rotate across dialogues while staying fixed across the eight class
variants of a given dialogue.

Suggested scheduling scenarios:

1. New-patient appointment
2. Existing-patient follow-up
3. Rescheduling an appointment
4. Canceling an appointment
5. No requested slot available

Use synthetic patient identities and appointment data. Do not place real
patient information in the generated dataset.

## Generation strategy

| Class | Primary generation method |
|---|---|
| `normal` | Unchanged script followed by Kokoro synthesis |
| `word_repetition_loop` | Qwen-selected content word repeated five times before Kokoro synthesis |
| `phrase_repetition_loop` | Full agent response duplicated before Kokoro synthesis |
| `long_intra_utterance_pause` | Deterministic silence insertion into agent audio |
| `dead_air_before_response` | Conversation timeline with delayed agent start |
| `truncated_response` | Deterministic audio and transcript truncation |
| `talking_over_user` | Controlled overlap of separate user and agent tracks |
| `tool_failure_loop` | Multi-turn simulation with mocked scheduling-tool failures |

Do not depend on punctuation alone to create exact pause durations. Insert
silence directly so the ground-truth start, end, and duration are known.

Do not create `talking_over_user` by mixing arbitrary clips without retaining
the original user and agent timelines. The detector needs exact overlap labels.

## Case schema

```json
{
  "case_id": "case_000123",
  "conversation_id": "synthetic_conversation_0042",
  "class_labels": ["word_repetition_loop"],
  "severity": "medium",
  "agent_voice": "voice_01",
  "scenario_id": "reschedule_03",
  "agent_audio_path": "audio/agent.wav",
  "user_audio_path": "audio/user.wav",
  "mixed_audio_path": "audio/mixed.wav",
  "transcript_path": "transcripts/case_000123.json",
  "tool_events_path": "events/case_000123.jsonl",
  "incident_start_sec": 8.4,
  "incident_end_sec": 10.1,
  "generation_method": "text_transform_tts",
  "generation_parameters": {},
  "validation_status": "pending_automated_audit",
  "audit_notes": ""
}
```

## Baseline detectors

Build interpretable baselines before training a large fused model:

| Class | Initial detector |
|---|---|
| `word_repetition_loop` | Repeated transcript tokens plus audio alignment |
| `phrase_repetition_loop` | Repeated n-grams and semantic similarity between spans |
| `long_intra_utterance_pause` | Voice-activity detection within an agent turn |
| `dead_air_before_response` | User-end to agent-start timing rule |
| `truncated_response` | Incomplete transcript plus abrupt audio/call boundary |
| `talking_over_user` | User/agent voice-activity interval overlap |
| `tool_failure_loop` | Repeated equivalent tool calls and repeated failures |
| `normal` | No incident plus successful appointment workflow |

These rules create an explainable benchmark and can generate weak labels for
real production data. Train learned audio or fusion models only where the
rules do not provide adequate precision and recall.

## Train, validation, and test split

Do not randomly split neighboring clips from the same synthetic conversation.
Split by scenario and voice to prevent leakage:

- Training: 70%
- Validation: 15%
- Test: 15%
- Hold out at least one unseen voice or voice configuration for final testing
- Hold out appointment phrasings not used during training

After the synthetic benchmark passes, create a separate, de-identified real
call test set. Do not mix real-call test cases into iterative training.

## Evaluation metrics

Report:

- Precision, recall, and F1 for every class
- Macro F1 across failure classes
- False alarms per call-hour
- Incident-level recall
- Timestamp overlap for localized incidents
- Time to detect a live incident
- Results by voice, scenario, codec, and language
- Appointment completion and escalation outcomes

For a production gate, prioritize high precision so normal scheduling calls
are not unnecessarily interrupted. Track high-severity recall separately for
dead air, truncation, and tool loops.

## Severity and response policy

| Severity | Example | Suggested action |
|---|---|---|
| Low | One brief extra repetition | Log for analytics |
| Medium | Repeated phrase or 3-second unexplained pause | Flag for review |
| High | Persistent loop, long dead air, repeated tool failure | Stop retrying and use safe fallback |
| Critical | Appointment data conflict or unsafe disclosure | Transfer to an authorized human workflow |

The detector should report evidence; it should not independently change an
appointment unless an explicitly approved remediation workflow authorizes it.

## Implementation phases

### Phase 1 — Definitions and ingestion

- Freeze label definitions and severity bands.
- Configure ElevenLabs post-call audio and transcription webhooks.
- Normalize audio, transcripts, turn timing, and tool events by
  `conversation_id`.
- Define synthetic, de-identified appointment scenarios.

**Exit gate:** one complete normal call can be reconstructed with aligned
audio, transcript, turns, and tool events.

### Phase 2 — Synthetic generator

- Generate 20 scheduling dialogues in one GPT-5.6-sol batch.
- Gate every dialogue with local Qwen3.8 and allow at most one rewrite.
- Use Kokoro for agent and patient speech with one fixed voice pair per dialogue.
- Add deterministic silence insertion and truncation.
- Add controlled two-speaker overlap generation.
- Add mocked scheduling-tool failures through conversation simulation.
- Store exact incident timestamps and generation parameters.

**Exit gate:** five examples per class pass the automated transcript, timing,
signal, and label-evidence audit.

### Phase 3 — Pilot dataset

- Generate the 160 single-fault cases.
- Run structural validation automatically.
- Run Whisper-small agent transcription, librosa signal measurements, and
  local Qwen3.8 label-evidence audits automatically.
- Reject or regenerate automatically flagged cases without silently deleting
  failures.

Human review is not part of this experiment. Automated passes proceed to the
accepted dataset, while automated flags remain in the audit trail and are
excluded or regenerated according to their failure reason.

**Exit gate:** every class has 20 accepted cases and a complete audit trail.

### Phase 4 — Baseline detection

- Implement transcript repetition rules.
- Implement voice-activity and turn-timing rules.
- Implement truncation checks.
- Implement tool-call loop detection.
- Produce one common incident schema from all detectors.

**Exit gate:** per-class benchmark and confusion analysis are available.

### Phase 5 — Fused model

- Combine audio embeddings, transcript features, timing features, and tool
  telemetry.
- Train a multi-label classifier.
- Calibrate confidence separately for each category.
- Compare it against the interpretable baseline detectors.

**Exit gate:** the fused system materially improves difficult classes without
raising false alarms on normal calls.

### Phase 6 — Production shadow mode

- Run detection without changing live calls.
- De-identify retained development artifacts.
- Compare alerts and non-alerts against independently recorded outcomes and
  available system telemetry.
- Calibrate thresholds by voice, language, and call route.

**Exit gate:** acceptable false alarms per call-hour and reviewed recall on
real incidents.

### Phase 7 — Controlled remediation

- Low severity: log only.
- Medium severity: create a review incident.
- High severity: stop repeated tool calls and use a safe fallback message.
- Critical workflow failure: transfer to an authorized human scheduling path.

Deploy remediation separately from detection so model evaluation and business
actions remain auditable.

## Current run status

The staged v2 experiment completed successfully:

- 20 of 20 scripts passed the local Qwen gate.
- 160 of 160 planned clips were generated with Kokoro.
- 160 of 160 clips passed the Whisper, librosa, deterministic label, and local
  Qwen evidence audits.
- No human-review stage was used.
- The accepted dataset is stored under `dataset/eight_class_v2/`.

The next implementation phase is baseline detector benchmarking on this
accepted dataset.
