# Voice-Agent Failure Detection for Patient Appointment Scheduling

## Purpose

This project aims to detect operational problems in an AI voice agent used to
schedule patient appointments. It monitors the **agent's output and behavior**;
it does not diagnose speech disorders or evaluate the patient's voice.

The recommended product name is **Voice-Agent Quality Monitor** or
**Voice-Agent Failure Detector**.

Use `word_repetition_loop` rather than “stuttering” when the AI becomes stuck
on a word. This distinguishes an agent malfunction from a medical condition.

## Failure taxonomy

| Group | Category | Example |
|---|---|---|
| Baseline | `normal` | Clear, successful interaction |
| Repetition | `word_repetition_loop` | “Your, your, your appointment…” |
| Repetition | `phrase_repetition_loop` | Repeats an entire phrase |
| Repetition | `response_replay` | Plays the same response or audio again |
| Silence | `long_intra_utterance_pause` | Stops halfway through a sentence |
| Silence | `dead_air_before_response` | The user finishes, but the agent remains silent |
| Turn-taking | `talking_over_user` | The agent starts before the patient finishes |
| Turn-taking | `failed_interruption` | The patient interrupts, but the agent continues |
| Turn-taking | `premature_turn` | A natural pause is mistaken for turn completion |
| Audio | `truncated_response` | The sentence or audio ends abruptly |
| Audio | `dropout_or_choppy_audio` | Missing fragments or packet-loss-like gaps |
| Audio | `robotic_or_distorted_audio` | Metallic, buzzing, or jittery output |
| Audio | `abnormal_volume` | Very quiet, loud, clipped, or unstable volume |
| Delivery | `abnormal_speaking_rate` | Unnaturally fast or slow speech |
| Delivery | `wrong_voice_or_language` | Voice or language unexpectedly switches |
| Dialogue | `question_loop` | Repeatedly asks for information already provided |
| Dialogue | `tool_failure_loop` | Scheduling fails and the agent repeats the same attempt |
| Dialogue | `confirmation_loop` | Repeats appointment confirmation indefinitely |
| Task | `appointment_detail_error` | Wrong date, time, provider, location, or timezone |
| Task | `missing_final_confirmation` | The call ends without confirming the appointment |
| Task | `premature_call_end` | The agent disconnects before completion |
| Privacy | `sensitive_data_overexposure` | Repeats patient information unnecessarily |

## Detection architecture

The system should combine three sources of evidence:

```text
Agent audio
  └─ pauses, repetition, clipping, distortion, volume, speaking rate

Transcript
  └─ repeated words, repeated questions, appointment-detail contradictions

Agent and telephony events
  └─ response latency, tool failures, repeated tool calls, interruptions,
     and disconnects
```

An audio-only model cannot reliably detect all important failures. For
example, it cannot establish that the agent confirmed the wrong appointment
date without transcript or scheduling-tool evidence.

ElevenLabs provides separate post-call audio and transcription webhooks. Both
include a `conversation_id`, allowing the audio, transcript, analysis, and call
metadata to be joined for downstream detection:

- [ElevenLabs post-call webhooks](https://elevenlabs.io/docs/eleven-agents/workflows/post-call-webhooks)

ElevenLabs also exposes configuration for silence handling, soft timeouts,
interruptions, and turn-taking. These events should be modeled explicitly
rather than grouped under a generic pause label:

- [ElevenLabs conversation flow](https://elevenlabs.io/docs/eleven-agents/customization/conversation-flow)

## Recommended first release

Start with eight high-value categories:

1. `normal`
2. `word_repetition_loop`
3. `phrase_repetition_loop`
4. `long_intra_utterance_pause`
5. `dead_air_before_response`
6. `truncated_response`
7. `talking_over_user`
8. `tool_failure_loop`

These cover common acoustic, timing, conversation-control, and scheduling-tool
failures without making the first model unnecessarily broad.

## Dataset-generation strategy

Different failures require different generation mechanisms:

| Mechanism | Appropriate categories |
|---|---|
| Qwen3-TTS | Word repetition, phrase repetition, speaking-rate variation |
| Audio post-processing | Inserted silence, truncation, dropouts, distortion, volume changes |
| Conversation simulation | Tool loops, repeated questions, dead air, interruption failures |
| Real ElevenLabs calls | Natural production failures, post-call audio, transcripts, timing, and metadata |

Do not force every category through TTS. Network degradation, turn-taking, and
scheduling-tool loops are system-level failures rather than pure speech
generation problems.

ElevenLabs' agent-testing features support multi-turn simulations and mocked
tool behavior, which can be used to generate scheduling failures safely before
production deployment:

- [ElevenLabs agent testing](https://elevenlabs.io/docs/eleven-agents/customization/agent-testing)

## Detection output

Each incident should be timestamped, multi-label capable, and evidence-backed:

```json
{
  "conversation_id": "conversation_123",
  "turn_id": "agent_turn_07",
  "category": "word_repetition_loop",
  "source": "agent",
  "start_sec": 14.2,
  "end_sec": 16.8,
  "severity": "high",
  "confidence": 0.94,
  "evidence": "The word appointment repeated five times"
}
```

Recommended output fields:

- Conversation and turn identifiers
- Failure category
- Agent or user channel
- Start and end timestamps
- Severity and confidence
- Human-readable evidence
- Audio, transcript, telemetry, or fused detection source
- Model and detector version

## Suggested detector layers

Build a fused system rather than beginning with one monolithic model:

1. **Audio detector:** pauses, truncation, clipping, dropouts, distortion,
   volume, and speaking rate.
2. **Transcript detector:** word/phrase repetition, question loops, sensitive
   data repetition, and contradictory appointment information.
3. **Telemetry rules:** response latency, tool-call loops, disconnects, and
   interruption events.
4. **Fusion classifier:** combines the three sources and produces the final
   incident category, severity, confidence, and evidence.

Simple deterministic detectors should be used where possible. Examples
include repeated transcript n-grams, exact audio hashes, silence duration,
clipping rate, duplicated tool calls, and response time. Machine learning is
most valuable for ambiguous acoustic quality and cross-source classification.

## Evaluation

Measure more than overall accuracy:

- Precision, recall, and F1 per category
- False alarms per call-hour
- Incident-level recall
- Timestamp overlap between predicted and labeled incidents
- Time required to detect a live incident
- Performance by voice, language, telephone codec, and call type
- Appointment-completion rate after excluding defective calls

Keep structurally valid audio separate from perceptually validated audio. A
file can have the correct duration and sample rate while still failing to
sound like the intended condition.

## Privacy and operational safeguards

- Detect problems in the agent channel separately from the patient channel.
- De-identify recordings and transcripts used for development.
- Avoid unnecessary retention of names, birth dates, phone numbers, and other
  sensitive appointment information.
- Restrict access to recordings, labels, and model outputs.
- Never treat an agent-failure label as a diagnosis of the patient.
- Route high-severity failures to human review or a safe appointment workflow.

## Conclusion

The scenario is technically sound, but the final system should be a
**multi-source voice-agent failure detector**, not only an audio classifier.
The existing Qwen3-TTS experiment can supply synthetic acoustic examples,
while ElevenLabs audio, transcripts, conversation timing, and tool events
provide the production evidence needed for reliable appointment-agent
monitoring.
