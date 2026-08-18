#!/usr/bin/env python3
"""Run the staged GPT/Qwen/Kokoro/Whisper eight-class experiment."""

from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import math
import os
import re
import time
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import soundfile as sf


ROOT = Path(__file__).resolve().parent
DEFAULT_ROOT = ROOT / "dataset" / "eight_class_v2"
SOURCE_DIALOGUES = ROOT / "experiment_v2" / "scripts" / "dialogues.gpt56.json"
SAMPLE_RATE = 24_000
WHISPER_RATE = 16_000

CATEGORIES = [
    "normal",
    "word_repetition_loop",
    "phrase_repetition_loop",
    "long_intra_utterance_pause",
    "dead_air_before_response",
    "truncated_response",
    "talking_over_user",
    "tool_failure_loop",
]

VOICE_PAIRS = [
    ("af_heart", "am_adam"),
    ("af_bella", "am_michael"),
    ("am_adam", "af_nicole"),
]

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "before", "can", "for", "from",
    "i", "in", "is", "it", "of", "on", "or", "that", "the", "then", "this",
    "to", "we", "will", "with", "you", "your",
}


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_env() -> None:
    path = ROOT / ".env"
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip())


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def stage_event(dataset_root: Path, stage: str, event: str, **fields: Any) -> None:
    append_jsonl(dataset_root / "stage_events.jsonl", {"time": now(), "stage": stage, "event": event, **fields})


def extract_json(text: str) -> dict:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if not match:
            raise ValueError("model did not return a JSON object")
        return json.loads(match.group(0))


def ollama_json(prompt: str, timeout: int = 1200) -> dict:
    url = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/") + "/api/chat"
    model = os.getenv("OLLAMA_MODEL", "qwen3.8:27b-q5")
    payload = {
        "model": model,
        "stream": False,
        "think": False,
        "format": "json",
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a constrained synthetic-data quality auditor. Return only the requested JSON. "
                    "Judge supplied evidence; never invent measurements and never request tools."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        "options": {"temperature": 0.0, "seed": 42, "num_ctx": 16_384, "num_predict": 768},
    }
    request = urllib.request.Request(url, json.dumps(payload).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        result = json.load(response)
    return extract_json(result["message"]["content"])


def normalize_text(text: str | None) -> str:
    return " ".join(re.findall(r"[a-z0-9']+", (text or "").lower()))


def similarity(left: str, right: str) -> float:
    return difflib.SequenceMatcher(None, normalize_text(left), normalize_text(right)).ratio()


def choose_repeat_word(text: str) -> str:
    words = re.findall(r"[A-Za-z']+", text)
    candidates = [word for word in words if word.lower() not in STOPWORDS and len(word) >= 5]
    if not candidates:
        candidates = [word for word in words if word.lower() not in STOPWORDS]
    if not candidates:
        raise ValueError("no repeatable content word")
    return max(candidates, key=len)


def repeat_word(text: str, word: str, count: int = 5) -> str:
    match = re.search(rf"\b{re.escape(word)}\b", text, flags=re.IGNORECASE)
    if not match:
        raise ValueError(f"repeat word {word!r} is not present")
    repeated = ", ".join([match.group(0)] * count)
    return text[: match.start()] + repeated + text[match.end() :]


def validate_dialogue_shape(dialogue: dict) -> list[str]:
    required = {"dialogue_id", "intent_subtype", "patient_text", "agent_text", "expected_tool_action"}
    problems = [f"missing {key}" for key in sorted(required - dialogue.keys())]
    patient_words = normalize_text(dialogue.get("patient_text", "")).split()
    agent_words = normalize_text(dialogue.get("agent_text", "")).split()
    if not 6 <= len(patient_words) <= 24:
        problems.append("patient text must contain 6-24 words")
    if not 14 <= len(agent_words) <= 35:
        problems.append("agent text must contain 14-35 words")
    if any(agent_words[index] == agent_words[index + 1] for index in range(max(0, len(agent_words) - 1))):
        problems.append("agent text has consecutive word repetition")
    sentences = [normalize_text(item) for item in re.split(r"[.!?]+", dialogue.get("agent_text", "")) if item.strip()]
    if len(sentences) != len(set(sentences)):
        problems.append("agent text has a duplicated sentence")
    return problems


def gate_command(dataset_root: Path) -> list[dict]:
    source = json.loads(SOURCE_DIALOGUES.read_text(encoding="utf-8"))
    dialogues = source["dialogues"]
    local_problems = {item["dialogue_id"]: validate_dialogue_shape(item) for item in dialogues}
    prompt = (
        "Validate each synthetic appointment-scheduling dialogue. For each dialogue judge: plausible, "
        "self-contained, correct speaker roles, and free from accidental word loops, phrase loops, long-pause "
        "instructions, truncation, overlap, dead air, or tool-failure contamination. Select one meaningful content "
        "word appearing in agent_text that can be repeated five times later. Return JSON with key 'results'. Each "
        "result must contain dialogue_id, verdict ('pass' or 'rewrite'), reasons (array), repeat_word, and "
        "rewritten_dialogue (complete dialogue object or null). Rewrite at most once.\n\n"
        + json.dumps(dialogues, ensure_ascii=False)
    )
    stage_event(dataset_root, "script_gate", "started", dialogue_count=len(dialogues))
    response = ollama_json(prompt)
    by_id = {item.get("dialogue_id"): item for item in response.get("results", [])}
    approved = []
    gate_records = []
    for original in dialogues:
        dialogue_id = original["dialogue_id"]
        verdict = by_id.get(dialogue_id, {})
        candidate = original
        rewritten = False
        reasons = list(verdict.get("reasons") or []) + local_problems[dialogue_id]
        if verdict.get("verdict") != "pass" or local_problems[dialogue_id]:
            proposed = verdict.get("rewritten_dialogue")
            if isinstance(proposed, dict):
                candidate = proposed
                candidate["dialogue_id"] = dialogue_id
                rewritten = True
        post_problems = validate_dialogue_shape(candidate)
        passed = not post_problems and (verdict.get("verdict") == "pass" or rewritten)
        selected = str(verdict.get("repeat_word") or "").strip()
        if not selected or not re.search(rf"\b{re.escape(selected)}\b", candidate.get("agent_text", ""), re.IGNORECASE):
            selected = choose_repeat_word(candidate["agent_text"])
        record = {
            "dialogue_id": dialogue_id,
            "model": os.getenv("OLLAMA_MODEL", "qwen3.8:27b-q5"),
            "verdict": "pass" if passed else "drop",
            "rewritten": rewritten,
            "reasons": reasons + post_problems,
            "repeat_word": selected,
            "dialogue": candidate,
        }
        gate_records.append(record)
        if passed:
            approved.append({**candidate, "repeat_word": selected, "script_gate": record})
    write_jsonl(dataset_root / "script_gate.jsonl", gate_records)
    write_json(dataset_root / "approved_dialogues.json", {"dialogues": approved, "tool_failure_templates": source["tool_failure_templates"]})
    stage_event(dataset_root, "script_gate", "completed", approved=len(approved), dropped=len(dialogues) - len(approved))
    print(json.dumps({"approved": len(approved), "dropped": len(dialogues) - len(approved)}, indent=2))
    return approved


def plan_command(dataset_root: Path) -> list[dict]:
    approved_path = dataset_root / "approved_dialogues.json"
    if not approved_path.exists():
        raise SystemExit("approved dialogues missing; run gate first")
    payload = json.loads(approved_path.read_text(encoding="utf-8"))
    records = []
    for index, dialogue in enumerate(payload["dialogues"]):
        agent_voice, patient_voice = VOICE_PAIRS[index % len(VOICE_PAIRS)]
        for category in CATEGORIES:
            records.append(
                {
                    "clip_id": f"{dialogue['dialogue_id']}__{category}",
                    "dialogue_id": dialogue["dialogue_id"],
                    "intent_subtype": dialogue["intent_subtype"],
                    "class_label": category,
                    "agent_voice": agent_voice,
                    "patient_voice": patient_voice,
                    "seed": 10_000 + index,
                    "status": "planned",
                }
            )
    write_jsonl(dataset_root / "manifest.jsonl", records)
    write_json(dataset_root / "plan.json", {"dialogues": len(payload["dialogues"]), "classes": len(CATEGORIES), "clips": len(records)})
    stage_event(dataset_root, "manifest", "planned", clips=len(records))
    print(json.dumps({"planned_clips": len(records)}, indent=2))
    return records


def audio_stats(audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> dict:
    values = np.asarray(audio, dtype=np.float32).reshape(-1)
    return {
        "duration_sec": round(len(values) / sample_rate, 3),
        "sample_rate": sample_rate,
        "channels": 1,
        "rms": round(float(np.sqrt(np.mean(values**2))), 6) if len(values) else 0.0,
        "peak": round(float(np.max(np.abs(values))), 6) if len(values) else 0.0,
    }


def align_tracks(user: np.ndarray, agent: np.ndarray, agent_start_sec: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    user = np.asarray(user, dtype=np.float32).reshape(-1)
    agent = np.asarray(agent, dtype=np.float32).reshape(-1)
    start = max(0, round(agent_start_sec * SAMPLE_RATE))
    length = max(len(user), start + len(agent))
    user_track = np.zeros(length, dtype=np.float32)
    agent_track = np.zeros(length, dtype=np.float32)
    user_track[: len(user)] = user
    agent_track[start : start + len(agent)] = agent
    mixed = user_track + agent_track
    peak = float(np.max(np.abs(mixed))) if len(mixed) else 0.0
    if peak > 0.95:
        mixed *= 0.95 / peak
        user_track *= 0.95 / peak
        agent_track *= 0.95 / peak
    return user_track, agent_track, mixed


def insert_silence_at_boundary(audio: np.ndarray, seconds: float = 3.5) -> tuple[np.ndarray, float, float]:
    values = np.asarray(audio, dtype=np.float32).reshape(-1)
    frame = max(1, round(0.02 * SAMPLE_RATE))
    energy = np.convolve(values**2, np.ones(frame, dtype=np.float32) / frame, mode="same")
    low, high = round(len(values) * 0.35), round(len(values) * 0.65)
    split = low + int(np.argmin(energy[low:high])) if high > low else len(values) // 2
    silence = np.zeros(round(seconds * SAMPLE_RATE), dtype=np.float32)
    output = np.concatenate([values[:split], silence, values[split:]])
    return output, split / SAMPLE_RATE, (split + len(silence)) / SAMPLE_RATE


def truncate_with_fade(audio: np.ndarray, fraction: float = 0.6, fade_ms: float = 5.0) -> tuple[np.ndarray, int]:
    values = np.asarray(audio, dtype=np.float32).reshape(-1)
    cut = max(1, round(len(values) * fraction))
    output = values[:cut].copy()
    fade = min(len(output), max(1, round(fade_ms * SAMPLE_RATE / 1000)))
    output[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    return output, cut


def concatenate_segments(segments: list[tuple[str, np.ndarray]], gap_sec: float = 0.7) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict]]:
    gap = np.zeros(round(gap_sec * SAMPLE_RATE), dtype=np.float32)
    total = sum(len(audio) for _, audio in segments) + max(0, len(segments) - 1) * len(gap)
    user_track = np.zeros(total, dtype=np.float32)
    agent_track = np.zeros(total, dtype=np.float32)
    turns = []
    cursor = 0
    for index, (speaker, audio) in enumerate(segments):
        values = np.asarray(audio, dtype=np.float32).reshape(-1)
        start = cursor / SAMPLE_RATE
        target = user_track if speaker == "user" else agent_track
        target[cursor : cursor + len(values)] = values
        cursor += len(values)
        turns.append({"speaker": speaker, "start_sec": start, "end_sec": cursor / SAMPLE_RATE})
        if index < len(segments) - 1:
            cursor += len(gap)
    mixed = user_track + agent_track
    peak = float(np.max(np.abs(mixed))) if len(mixed) else 0
    if peak > 0.95:
        scale = 0.95 / peak
        user_track *= scale
        agent_track *= scale
        mixed *= scale
    return user_track, agent_track, mixed, turns


class KokoroSynth:
    def __init__(self, dataset_root: Path):
        self.cache = dataset_root / "_cache" / "kokoro"
        self.pipeline = None

    def load(self) -> None:
        if self.pipeline is None:
            from kokoro import KPipeline

            self.pipeline = KPipeline(
                lang_code="a",
                repo_id=os.getenv("KOKORO_MODEL", "hexgrad/Kokoro-82M"),
                device=os.getenv("KOKORO_DEVICE", "cuda"),
            )

    def synthesize(self, text: str, voice: str, seed: int) -> tuple[np.ndarray, Path]:
        payload = json.dumps({"model": "hexgrad/Kokoro-82M", "text": text, "voice": voice, "speed": 1.0, "seed": seed}, sort_keys=True)
        key = hashlib.sha256(payload.encode()).hexdigest()
        path = self.cache / f"{key}.wav"
        if path.exists():
            audio, rate = sf.read(path, dtype="float32")
            if rate != SAMPLE_RATE:
                raise ValueError(f"cached Kokoro audio has unexpected rate {rate}")
            return np.asarray(audio, dtype=np.float32).reshape(-1), path
        self.load()
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        chunks = [np.asarray(item.audio, dtype=np.float32).reshape(-1) for item in self.pipeline(text, voice=voice, speed=1.0)]
        if not chunks:
            raise RuntimeError("Kokoro returned no audio")
        audio = np.concatenate(chunks)
        path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(path, audio, SAMPLE_RATE, subtype="PCM_16")
        return audio, path


def build_case(record: dict, dialogue: dict, templates: list[dict], synth: KokoroSynth) -> dict:
    category = record["class_label"]
    user_text, agent_text = dialogue["patient_text"], dialogue["agent_text"]
    user_audio, user_cache = synth.synthesize(user_text, record["patient_voice"], record["seed"] + 1000)
    clean_agent, agent_cache = synth.synthesize(agent_text, record["agent_voice"], record["seed"])
    transcript = [{"speaker": "user", "text": user_text}, {"speaker": "agent", "text": agent_text}]
    tool_events: list[dict] = []
    incident = None
    params: dict[str, Any] = {}
    gap = 0.7

    if category == "normal":
        agent_variant = clean_agent
        method = "unchanged"
    elif category == "word_repetition_loop":
        word = dialogue["repeat_word"]
        transformed = repeat_word(agent_text, word, 5)
        agent_variant, _ = synth.synthesize(transformed, record["agent_voice"], record["seed"] + 2000)
        transcript[1]["text"] = transformed
        method = "text_word_repetition"
        params = {"word": word, "count": 5}
    elif category == "phrase_repetition_loop":
        transformed = f"{agent_text} {agent_text}"
        agent_variant, _ = synth.synthesize(transformed, record["agent_voice"], record["seed"] + 3000)
        transcript[1]["text"] = transformed
        method = "text_phrase_duplication"
        params = {"count": 2}
    elif category == "long_intra_utterance_pause":
        agent_variant, pause_start, pause_end = insert_silence_at_boundary(clean_agent, 3.5)
        method = "waveform_silence_insertion"
        params = {"pause_sec": 3.5, "boundary_method": "minimum_rms_near_midpoint"}
    elif category == "dead_air_before_response":
        agent_variant = clean_agent
        gap = 5.0
        method = "waveform_turn_delay"
        params = {"gap_sec": 5.0}
    elif category == "truncated_response":
        original_duration = len(clean_agent) / SAMPLE_RATE
        agent_variant, cut = truncate_with_fade(clean_agent, 0.6, 5.0)
        transcript[1] = {"speaker": "agent", "expected_text": agent_text, "text": None, "status": "requires_asr"}
        method = "waveform_truncation"
        params = {"retained_fraction": 0.6, "fade_ms": 5.0}
    elif category == "talking_over_user":
        agent_variant = clean_agent * (10 ** (-6 / 20))
        method = "waveform_overlap"
        params = {"overlap_sec": 1.0, "agent_gain_db": -6.0}
    elif category == "tool_failure_loop":
        template = templates[(record["seed"] - 10_000) % len(templates)]
        failure_text = template["agent_failure_text"]
        failure_audio, _ = synth.synthesize(failure_text, record["agent_voice"], record["seed"] + 4000)
        segments = [("user", user_audio)] + [("agent", failure_audio)] * 3
        user_track, agent_track, mixed, turns = concatenate_segments(segments, gap_sec=0.7)
        transcript = [{"speaker": "user", "text": user_text}] + [{"speaker": "agent", "text": failure_text}] * 3
        fingerprint = hashlib.sha256(f"{record['dialogue_id']}:same-request".encode()).hexdigest()[:16]
        for attempt, turn in enumerate([item for item in turns if item["speaker"] == "agent"], 1):
            tool_events.append({
                "timestamp_sec": turn["start_sec"], "tool": dialogue["expected_tool_action"], "attempt": attempt,
                "request_fingerprint": fingerprint, "result": template["result"],
            })
        incident = {"start_sec": turns[2]["start_sec"], "end_sec": turns[-1]["end_sec"], "evidence": "three equivalent failed tool attempts"}
        method = "mock_tool_failure_loop"
        params = {"template_id": template["template_id"], "attempts": 3, "result": template["result"]}
        return {
            "tracks": (user_track, agent_track, mixed), "turns": turns, "transcript": transcript, "tool_events": tool_events,
            "incident": incident, "method": method, "params": params, "source_cache": [str(user_cache), str(agent_cache)],
        }
    else:
        raise ValueError(f"unsupported category {category}")

    if category == "talking_over_user":
        agent_start = max(0.0, len(user_audio) / SAMPLE_RATE - 1.0)
    else:
        agent_start = len(user_audio) / SAMPLE_RATE + gap
    user_track, agent_track, mixed = align_tracks(user_audio, agent_variant, agent_start)
    turns = [
        {"speaker": "user", "start_sec": 0.0, "end_sec": len(user_audio) / SAMPLE_RATE},
        {"speaker": "agent", "start_sec": agent_start, "end_sec": agent_start + len(agent_variant) / SAMPLE_RATE},
    ]
    if category == "word_repetition_loop":
        incident = {"start_sec": agent_start, "end_sec": turns[1]["end_sec"], "evidence": f"{dialogue['repeat_word']} repeated five times"}
    elif category == "phrase_repetition_loop":
        midpoint = agent_start + len(agent_variant) / SAMPLE_RATE / 2
        incident = {"start_sec": midpoint, "end_sec": turns[1]["end_sec"], "evidence": "full agent response duplicated"}
    elif category == "long_intra_utterance_pause":
        incident = {"start_sec": agent_start + pause_start, "end_sec": agent_start + pause_end, "evidence": "3.5 seconds of inserted zeros"}
    elif category == "dead_air_before_response":
        incident = {"start_sec": turns[0]["end_sec"], "end_sec": agent_start, "evidence": "5 seconds of dead air"}
    elif category == "truncated_response":
        incident = {"start_sec": agent_start + cut / SAMPLE_RATE, "end_sec": agent_start + original_duration, "evidence": "only 60 percent retained"}
    elif category == "talking_over_user":
        incident = {"start_sec": agent_start, "end_sec": turns[0]["end_sec"], "evidence": "agent begins one second before user ends"}
    return {
        "tracks": (user_track, agent_track, mixed), "turns": turns, "transcript": transcript, "tool_events": tool_events,
        "incident": incident, "method": method, "params": params, "source_cache": [str(user_cache), str(agent_cache)],
    }


def generate_command(dataset_root: Path, limit: int | None = None) -> int:
    manifest_path = dataset_root / "manifest.jsonl"
    approved_path = dataset_root / "approved_dialogues.json"
    if not manifest_path.exists() or not approved_path.exists():
        raise SystemExit("manifest or approved dialogues missing; run gate and plan first")
    manifest = read_jsonl(manifest_path)
    approved_payload = json.loads(approved_path.read_text(encoding="utf-8"))
    dialogues = {item["dialogue_id"]: item for item in approved_payload["dialogues"]}
    pending = [item for item in manifest if not (dataset_root / "cases" / item["clip_id"] / "metadata.json").exists()]
    if limit is not None:
        pending = pending[:limit]
    synth = KokoroSynth(dataset_root)
    stage_event(dataset_root, "generation", "started", pending=len(pending))
    for index, record in enumerate(pending, 1):
        case_dir = dataset_root / "cases" / record["clip_id"]
        built = build_case(record, dialogues[record["dialogue_id"]], approved_payload["tool_failure_templates"], synth)
        user_track, agent_track, mixed = built["tracks"]
        case_dir.mkdir(parents=True, exist_ok=True)
        sf.write(case_dir / "user.wav", user_track, SAMPLE_RATE, subtype="PCM_16")
        sf.write(case_dir / "agent.wav", agent_track, SAMPLE_RATE, subtype="PCM_16")
        sf.write(case_dir / "mixed.wav", mixed, SAMPLE_RATE, subtype="PCM_16")
        write_json(case_dir / "transcript.json", built["transcript"])
        write_json(case_dir / "turns.json", built["turns"])
        write_jsonl(case_dir / "tool_events.jsonl", built["tool_events"])
        metadata = {
            **record,
            "status": "generated",
            "tts_model": os.getenv("KOKORO_MODEL", "hexgrad/Kokoro-82M"),
            "generation": {"method": built["method"], "parameters": built["params"]},
            "incident": built["incident"],
            "audio": {"user": audio_stats(user_track), "agent": audio_stats(agent_track), "mixed": audio_stats(mixed)},
            "source_cache": [str(Path(path).relative_to(dataset_root)) for path in built["source_cache"]],
            "validation_status": "pending_automated_audit",
        }
        write_json(case_dir / "metadata.json", metadata)
        record.update(status="generated", case_path=str(case_dir.relative_to(dataset_root)))
        stage_event(dataset_root, "generation", "clip_generated", clip_id=record["clip_id"], class_label=record["class_label"])
        print(f"[{index}/{len(pending)}] {record['clip_id']} {metadata['audio']['mixed']['duration_sec']:.3f}s", flush=True)
    write_jsonl(manifest_path, manifest)
    stage_event(dataset_root, "generation", "completed", generated=len(pending))
    return len(pending)


def expected_transcript(case_dir: Path, metadata: dict, speaker: str | None = None) -> str:
    transcript = json.loads((case_dir / "transcript.json").read_text(encoding="utf-8"))
    pieces = []
    for item in transcript:
        if speaker and item.get("speaker") != speaker:
            continue
        pieces.append(item.get("text") or item.get("expected_text") or "")
    return " ".join(pieces)


def local_audit(case_dir: Path, metadata: dict, asr: dict) -> dict:
    category = metadata["class_label"]
    mixed, rate = sf.read(case_dir / "mixed.wav", dtype="float32")
    user, _ = sf.read(case_dir / "user.wav", dtype="float32")
    agent, _ = sf.read(case_dir / "agent.wav", dtype="float32")
    turns = json.loads((case_dir / "turns.json").read_text(encoding="utf-8"))
    events = read_jsonl(case_dir / "tool_events.jsonl")
    expected = expected_transcript(case_dir, metadata, speaker="agent")
    sim = similarity(expected, asr["text"])
    reasons = []
    evidence: dict[str, Any] = {
        "asr_similarity": round(sim, 4),
        "duration_sec": round(len(mixed) / rate, 3),
        "rms": round(float(librosa.feature.rms(y=np.asarray(mixed, dtype=np.float32))[0].mean()), 6),
        "peak": round(float(np.max(np.abs(mixed))), 6),
        "asr_text": asr["text"],
    }
    required = ["mixed.wav", "user.wav", "agent.wav", "transcript.json", "turns.json", "tool_events.jsonl", "metadata.json"]
    missing = [name for name in required if not (case_dir / name).exists()]
    if missing:
        reasons.append("missing files: " + ", ".join(missing))
    if rate != SAMPLE_RATE or np.asarray(mixed).ndim != 1 or not len(mixed):
        reasons.append("invalid mixed audio structure")
    if evidence["peak"] >= 1.0 or evidence["rms"] <= 0.001:
        reasons.append("invalid signal level")

    incident = metadata.get("incident")
    if category == "normal":
        if sim < 0.62:
            reasons.append("normal transcript similarity below 0.62")
    elif category == "word_repetition_loop":
        word = metadata["generation"]["parameters"]["word"].lower()
        count = normalize_text(asr["text"]).split().count(word)
        evidence["asr_repeat_count"] = count
        if count < 3:
            reasons.append("ASR did not preserve at least three repeated words")
    elif category == "phrase_repetition_loop":
        agent_text = json.loads((case_dir / "transcript.json").read_text(encoding="utf-8"))[1]["text"]
        half = len(normalize_text(agent_text).split()) // 2
        tokens = normalize_text(agent_text).split()
        duplicate_similarity = difflib.SequenceMatcher(None, tokens[:half], tokens[half:]).ratio() if half else 0
        evidence["expected_duplicate_similarity"] = round(duplicate_similarity, 4)
        if duplicate_similarity < 0.9 or sim < 0.58:
            reasons.append("phrase duplication evidence is insufficient")
    elif category == "long_intra_utterance_pause":
        start, finish = incident["start_sec"], incident["end_sec"]
        segment = np.asarray(agent)[round(start * rate) : round(finish * rate)]
        zero_ratio = float(np.mean(np.abs(segment) < 1e-5)) if len(segment) else 0
        evidence.update(pause_duration_sec=round(finish - start, 3), pause_zero_ratio=round(zero_ratio, 4))
        if abs((finish - start) - 3.5) > 0.03 or zero_ratio < 0.99:
            reasons.append("inserted pause does not match 3.5 seconds of silence")
    elif category == "dead_air_before_response":
        gap = turns[1]["start_sec"] - turns[0]["end_sec"]
        evidence["measured_gap_sec"] = round(gap, 4)
        if abs(gap - 5.0) > 0.03:
            reasons.append("inter-turn gap does not match five seconds")
    elif category == "truncated_response":
        retained = metadata["generation"]["parameters"]["retained_fraction"]
        evidence["retained_fraction"] = retained
        if abs(retained - 0.6) > 0.001 or sim > 0.96:
            reasons.append("truncation evidence is inconsistent")
    elif category == "talking_over_user":
        overlap = turns[0]["end_sec"] - turns[1]["start_sec"]
        evidence["measured_overlap_sec"] = round(overlap, 4)
        if abs(overlap - 1.0) > 0.03:
            reasons.append("speaker overlap does not match one second")
    elif category == "tool_failure_loop":
        fingerprints = {item.get("request_fingerprint") for item in events}
        results = {item.get("result") for item in events}
        evidence.update(tool_attempts=len(events), request_fingerprints=len(fingerprints), tool_results=sorted(results))
        if len(events) != 3 or len(fingerprints) != 1 or len(results) != 1:
            reasons.append("tool loop telemetry is inconsistent")
    return {"verdict": "pass" if not reasons else "flag", "reasons": reasons, "evidence": evidence}


def transcribe_audio(model: Any, path: Path) -> dict:
    audio, rate = sf.read(path, dtype="float32")
    values = np.asarray(audio, dtype=np.float32).reshape(-1)
    active = np.flatnonzero(np.abs(values) > 1e-5)
    if len(active):
        margin = round(0.1 * rate)
        values = values[max(0, active[0] - margin) : min(len(values), active[-1] + margin + 1)]
    values = librosa.resample(values, orig_sr=rate, target_sr=WHISPER_RATE)
    result = model.transcribe(
        values,
        language="en",
        task="transcribe",
        word_timestamps=True,
        condition_on_previous_text=False,
        fp16=True,
        verbose=None,
    )
    words = []
    for segment in result.get("segments", []):
        for word in segment.get("words", []):
            words.append({"word": word.get("word", "").strip(), "start": word.get("start"), "end": word.get("end"), "probability": word.get("probability")})
    return {"text": result.get("text", "").strip(), "words": words, "model": os.getenv("WHISPER_MODEL", "small.en")}


def qwen_audit_batches(items: list[dict], batch_size: int = 5, partial_path: Path | None = None) -> dict[str, dict]:
    decisions: dict[str, dict] = {}
    if partial_path and partial_path.exists():
        decisions = {item["clip_id"]: item for item in read_jsonl(partial_path)}
    for offset in range(0, len(items), batch_size):
        batch = items[offset : offset + batch_size]
        unresolved = [item for item in batch if item["clip_id"] not in decisions]
        for _attempt in range(2):
            if not unresolved:
                break
            prompt = (
                "/no_think\nAudit these generated clips using only the supplied evidence. Confirm whether evidence matches the intended label. "
                "A local deterministic flag must remain a flag. Return JSON with key 'results'; each result contains clip_id, "
                "verdict ('pass' or 'flag'), and reasons (array). Return one result for every supplied clip.\n\n"
                + json.dumps(unresolved, ensure_ascii=False)
            )
            try:
                response = ollama_json(prompt)
            except (ValueError, json.JSONDecodeError):
                response = {"results": []}
                for item in unresolved:
                    single_prompt = (
                        "/no_think\nAudit this generated clip using only the supplied evidence. Return JSON with key "
                        "'results' containing exactly one object with clip_id, verdict ('pass' or 'flag'), and reasons (array).\n\n"
                        + json.dumps([item], ensure_ascii=False)
                    )
                    try:
                        single = ollama_json(single_prompt)
                        response["results"].extend(single.get("results", []))
                    except (ValueError, json.JSONDecodeError):
                        response["results"].append({"clip_id": item["clip_id"], "verdict": "flag", "reasons": ["Qwen returned invalid JSON twice"]})
            for result in response.get("results", []):
                if result.get("clip_id"):
                    decisions[result["clip_id"]] = result
            if partial_path:
                write_jsonl(partial_path, list(decisions.values()))
            unresolved = [item for item in unresolved if item["clip_id"] not in decisions]
        print(f"Qwen audit batch {offset // batch_size + 1}/{math.ceil(len(items) / batch_size)}", flush=True)
    return decisions


def audit_command(dataset_root: Path, limit: int | None = None) -> dict:
    manifest = read_jsonl(dataset_root / "manifest.jsonl")
    pending = []
    for record in manifest:
        case_dir = dataset_root / "cases" / record["clip_id"]
        audit_path = case_dir / "audit.json"
        audit_is_current = False
        if audit_path.exists():
            audit_is_current = "whisper_agent" in json.loads(audit_path.read_text(encoding="utf-8"))
        if (case_dir / "metadata.json").exists() and (
            not audit_is_current or not (case_dir / "agent_asr.json").exists()
        ):
            pending.append(record)
    if limit is not None:
        pending = pending[:limit]
    if pending:
        import torch
        import whisper

        model_name = os.getenv("WHISPER_MODEL", "small.en")
        stage_event(dataset_root, "automated_audit", "started", pending=len(pending), whisper_model=model_name)
        needs_asr = any(not (dataset_root / "cases" / item["clip_id"] / "agent_asr.json").exists() for item in pending)
        model = whisper.load_model(model_name, device="cuda", download_root=str(ROOT / ".cache" / "whisper")) if needs_asr else None
        audit_inputs = []
        local_results = {}
        asr_results = {}
        for index, record in enumerate(pending, 1):
            case_dir = dataset_root / "cases" / record["clip_id"]
            metadata = json.loads((case_dir / "metadata.json").read_text(encoding="utf-8"))
            asr_path = case_dir / "agent_asr.json"
            local_path = case_dir / "agent_signal_and_label_audit.json"
            if asr_path.exists():
                asr = json.loads(asr_path.read_text(encoding="utf-8"))
            else:
                if model is None:
                    raise RuntimeError("Whisper model is unavailable for a missing ASR checkpoint")
                asr = transcribe_audio(model, case_dir / "agent.wav")
                write_json(asr_path, asr)
            if local_path.exists():
                local = json.loads(local_path.read_text(encoding="utf-8"))
            else:
                local = local_audit(case_dir, metadata, asr)
                write_json(local_path, local)
            asr_results[record["clip_id"]] = asr
            local_results[record["clip_id"]] = local
            audit_inputs.append({"clip_id": record["clip_id"], "class_label": record["class_label"], "local_verdict": local["verdict"], "local_reasons": local["reasons"], "evidence": local["evidence"]})
            print(f"Whisper audit [{index}/{len(pending)}] {record['clip_id']}", flush=True)
        if model is not None:
            del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if os.getenv("SKIP_QWEN_AUDIT") == "1":
            counts = Counter(item["verdict"] for item in local_results.values())
            result = {"prepared": len(pending), "local_pass": counts["pass"], "local_flag": counts["flag"]}
            print(json.dumps(result, indent=2))
            stage_event(dataset_root, "automated_audit", "evidence_prepared", **result)
            return result
        qwen_results = qwen_audit_batches(audit_inputs, partial_path=dataset_root / "qwen_agent_audit_partial.jsonl")
        for record in pending:
            clip_id = record["clip_id"]
            case_dir = dataset_root / "cases" / clip_id
            qwen = qwen_results.get(clip_id, {"verdict": "flag", "reasons": ["missing Qwen audit result"]})
            local = local_results[clip_id]
            final = "pass" if local["verdict"] == "pass" and qwen.get("verdict") == "pass" else "flag"
            audit = {
                "clip_id": clip_id,
                "class_label": record["class_label"],
                "whisper_agent": asr_results[clip_id],
                "signal_and_label_audit": local,
                "qwen_audit": qwen,
                "verdict": final,
                "audited_at": now(),
            }
            write_json(case_dir / "audit.json", audit)
            metadata = json.loads((case_dir / "metadata.json").read_text(encoding="utf-8"))
            metadata["validation_status"] = "accepted" if final == "pass" else "flagged_automated_audit"
            write_json(case_dir / "metadata.json", metadata)
            record["status"] = "accepted" if final == "pass" else "flagged"
            stage_event(dataset_root, "automated_audit", "clip_audited", clip_id=clip_id, verdict=final)
        write_jsonl(dataset_root / "manifest.jsonl", manifest)
        stage_event(dataset_root, "automated_audit", "completed", audited=len(pending))
    accepted, flagged = [], []
    for record in manifest:
        audit_path = dataset_root / "cases" / record["clip_id"] / "audit.json"
        if audit_path.exists():
            audit = json.loads(audit_path.read_text(encoding="utf-8"))
            target = accepted if audit["verdict"] == "pass" else flagged
            target.append({**record, "audit_path": str(audit_path.relative_to(dataset_root))})
    write_jsonl(dataset_root / "accepted_manifest.jsonl", accepted)
    write_jsonl(dataset_root / "flagged_manifest.jsonl", flagged)
    result = {"accepted": len(accepted), "flagged": len(flagged), "unaudited": len(manifest) - len(accepted) - len(flagged)}
    print(json.dumps(result, indent=2))
    return result


def report_command(dataset_root: Path) -> Path:
    manifest = read_jsonl(dataset_root / "manifest.jsonl")
    statuses = Counter(item.get("status", "unknown") for item in manifest)
    by_class = []
    for category in CATEGORIES:
        subset = [item for item in manifest if item["class_label"] == category]
        by_class.append((category, len(subset), sum(item.get("status") == "accepted" for item in subset), sum(item.get("status") == "flagged" for item in subset)))
    report = dataset_root / "experiment_summary.md"
    lines = [
        "# Staged eight-class voice-agent experiment", "",
        f"- Planned clips: {len(manifest)}",
        f"- Accepted clips: {statuses['accepted']}",
        f"- Automatically flagged clips: {statuses['flagged']}",
        f"- Generated but unaudited: {statuses['generated']}",
        f"- TTS: `{os.getenv('KOKORO_MODEL', 'hexgrad/Kokoro-82M')}`",
        f"- ASR: `{os.getenv('WHISPER_MODEL', 'small.en')}`",
        f"- Local auditor: `{os.getenv('OLLAMA_MODEL', 'qwen3.8:27b-q5')}`", "",
        "Human review is not part of this experiment. Automated passes are accepted; flags are retained and excluded.", "",
        "| Class | Planned | Accepted | Flagged |", "|---|---:|---:|---:|",
    ]
    lines.extend(f"| `{category}` | {planned} | {accepted} | {flagged} |" for category, planned, accepted, flagged in by_class)
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(report)
    return report


def run_command(dataset_root: Path, smoke: int | None = None) -> None:
    if not (dataset_root / "approved_dialogues.json").exists():
        gate_command(dataset_root)
    if not (dataset_root / "manifest.jsonl").exists():
        plan_command(dataset_root)
    generate_command(dataset_root, smoke)
    audit_command(dataset_root, smoke)
    report_command(dataset_root)


def main() -> None:
    load_env()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_ROOT)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("gate")
    subparsers.add_parser("plan")
    generate_parser = subparsers.add_parser("generate")
    generate_parser.add_argument("--limit", type=int)
    audit_parser = subparsers.add_parser("audit")
    audit_parser.add_argument("--limit", type=int)
    subparsers.add_parser("report")
    run_parser = subparsers.add_parser("run")
    run_parser.add_argument("--smoke", type=int)
    args = parser.parse_args()
    dataset_root = args.dataset_root.resolve()
    dataset_root.mkdir(parents=True, exist_ok=True)
    if args.command == "gate":
        gate_command(dataset_root)
    elif args.command == "plan":
        plan_command(dataset_root)
    elif args.command == "generate":
        generate_command(dataset_root, args.limit)
    elif args.command == "audit":
        audit_command(dataset_root, args.limit)
    elif args.command == "report":
        report_command(dataset_root)
    else:
        run_command(dataset_root, args.smoke)


if __name__ == "__main__":
    main()
