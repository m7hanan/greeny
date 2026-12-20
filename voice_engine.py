"""Real-Time Streaming Voice Engine (Silero VAD CPU + Auto GPU/CPU Whisper + DC-Blocked PipeWire).

Architecture:
- CPU Silero VAD (0.07 ms/frame) on exact 512-sample (32ms @ 16kHz) buffered chunks with
  remainder carry-over + 320ms pre-roll ring buffer + hardware DC-offset removal.
- Streaming partial decodes on NVIDIA CUDA (`small`, `int8_float16`) or CPU (`base`, `int8`)
  passing float32 numpy arrays directly in RAM (zero file I/O).
- Single in-flight decode slot + 1 replaceable pending partial + instant Final preemption.
- Adaptive endpoint silence: 220ms for complete reversible commands, 620ms for multi-word phrases.
- Independent zero-wait spoken STOP hook + optional "Hey Greeny" wake-word mode.
- Optional non-blocking Deep Male Neural TTS (disabled by default; English / Tamil / Tanglish).
"""

from __future__ import annotations

import asyncio
from collections import Counter, deque
import io
import math
import re
import shutil
import struct
import subprocess
import threading
import time
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from config import AUDIO_DIR, GreenyConfig

# Clean neutral app/UI noun biasing ONLY — NEVER include 'stop', 'cancel', 'niruththu', 'நிறுத்து',
# or 'close/மூடு' in initial_prompt so Whisper can NEVER hallucinate STOP/close out of silence!
BASE_COMMAND_PROMPT = (
    "Greeny, Chrome, Chromium, YouTube, Terminal, Desktop, Files, VS Code, Gmail, Settings, Plugins, Tab."
)

WAKE_WORD_RE = re.compile(
    r"^(?:(?:hey|hi|ok|okay|yo)\s+)?green(?:y|ie|i)\b[,:!\s]*",
    flags=re.IGNORECASE,
)


def has_wake_word(text: str) -> bool:
    """Return True if the utterance begins with 'Greeny' or 'Hey Greeny'."""
    return bool(WAKE_WORD_RE.match((text or "").strip()))


def strip_wake_word(text: str) -> str:
    """Strip an optional leading 'Hey Greeny' / 'Greeny' wake word."""
    return WAKE_WORD_RE.sub("", (text or "").strip()).strip()

# Lone filler / thinking-pause / Whisper silence-hallucination phrases that must NEVER execute or interrupt AI turns
_FILLER_EXACT = {
    ".", "..", "...", "okay", "ok", "okey", "k", "yeah", "yea", "yep", "yes", "ya",
    "hmm", "hm", "uh", "um", "ah", "oh", "eh", "mm", "mhm",
    "hello", "hi", "hey", "bye", "thank you", "thanks", "you", "so", "and", "the",
    "now", "okay now", "ok now", "alright now", "right now", "okay wait", "ok wait",
    "wait", "wait a second", "one second", "hold on", "let me see", "well", "alright",
    "greeny", "hey greeny", "hi greeny", "ok greeny", "okay greeny",
    "thanks for watching", "thank you for watching", "subscribe", "subtitles by",
    "ஓகே", "சரி", "ஆமா", "ஹலோ", "ஹாய்", "ம்ம்",
}

_PROMPT_ECHO_TOKENS = {"chrome", "chromium", "youtube", "terminal", "desktop", "files", "vscode", "gmail", "settings", "plugins"}
_STRAY_SCRIPT_RE = re.compile(r"[\u0600-\u06FF\u0900-\u097F\u0400-\u04FF\u4E00-\u9FFF]")


def is_hallucination_or_filler(text: str) -> bool:
    """Return True if transcript is Whisper repetition loop, prompt echo, stray script, or bare filler."""
    raw = (text or "").strip()
    if not raw:
        return True

    # Strip punctuation for clean checks
    cleaned = re.sub(r"[,.;:!?…\"'`~()\[\]{}\-_/\\]+", " ", raw).strip()
    low = re.sub(r"\s+", " ", cleaned.lower()).strip()
    if not low or len(low) <= 1:
        return True

    # Reject pure numbers / timestamps like "3", "10 15", "2 10"
    if re.fullmatch(r"[\d\s]+", low):
        return True

    # Reject lone fillers / Whisper silence hallucinations ("Okay.", "Yeah.", "Hello.", "Thank you.")
    if low in _FILLER_EXACT:
        return True

    # Reject stray Arabic/Urdu/Devanagari/CJK scripts emitted when Whisper hallucinates on Tamil noise
    if _STRAY_SCRIPT_RE.search(raw):
        return True

    words = low.split()
    if not words:
        return True

    # Reject repetition loops ("2-10, 2-10, 2-10...", "குப்பு, குப்பு, குப்பு...", "Yurike, Yurike...")
    if len(words) >= 3:
        # 3+ identical consecutive words
        consec = 1
        for i in range(1, len(words)):
            if words[i] == words[i - 1]:
                consec += 1
                if consec >= 3:
                    return True
            else:
                consec = 1
        # Dominant repeated token (>=3 occurrences AND >=55% of all tokens)
        top_word, top_cnt = Counter(words).most_common(1)[0]
        if top_cnt >= 3 and (top_cnt / len(words)) >= 0.55:
            return True
        # Repeating 2-word loop ("2 10 2 10 2 10")
        if len(words) >= 6:
            bigrams = [f"{words[i]} {words[i + 1]}" for i in range(len(words) - 1)]
            _, bg_cnt = Counter(bigrams).most_common(1)[0]
            if bg_cnt >= 3:
                return True

    # Reject Whisper echoing our own BASE_COMMAND_PROMPT noun list
    if len(words) >= 4:
        prompt_hits = sum(1 for w in words if w in _PROMPT_ECHO_TOKENS)
        if prompt_hits >= 4 and (prompt_hits / len(words)) >= 0.7:
            return True

    return False

_USER_SPEAK_TRIGGERS = (
    "voice la", "pesu", "sollu", "sollunga", "explain", "tell me", "speak",
    "read ", "padi", "evlo", "enna ", "enna?", "epdi", "eppadi", "yaaru",
    "what is", "what's", "how much", "how many", "சொல்லு", "பேசு", "என்ன",
    "எவ்வளவு", "எப்படி", "படி", "விளக்கு", "மணி", "தேதி",
)

_DOUBT_INDICATORS = (
    "?", "doubt", "clarif", "which one", "confirm", "ethu ", "entha ",
    "puriyala", "theriyala", "mudiyala", "couldn't find", "blocked", "error",
    "கன்ஃபர்ம்", "புரியல", "எது",
)


def should_speak_reply(
    user_text: str,
    reply_text: str,
    tts_enabled: bool = False,
    tts_mode: str = "off",
    explicit_flag: bool | None = None,
) -> bool:
    if not tts_enabled or tts_mode == "off":
        return False
    if tts_mode == "always":
        return True
    if explicit_flag is True:
        return True
    u_low = (user_text or "").lower().strip()
    if any(t in u_low for t in _USER_SPEAK_TRIGGERS):
        return True
    r_low = (reply_text or "").lower().strip()
    if any(d in r_low for d in _DOUBT_INDICATORS):
        return True
    return False


@dataclass
class StreamingTranscriptEvent:
    text: str
    is_final: bool
    utterance_id: int
    speech_start_ts: float
    last_speech_ts: float
    endpoint_ts: float
    decoded_ts: float
    decode_ms: float
    audio_f32: np.ndarray | None = None
    avg_logprob: float = 0.0
    voiced_ms: float = 0.0


class StatefulSileroVAD:
    """True stateful 32ms streaming wrapper around Silero VAD v6 ONNX.

    Preserves LSTM hidden state (h, c) and 64-sample context across 512-sample frames!
    (faster_whisper.vad.SileroVADModel.__call__ resets h/c/context every call, which breaks
    frame-by-frame streaming — calling session.run directly preserves full temporal memory!)
    """

    def __init__(self, vad_model) -> None:
        self.session = vad_model.session
        self.reset()

    def reset(self) -> None:
        self.h = np.zeros((1, 1, 128), dtype=np.float32)
        self.c = np.zeros((1, 1, 128), dtype=np.float32)
        self.context = np.zeros(64, dtype=np.float32)

    def step(self, frame_512: np.ndarray) -> float:
        inp = np.concatenate([self.context, frame_512]).reshape(1, 576).astype(np.float32)
        self.context = frame_512[-64:].copy()
        out, self.h, self.c = self.session.run(None, {"input": inp, "h": self.h, "c": self.c})
        return float(out.reshape(-1)[0])


class VoiceEngine:
    """Full-duplex Silero-VAD + RTX 2050 Streaming GPU Whisper voice engine."""

    VAD_SAMPLES = 512  # Exact 32ms @ 16kHz required by Silero VAD ONNX

    def __init__(
        self,
        config: GreenyConfig | None = None,
        dynamic_labels_provider: Callable[[], list[str]] | None = None,
        completeness_checker: Callable[[str], bool] | None = None,
    ) -> None:
        self.config = config or GreenyConfig.load()
        self.dynamic_labels_provider = dynamic_labels_provider
        self.completeness_checker = completeness_checker

        self._stop_event = threading.Event()
        self._user_mute_event = threading.Event()
        self._tts_playing_event = threading.Event()
        self._final_pending_event = threading.Event()  # Signals ScreenWatcher to defer OCR!

        self._record_proc: subprocess.Popen | None = None
        self._tts_proc: subprocess.Popen | None = None
        self._tts_lock = threading.Lock()

        # Silero VAD & Whisper CUDA singletons
        self._vad_model = None
        self._whisper_model = None
        self._whisper_device = "cuda"
        self._whisper_lock = threading.Lock()

        # Single in-flight GPU slot + 1 replaceable pending job (Final always preempts Partial!)
        self._gpu_cond = threading.Condition()
        self._pending_job: dict | None = None
        self._latest_partial_text: str = ""
        self._utterance_counter = 0

    @property
    def is_final_decode_pending(self) -> bool:
        """True while speech is finishing/decoding final -> ScreenWatcher defers new OCR jobs!"""
        return self._final_pending_event.is_set()

    # ------------------------------------------------------------------
    # Warmup & Model Loading (GPU Priority for Speech!)
    # ------------------------------------------------------------------
    def warmup_models(self) -> str:
        """Pre-load Silero VAD (CPU) + faster-whisper (RTX 2050 CUDA int8_float16) at startup."""
        self._get_vad()
        if self.config.stt_engine in ("hybrid_cuda", "whisper_cuda", "auto"):
            m = self._get_whisper()
            # Run one tiny silent warmup pass so CUDA kernels compile at boot, not on command #1!
            dummy = np.zeros(16000, dtype=np.float32)
            with self._whisper_lock:
                list(m.transcribe(dummy, language=self.config.whisper_language or None, beam_size=1, temperature=0.0, vad_filter=False)[0])
            lang_tag = (self.config.whisper_language or "auto").upper()
            tag = f"Greeny hybrid(GPU+{lang_tag})" if self.config.stt_engine == "hybrid_cuda" else f"Greeny whisper-{self.config.whisper_model}({lang_tag})"
            return f"{tag} [{self._whisper_device}]"
        return f"Greeny google-stt ({self.config.language})"

    def _get_vad(self):
        if self._vad_model is None:
            from faster_whisper.vad import get_vad_model

            self._vad_model = get_vad_model()
        return self._vad_model

    def _get_whisper(self):
        with self._whisper_lock:
            if self._whisper_model is None:
                from faster_whisper import WhisperModel

                device = "cpu"
                compute_type = "int8"
                try:
                    import ctranslate2

                    if ctranslate2.get_cuda_device_count() > 0:
                        device = "cuda"
                        compute_type = "int8_float16"
                except Exception:
                    pass

                # Auto-select best Whisper model for user's hardware (small on GPU, fast base on CPU!)
                model_name = self.config.whisper_model
                if not model_name or model_name == "auto":
                    model_name = "small" if device == "cuda" else "base"

                try:
                    self._whisper_model = WhisperModel(
                        model_name,
                        device=device,
                        compute_type=compute_type,
                    )
                    self._whisper_device = f"{model_name}@{device}/{compute_type}"
                except Exception:
                    fallback_model = "base" if model_name == "small" else model_name
                    self._whisper_model = WhisperModel(
                        fallback_model,
                        device="cpu",
                        compute_type="int8",
                    )
                    self._whisper_device = f"{fallback_model}@cpu/int8"
            return self._whisper_model

    def _build_initial_prompt(self) -> str:
        """Combine neutral app noun vocabulary + top 6 live tab labels (NEVER includes STOP/close words!)."""
        if self.dynamic_labels_provider:
            try:
                labels = [
                    l.strip()
                    for l in self.dynamic_labels_provider()[:6]
                    if 2 <= len(l.strip()) <= 24 and l.strip().isascii()
                ]
                if labels:
                    return BASE_COMMAND_PROMPT + " " + ", ".join(labels) + "."
            except Exception:
                pass
        return BASE_COMMAND_PROMPT

    def decode_float32_detailed(self, audio_f32: np.ndarray) -> tuple[str, float, float]:
        """Direct in-RAM GPU Whisper decode with strict anti-hallucination thresholds.

        Returns: (clean_text, decode_ms, avg_logprob)
        """
        t0 = time.monotonic()
        if len(audio_f32) < 1600:
            return "", 0.0, -5.0

        if self.config.stt_engine == "google":
            txt = self.refine_tamil_in_ram(audio_f32)
            return txt, (time.monotonic() - t0) * 1000.0, -0.1

        try:
            model = self._get_whisper()
            lang = self.config.whisper_language or None
            prompt = self._build_initial_prompt()
            with self._whisper_lock:
                segs, _info = model.transcribe(
                    audio_f32,
                    language=lang,
                    initial_prompt=prompt,
                    beam_size=1,
                    temperature=0.0,
                    condition_on_previous_text=False,
                    vad_filter=False,
                    without_timestamps=True,
                    no_speech_threshold=0.60,
                    log_prob_threshold=-0.85,
                    compression_ratio_threshold=1.8,
                    repetition_penalty=1.25,
                    no_repeat_ngram_size=3,
                )
                kept_texts: list[str] = []
                logprobs: list[float] = []
                for s in segs:
                    if getattr(s, "no_speech_prob", 0.0) > 0.65:
                        continue
                    t = s.text.strip()
                    if t:
                        kept_texts.append(t)
                        logprobs.append(float(getattr(s, "avg_logprob", -0.5)))
                text = " ".join(kept_texts).strip()
                avg_lp = (sum(logprobs) / len(logprobs)) if logprobs else -2.0

            dt_ms = (time.monotonic() - t0) * 1000.0
            if is_hallucination_or_filler(text):
                return "", dt_ms, avg_lp
            return text, dt_ms, avg_lp
        except Exception:
            dt_ms = (time.monotonic() - t0) * 1000.0
            if self.config.allow_online_stt_fallback:
                txt = self.refine_tamil_in_ram(audio_f32)
                return txt, (time.monotonic() - t0) * 1000.0, -0.2
            return "", dt_ms, -5.0

    def decode_float32_fast(self, audio_f32: np.ndarray) -> tuple[str, float]:
        """Compatibility wrapper returning (text, decode_ms)."""
        txt, dt_ms, _lp = self.decode_float32_detailed(audio_f32)
        return txt, dt_ms

    def refine_speech_in_ram(self, audio_f32: np.ndarray) -> str:
        """Zero-disk-I/O cloud speech refinement using configured language (default en-IN, or ta-IN)."""
        if len(audio_f32) < 2400:
            return ""
        try:
            import speech_recognition as sr

            pcm = np.clip(audio_f32 * 32767.0, -32768, 32767).astype(np.int16).tobytes()
            buf = io.BytesIO()
            with wave.open(buf, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(self.config.sample_rate)
                wf.writeframes(pcm)
            buf.seek(0)

            recognizer = sr.Recognizer()
            recognizer.operation_timeout = 3.5
            with sr.AudioFile(buf) as source:
                audio = recognizer.record(source)
            lang = self.config.language or "en-IN"
            txt = recognizer.recognize_google(audio, language=lang).strip()
            if is_hallucination_or_filler(txt):
                return ""
            return txt
        except Exception:
            return ""

    # Backward-compatible alias
    refine_tamil_in_ram = refine_speech_in_ram

    # ------------------------------------------------------------------
    # Instant Subtle Audio Ticks
    # ------------------------------------------------------------------
    @staticmethod
    def _write_tone_wav(path: Path, freq1: float, freq2: float | None = None, dur: float = 0.045) -> Path:
        if path.exists():
            return path
        sr = 16000
        n = int(sr * dur)
        samples = [
            int(5000 * math.sin(math.pi * i / n) * math.sin(2 * math.pi * (freq1 if (freq2 is None or i < n // 2) else freq2) * (i / sr)))
            for i in range(n)
        ]
        with wave.open(str(path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(struct.pack(f"<{n}h", *samples))
        return path

    def play_chime(self) -> None:
        if not self.config.sound_chime:
            return
        try:
            p = self._write_tone_wav(AUDIO_DIR / "chime_in.wav", 680.0, 920.0, 0.04)
            if shutil.which("paplay"):
                subprocess.Popen(["paplay", str(p)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception:
            pass

    def play_done_tick(self) -> None:
        if not self.config.sound_chime:
            return
        try:
            p = self._write_tone_wav(AUDIO_DIR / "chime_done.wav", 520.0, 780.0, 0.038)
            if shutil.which("paplay"):
                subprocess.Popen(["paplay", str(p)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Full-Duplex Streaming Silero-VAD + GPU Partial/Final Worker
    # ------------------------------------------------------------------
    def pause_listening(self) -> None:
        self._user_mute_event.set()

    def resume_listening(self) -> None:
        self._user_mute_event.clear()

    def is_paused(self) -> bool:
        return self._user_mute_event.is_set()

    def stop_recording(self) -> None:
        self._stop_event.set()
        with self._gpu_cond:
            self._gpu_cond.notify_all()
        proc = self._record_proc
        if proc and proc.poll() is None:
            try:
                proc.terminate()
            except Exception:
                pass

    def _enqueue_gpu_job(self, job: dict) -> None:
        """Single replaceable pending slot; Final ALWAYS preempts any pending Partial."""
        with self._gpu_cond:
            if self._pending_job is not None and self._pending_job["is_final"] and not job["is_final"]:
                # Never overwrite a waiting Final with a Partial!
                return
            self._pending_job = job
            self._gpu_cond.notify()

    def _gpu_decode_loop(
        self,
        on_partial: Callable[[StreamingTranscriptEvent], None] | None,
        on_final: Callable[[StreamingTranscriptEvent], None],
    ) -> None:
        while not self._stop_event.is_set():
            with self._gpu_cond:
                while self._pending_job is None and not self._stop_event.is_set():
                    self._gpu_cond.wait(timeout=0.3)
                if self._stop_event.is_set():
                    break
                job = self._pending_job
                self._pending_job = None

            if job is None:
                continue

            try:
                text, decode_ms, avg_lp = self.decode_float32_detailed(job["audio"])
                now = time.monotonic()
                voiced_ms = float(job.get("voiced_ms", 0.0))
                if not job["is_final"]:
                    if text:
                        self._latest_partial_text = text
                        if on_partial:
                            on_partial(
                                StreamingTranscriptEvent(
                                    text=text,
                                    is_final=False,
                                    utterance_id=job["utterance_id"],
                                    speech_start_ts=job["speech_start_ts"],
                                    last_speech_ts=job["last_speech_ts"],
                                    endpoint_ts=0.0,
                                    decoded_ts=now,
                                    decode_ms=decode_ms,
                                    avg_logprob=avg_lp,
                                    voiced_ms=voiced_ms,
                                )
                            )
                else:
                    self._final_pending_event.clear()
                    # If local GPU Whisper rejected garbled Tamil on a real spoken utterance (>=420ms voiced),
                    # recover crisp Tamil via in-RAM Google ta-IN in hybrid mode!
                    if (
                        not text
                        and voiced_ms >= 420.0
                        and self.config.stt_engine in ("hybrid_cuda", "auto")
                    ):
                        t_ref = time.monotonic()
                        text = self.refine_tamil_in_ram(job["audio"])
                        decode_ms += (time.monotonic() - t_ref) * 1000.0
                        now = time.monotonic()
                        avg_lp = -0.15 if text else avg_lp
                    if text:
                        ev_final = StreamingTranscriptEvent(
                            text=text,
                            is_final=True,
                            utterance_id=job["utterance_id"],
                            speech_start_ts=job["speech_start_ts"],
                            last_speech_ts=job["last_speech_ts"],
                            endpoint_ts=job["endpoint_ts"],
                            decoded_ts=now,
                            decode_ms=decode_ms,
                            audio_f32=job["audio"],
                            avg_logprob=avg_lp,
                            voiced_ms=voiced_ms,
                        )
                        # Dispatch final handling asynchronously so WhisperGPUWorker NEVER blocks!
                        threading.Thread(target=on_final, args=(ev_final,), daemon=True, name="FinalDispatch").start()
            except Exception:
                if job.get("is_final"):
                    self._final_pending_event.clear()

    @staticmethod
    def _build_capture_cmd(sr: int) -> list[str]:
        """Prefer native PipeWire/PulseAudio `parec` (30x cleaner SNR on AMD acp6x laptops!) over raw ALSA."""
        if shutil.which("parec"):
            return [
                "parec", "--raw", "--format=s16le", f"--rate={sr}", "--channels=1", "--latency-msec=40",
            ]
        return ["arecord", "-q", "-D", "pulse", "-f", "S16_LE", "-r", str(sr), "-c", "1", "-t", "raw"]

    def run_streaming_listener(
        self,
        on_final: Callable[[StreamingTranscriptEvent], None],
        on_partial: Callable[[StreamingTranscriptEvent], None] | None = None,
        on_level: Callable[[float], None] | None = None,
        on_speech_state: Callable[[bool], None] | None = None,
    ) -> None:
        """Continuous full-duplex 32ms Stateful Silero-VAD + DC-blocked PipeWire capture + GPU Whisper loop."""
        self._stop_event.clear()
        vad = StatefulSileroVAD(self._get_vad())

        # Start dedicated single-in-flight GPU decode thread
        threading.Thread(
            target=self._gpu_decode_loop,
            args=(on_partial, on_final),
            daemon=True,
            name="WhisperGPUWorker",
        ).start()

        sr = self.config.sample_rate
        read_bytes = 640 * 2  # 40ms PCM read (carry exact remainder to 512-sample Silero frames!)
        frame_ms = (self.VAD_SAMPLES / sr) * 1000.0  # 32.0 ms
        partial_interval_s = max(0.18, self.config.partial_interval_ms / 1000.0)

        cmd = self._build_capture_cmd(sr)

        while not self._stop_event.is_set():
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
            self._record_proc = proc

            sample_buf = np.empty(0, dtype=np.float32)
            pre_roll: deque[np.ndarray] = deque(maxlen=10)  # 320ms pre-roll (10 x 32ms)
            utterance_chunks: list[np.ndarray] = []

            # Fast exponential DC offset tracker (eliminates AMD acp6x +0.21 hardware DC bias cleanly!)
            dc_offset: float | None = None
            warmup_reads = 8  # Discard first ~320ms AMD acp6x wake-up transient pop!

            in_speech = False
            speech_start_ts = 0.0
            last_speech_ts = 0.0
            last_partial_emit_ts = 0.0
            voiced_ms = 0.0
            silence_ms = 0.0
            current_utt_id = 0

            try:
                assert proc.stdout is not None
                while not self._stop_event.is_set():
                    raw = proc.stdout.read(read_bytes)
                    if not raw:
                        break

                    raw_f32 = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
                    if warmup_reads > 0:
                        warmup_reads -= 1
                        continue

                    if len(raw_f32):
                        chunk_mean = float(np.mean(raw_f32))
                        dc_offset = chunk_mean if dc_offset is None else (0.80 * dc_offset + 0.20 * chunk_mean)
                        new_f32 = np.clip(raw_f32 - dc_offset, -1.0, 1.0)
                    else:
                        new_f32 = raw_f32

                    if self._user_mute_event.is_set() or self._tts_playing_event.is_set():
                        if in_speech:
                            in_speech = False
                            utterance_chunks.clear()
                            self._latest_partial_text = ""
                            if on_speech_state:
                                on_speech_state(False)
                        vad.reset()
                        sample_buf = np.empty(0, dtype=np.float32)
                        pre_roll.clear()
                        if on_level:
                            on_level(0.0)
                        continue

                    sample_buf = np.concatenate((sample_buf, new_f32))

                    # Emit smooth DC-clean mic level for luminous orb brightness reactivity
                    if on_level and len(new_f32):
                        rms = float(np.sqrt(np.mean(new_f32 * new_f32)))
                        on_level(min(1.0, rms * 10.0))

                    # Consume exact 512-sample (32ms) Stateful Silero VAD frames!
                    while len(sample_buf) >= self.VAD_SAMPLES:
                        frame = sample_buf[: self.VAD_SAMPLES]
                        sample_buf = sample_buf[self.VAD_SAMPLES :]

                        # True stateful CPU Silero VAD inference (~0.07 ms with preserved LSTM h/c!)
                        prob = vad.step(frame)
                        is_voice = prob >= self.config.vad_threshold
                        now = time.monotonic()

                        if not in_speech:
                            pre_roll.append(frame)
                            if is_voice:
                                in_speech = True
                                self._utterance_counter += 1
                                current_utt_id = self._utterance_counter
                                speech_start_ts = now
                                last_speech_ts = now
                                last_partial_emit_ts = now
                                voiced_ms = frame_ms
                                silence_ms = 0.0
                                self._latest_partial_text = ""
                                utterance_chunks = list(pre_roll)
                                if on_speech_state:
                                    on_speech_state(True)
                        else:
                            utterance_chunks.append(frame)
                            if is_voice:
                                voiced_ms += frame_ms
                                silence_ms = 0.0
                                last_speech_ts = now
                            else:
                                silence_ms += frame_ms

                            # Emit streaming partial decode every ~240ms while user is speaking!
                            if (
                                self.config.predict_while_speaking
                                and on_partial is not None
                                and voiced_ms >= 220.0
                                and (now - last_partial_emit_ts) >= partial_interval_s
                                and silence_ms < self.config.fast_silence_ms
                            ):
                                last_partial_emit_ts = now
                                partial_audio = np.concatenate(utterance_chunks)
                                self._enqueue_gpu_job(
                                    {
                                        "is_final": False,
                                        "utterance_id": current_utt_id,
                                        "audio": partial_audio,
                                        "speech_start_ts": speech_start_ts,
                                        "last_speech_ts": last_speech_ts,
                                        "endpoint_ts": 0.0,
                                        "voiced_ms": voiced_ms,
                                    }
                                )

                            # Adaptive endpoint silence: 160ms if partial already looks complete, else 320ms!
                            is_complete_guess = (
                                bool(self._latest_partial_text)
                                and self.completeness_checker is not None
                                and self.completeness_checker(self._latest_partial_text)
                            )
                            needed_silence = (
                                self.config.fast_silence_ms
                                if is_complete_guess
                                else self.config.ambiguous_silence_ms
                            )

                            total_sec = (len(utterance_chunks) * self.VAD_SAMPLES) / sr
                            if silence_ms >= needed_silence or total_sec >= self.config.max_record_sec:
                                in_speech = False
                                if on_speech_state:
                                    on_speech_state(False)

                                if voiced_ms >= self.config.min_speech_ms and utterance_chunks:
                                    final_audio = np.concatenate(utterance_chunks)
                                    self._final_pending_event.set()
                                    self._enqueue_gpu_job(
                                        {
                                            "is_final": True,
                                            "utterance_id": current_utt_id,
                                            "audio": final_audio,
                                            "speech_start_ts": speech_start_ts,
                                            "last_speech_ts": last_speech_ts,
                                            "endpoint_ts": now,
                                            "voiced_ms": voiced_ms,
                                        }
                                    )
                                utterance_chunks = []
                                pre_roll.clear()
                                self._latest_partial_text = ""
                                vad.reset()
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=1.0)
                    except Exception:
                        proc.kill()
                self._record_proc = None

            if not self._stop_event.is_set():
                time.sleep(0.15)

    # ------------------------------------------------------------------
    # One-Shot Helper (CLI mode)
    # ------------------------------------------------------------------
    def record_once_f32(self, start_timeout: float = 8.0) -> np.ndarray | None:
        self.stop_speaking()
        self._stop_event.clear()
        vad = StatefulSileroVAD(self._get_vad())
        sr = self.config.sample_rate
        proc = subprocess.Popen(
            self._build_capture_cmd(sr),
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        self._record_proc = proc
        sample_buf = np.empty(0, dtype=np.float32)
        pre_roll: deque[np.ndarray] = deque(maxlen=10)
        chunks: list[np.ndarray] = []
        in_speech = False
        silence_ms = 0.0
        total_ms = 0.0
        try:
            assert proc.stdout is not None
            while not self._stop_event.is_set():
                raw = proc.stdout.read(640 * 2)
                if not raw:
                    break
                sample_buf = np.concatenate((sample_buf, np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0))
                while len(sample_buf) >= self.VAD_SAMPLES:
                    frame = sample_buf[: self.VAD_SAMPLES]
                    sample_buf = sample_buf[self.VAD_SAMPLES :]
                    total_ms += 32.0
                    prob = vad.step(frame)
                    if not in_speech:
                        pre_roll.append(frame)
                        if prob >= self.config.vad_threshold:
                            in_speech = True
                            chunks = list(pre_roll)
                            silence_ms = 0.0
                        elif total_ms >= start_timeout * 1000.0:
                            return None
                    else:
                        chunks.append(frame)
                        if prob >= self.config.vad_threshold:
                            silence_ms = 0.0
                        else:
                            silence_ms += 32.0
                        if silence_ms >= self.config.ambiguous_silence_ms or total_ms >= self.config.max_record_sec * 1000.0:
                            return np.concatenate(chunks)
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=1.0)
                except Exception:
                    proc.kill()
            self._record_proc = None
        return np.concatenate(chunks) if chunks else None

    def _save_wav_f32(self, audio_f32: np.ndarray) -> Path:
        pcm = np.clip(audio_f32 * 32767.0, -32768, 32767).astype(np.int16).tobytes()
        out = AUDIO_DIR / f"voice_{int(time.time() * 1000)}.wav"
        with wave.open(str(out), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(self.config.sample_rate)
            wf.writeframes(pcm)
        return out

    def _transcribe_google(self, wav_path: Path) -> str:
        import speech_recognition as sr

        recognizer = sr.Recognizer()
        with sr.AudioFile(str(wav_path)) as source:
            audio = recognizer.record(source)
        lang = self.config.language or "ta-IN"
        try:
            return recognizer.recognize_google(audio, language=lang).strip()
        except Exception:
            return ""

    # ------------------------------------------------------------------
    # Optional Deep Male Jarvis TTS (Disabled by default!)
    # ------------------------------------------------------------------
    def stop_speaking(self) -> None:
        with self._tts_lock:
            if self._tts_proc and self._tts_proc.poll() is None:
                try:
                    self._tts_proc.terminate()
                except Exception:
                    pass
                self._tts_proc = None
        self._tts_playing_event.clear()

    @staticmethod
    def _clean_for_speech(text: str) -> str:
        t = re.sub(r"^\[(SPEAK|SILENT)\]\s*", "", text, flags=re.IGNORECASE)
        t = re.sub(r"```[\s\S]*?```", " code block ", t)
        t = re.sub(r"`([^`]+)`", r"\1", t)
        t = re.sub(r"https?://\S+", "", t)
        t = re.sub(r"[*_#~>|]", " ", t)
        t = re.sub(r"\s+", " ", t).strip()
        return t[:320] if len(t) > 320 else t

    def _choose_voice(self, text: str) -> str:
        if self.config.reply_style == "tamil" or re.search(r"[\u0B80-\u0BFF]", text):
            return self.config.tts_voice_tamil
        return self.config.tts_voice_english

    async def speak_async(self, text: str) -> None:
        if not self.config.tts_enabled or self.config.tts_mode == "off":
            return
        clean = self._clean_for_speech(text)
        if not clean:
            return
        self.stop_speaking()
        voice = self._choose_voice(clean)
        mp3_path = AUDIO_DIR / "tts_reply.mp3"
        try:
            import edge_tts

            # Hard 4.5s timeout so slow network NEVER freezes voice replies or hangs Greeny!
            await asyncio.wait_for(
                edge_tts.Communicate(
                    clean, voice=voice, rate=self.config.tts_rate, pitch=self.config.tts_pitch
                ).save(str(mp3_path)),
                timeout=4.5,
            )
        except Exception:
            return

        player = (
            ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet", str(mp3_path)]
            if shutil.which("ffplay")
            else (["mpv", "--no-video", "--really-quiet", str(mp3_path)] if shutil.which("mpv") else None)
        )
        if not player:
            return

        self._tts_playing_event.set()
        proc: subprocess.Popen | None = None
        try:
            with self._tts_lock:
                self._tts_proc = subprocess.Popen(player, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                proc = self._tts_proc
            try:
                await asyncio.wait_for(asyncio.to_thread(proc.wait), timeout=14.0)
            except asyncio.TimeoutError:
                if proc and proc.poll() is None:
                    proc.kill()
            await asyncio.sleep(0.10)
        finally:
            with self._tts_lock:
                if self._tts_proc is proc:
                    self._tts_proc = None
            self._tts_playing_event.clear()

    def speak(self, text: str) -> None:
        try:
            asyncio.run(self.speak_async(text))
        except Exception:
            pass
