"""English / Tamil / Tanglish Command Grammar & Predict-While-Speaking Speculative Resolver.

Features:
- Parses action, app, target label, ordinal, number, negation, correction, and dictation.
- Predict-While-Speaking: resolves target window & tab/element coordinates while the user is
  still speaking, NEVER executing clicks until a validated final!
- Negation & Correction Safety: "click pannaadha" / "don't click" / "illa, Settings" drops
  provisional targets immediately and re-resolves cleanly.
- Duplicate Disambiguation: if two tabs/buttons share the same label, flags ambiguity instead
  of guessing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
import threading
import time
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from screen_watcher import LiveScreenWatcher, ScreenElement

STOP_WORDS = {
    "stop", "stop pannu", "cancel", "cancel pannu", "niruththu", "niruthu",
    "abort", "wait stop", "நிறுத்து", "நிறுத்துங்க", "கேன்சல்",
}

def is_exact_stop(raw_text: str) -> bool:
    """True ONLY when the utterance is an explicit clean STOP command (never substring match on noise!)."""
    cleaned = re.sub(r"[,.;:!?…\"'`]+", " ", (raw_text or "")).strip()
    low = re.sub(r"\s+", " ", cleaned.lower()).strip()
    return low in STOP_WORDS

NEGATION_PATTERNS = (
    r"\bpannaadha\b", r"\bpannadha\b", r"\bpannatha\b", r"\bpannaadhe\b",
    r"\bvenam\b", r"\bvendam\b", r"\bvendaam\b", r"\bdon['\s]?t\b", r"\bdo not\b",
    r"\bnever\b", r"பண்ணாத", r"வேண்டாம்", r"செய்யாத", r"திறக்காத", r"மூடாத",
)

CORRECTION_SPLIT_RE = re.compile(
    r"(?:^|\s)(?:illa\s+illa|illa|illai|no,?|actually|wait,?|இல்ல|இல்லை)[,\s]+(.+)$",
    flags=re.IGNORECASE,
)

APP_ALIASES: list[tuple[str, str]] = [
    ("chromium browser", "chromium"), ("chromium", "chromium"), ("க்ரோமியம்", "chromium"), ("குரோமியம்", "chromium"),
    ("google chrome", "chrome"), ("chrome", "chrome"), ("க்ரோம்", "chrome"), ("குரோம்", "chrome"),
    ("firefox", "firefox"), ("பயர்பாக்ஸ்", "firefox"),
    ("vs code", "vscode"), ("vscode", "vscode"), ("visual studio", "vscode"),
    ("terminal", "terminal"), ("டெர்மினல்", "terminal"),
    ("file manager", "files"), ("files", "files"), ("folder", "files"), ("ஃபைல்", "files"), ("பைல்", "files"),
    ("calculator", "calculator"), ("கால்குலேட்டர்", "calculator"),
    ("settings", "settings"), ("செட்டிங்ஸ்", "settings"),
    ("spotify", "spotify"), ("vlc", "vlc"),
    ("notepad", "text editor"), ("text editor", "text editor"),
    ("libreoffice", "libreoffice"), ("antigravity", "antigravity"),
    ("whatsapp", "whatsapp"), ("வாட்ஸ்அப்", "whatsapp"),
    ("youtube", "youtube"), ("யூடியூப்", "youtube"),
    ("gmail", "gmail"), ("ஜிமெயில்", "gmail"),
    ("google", "google"), ("கூகுள்", "google"),
    ("github", "github"), ("chatgpt", "chatgpt"),
    ("maps", "maps"), ("browser", "browser"), ("பிரவுசர்", "browser"),
]

ORDINALS: dict[str, int] = {
    "first": 1, "1st": 1, "முதல்": 1, "ஒன்னாவது": 1,
    "second": 2, "2nd": 2, "இரண்டாவது": 2, "ரெண்டாவது": 2,
    "third": 3, "3rd": 3, "மூன்றாவது": 3, "மூணாவது": 3,
    "fourth": 4, "4th": 4, "நான்காவது": 4,
    "fifth": 5, "5th": 5, "ஐந்தாவது": 5,
    "sixth": 6, "6th": 6, "ஆறாவது": 6,
    "seventh": 7, "7th": 7, "ஏழாவது": 7,
}

# Words at the END of a partial utterance that indicate the user isn't finished yet!
INCOMPLETE_TAILS = (
    "la", "le", "ku", "la...", "volume", "close", "open", "click", "type",
    "search", "focus", "switch", "tab", "chrome-la", "youtube-la", "google-la",
    "in", "on", "to", "the", "my", "ல", "ல்",
)


@dataclass
class ParsedIntent:
    raw_text: str
    effective_text: str
    action: str = ""             # stop | click | double_click | right_click | open | close | focus | scroll | volume | mute | type | steer | search | hotkey | key | telemetry | tts_on | tts_off
    app: str = ""
    target: str = ""
    zone_hint: str = ""          # "top_tabs" | "left_sidebar" | ""
    ordinal: int | None = None
    number: int | None = None
    direction: str = ""          # "up" | "down" | "left" | "right" | "center"
    fine_step: bool = False
    dictation_text: str = ""
    search_site: str = ""
    search_query: str = ""
    negated: bool = False
    is_correction: bool = False
    is_dictation: bool = False
    is_complete_reversible: bool = False


def parse_command_grammar(raw_text: str) -> ParsedIntent:
    """Deterministic English / Tamil / Tanglish command parser (<1ms)."""
    text = raw_text.strip()
    # Strip optional wake word ("Hey Greeny, open YouTube" -> "open YouTube")
    text = re.sub(r"^(?:(?:hey|hi|ok|okay|yo)\s+)?green(?:y|ie|i)\b[,:!\s]*", "", text, flags=re.IGNORECASE).strip()
    intent = ParsedIntent(raw_text=raw_text.strip(), effective_text=text)
    if not text:
        return intent

    # 1. Handle mid-sentence corrections ("Plugins illa, Settings click pannu")
    corr = CORRECTION_SPLIT_RE.search(text)
    if corr and len(corr.group(1).strip()) >= 2:
        text = corr.group(1).strip()
        intent.effective_text = text
        intent.is_correction = True

    low = text.lower().strip(" .,!?")
    # Clean stray Tamil pulli ('்') Whisper occasionally attaches before Latin words (e.g. '்tab')
    low = re.sub(r"்(?=[a-z])", "", low)
    # Normalize commas/colons/semicolons/ellipsis to spaces so "YouTube, open pannu." & "Terminal, Open Pannu." match cleanly!
    low = re.sub(r"[,.;:!?…\"'`]+", " ", low)
    low = re.sub(r"\s+", " ", low).strip()

    # 2. Separate Dictation FIRST so dictated words ("type click close") NEVER execute as actions!
    m_type_pre = re.match(r"^(?:type|டைப்)\s+(.+)$", text, flags=re.IGNORECASE)
    m_type_post = re.match(r"^(.+?)\s+(?:type pannu|டைப் பண்ணு)$", text, flags=re.IGNORECASE)
    if m_type_pre or m_type_post:
        payload = (m_type_pre.group(1) if m_type_pre else m_type_post.group(1)).strip()
        if payload:
            intent.action = "type"
            intent.is_dictation = True
            intent.dictation_text = payload
            intent.is_complete_reversible = False
            return intent

    # 3. Instant STOP (highest priority — exact match only so garbled noise never self-cancels!)
    if low in STOP_WORDS:
        intent.action = "stop"
        intent.is_complete_reversible = True
        return intent

    # 4. Negation safety check ("click pannaadha", "open pannaadha", "venam")
    if any(re.search(pat, low) for pat in NEGATION_PATTERNS):
        intent.negated = True
        return intent

    # 5. Voice Reply ON/OFF & Reply Language Switch (English / Tamil / Tanglish)
    if any(p in low for p in ("voice reply on", "reply voice on", "jarvis voice on", "enable voice", "voice on pannu", "turn on voice")):
        intent.action = "tts_on"
        intent.is_complete_reversible = True
        return intent
    if any(p in low for p in ("voice reply off", "reply voice off", "jarvis voice off", "disable voice", "voice off pannu", "silent mode", "turn off voice")):
        intent.action = "tts_off"
        intent.is_complete_reversible = True
        return intent
    if any(p in low for p in ("reply in tanglish", "tanglish mode", "speak tanglish", "speak in tanglish", "tanglish voice", "tanglish la pesu", "tanglish la reply")):
        intent.action = "reply_tanglish"
        intent.is_complete_reversible = True
        return intent
    if any(p in low for p in ("reply in tamil", "tamil mode", "speak tamil", "speak in tamil", "tamil voice", "tamil la pesu", "tamil la reply", "தமிழ்ல பேசு", "தமிழில் பேசு")):
        intent.action = "reply_tamil"
        intent.is_complete_reversible = True
        return intent
    if any(p in low for p in ("reply in english", "english mode", "speak english", "speak in english", "english voice", "english la pesu", "english la reply")):
        intent.action = "reply_english"
        intent.is_complete_reversible = True
        return intent
    if any(p in low for p in ("wake word on", "enable wake word", "hey greeny mode", "wake word mode")):
        intent.action = "wake_on"
        intent.is_complete_reversible = True
        return intent
    if any(p in low for p in ("wake word off", "disable wake word", "always listen", "always live mode")):
        intent.action = "wake_off"
        intent.is_complete_reversible = True
        return intent

    # 6. Extract app mention (e.g. "Chrome-la ...", "YouTube, open pannu", "டெர்மினல் ஓப்பன் பண்ணு")
    for alias, canonical in APP_ALIASES:
        if re.search(rf"(?:^|[\s\-]){re.escape(alias)}(?:[\s\-]|la\b|le\b|ku\b|ல|ல்|கு|$)", low):
            intent.app = canonical
            break

    # 7. Extract exact ordinal & number
    for word, val in ORDINALS.items():
        if re.search(rf"\b{re.escape(word)}\b", low) or word in low and not word.isascii():
            intent.ordinal = val
            break
    num_m = re.search(r"\b(\d{1,3})\b", low)
    if num_m:
        intent.number = int(num_m.group(1))

    if "tab" in low or "டேப்" in low or "டேப்ஸ்" in low:
        intent.zone_hint = "top_tabs"

    # 8. Volume & Mute
    if any(w in low for w in ("volume", "sound", "audio", "சத்தம்", "வால்யூம்", "வாலியும்", "mute", "மியூட்")):
        if any(w in low for w in ("unmute", "mute", "silent", "மியூட்")):
            intent.action = "mute"
            intent.is_complete_reversible = True
            return intent
        intent.action = "volume"
        if any(w in low for w in ("up", "increase", "raise", "high", "jasti", "athigam", "ethu", "அதிக", "ஏத்து", "கூட்டு")):
            intent.direction = "up"
            intent.is_complete_reversible = True
            return intent
        if any(w in low for w in ("down", "decrease", "lower", "low", "kammi", "kurai", "குறை", "கம்மி")):
            intent.direction = "down"
            intent.is_complete_reversible = True
            return intent
        if intent.number is not None:
            intent.is_complete_reversible = True
            return intent
        return intent

    # 9. Scroll
    if any(w in low for w in ("scroll down", "keela po", "keela scroll", "கீழே போ")):
        intent.action = "scroll"
        intent.direction = "down"
        intent.is_complete_reversible = True
        return intent
    if any(w in low for w in ("scroll up", "mela po", "mela scroll", "மேலே போ")):
        intent.action = "scroll"
        intent.direction = "up"
        intent.is_complete_reversible = True
        return intent

    # 10. Cursor Steering
    intent.fine_step = any(w in low for w in ("konjam", "little", "slight", "கொஞ்சம்"))
    if any(p in low for p in ("cursor center", "mouse center", "நடுவுல வை")):
        intent.action, intent.direction, intent.is_complete_reversible = "steer", "center", True
        return intent
    if any(p in low for p in ("cursor left", "mouse left", "konjam left", "left po", "இடது")):
        intent.action, intent.direction, intent.is_complete_reversible = "steer", "left", True
        return intent
    if any(p in low for p in ("cursor right", "mouse right", "konjam right", "right po", "வலது")):
        intent.action, intent.direction, intent.is_complete_reversible = "steer", "right", True
        return intent
    if any(p in low for p in ("cursor up", "mouse up", "cursor mela", "konjam mela", "மேலே வை")):
        intent.action, intent.direction, intent.is_complete_reversible = "steer", "up", True
        return intent
    if any(p in low for p in ("cursor down", "mouse down", "cursor keela", "konjam keela", "கீழே வை")):
        intent.action, intent.direction, intent.is_complete_reversible = "steer", "down", True
        return intent

    _NON_SEARCH_VERBS = {
        "open", "close", "launch", "start", "switch", "focus", "show",
        "திற", "ஓபன்", "ஓப்பன்", "மூடு", "க்ளோஸ்", "குளோஸ்", "காட்டு",
    }

    # 11. YouTube / Google Search (English + Tanglish + Tamil; ignore plain "YouTube open pannu"!)
    yt_en = re.search(
        r"^(?:search\s+youtube\s+(?:for\s+)?|youtube\s+search\s+(?:for\s+)?)(.+)$",
        low,
    ) or re.search(
        r"^(?:search|play|find)\s+(.+?)\s+(?:on|in)\s+youtube$",
        low,
    )
    if yt_en and yt_en.group(1).strip() not in _NON_SEARCH_VERBS:
        intent.action = "search"
        intent.search_site = "youtube"
        intent.search_query = yt_en.group(1).strip()
        intent.is_complete_reversible = True
        return intent

    gg_en = re.search(
        r"^(?:search\s+google\s+(?:for\s+)?|google\s+search\s+(?:for\s+)?|google\s+)(.+)$",
        low,
    ) or re.search(
        r"^(?:search|find)\s+(.+?)\s+(?:on|in)\s+google$",
        low,
    )
    if gg_en and gg_en.group(1).strip() not in _NON_SEARCH_VERBS:
        intent.action = "search"
        intent.search_site = "google"
        intent.search_query = gg_en.group(1).strip()
        intent.is_complete_reversible = True
        return intent

    yt_m = re.search(
        r"(?:youtube|யூடியூப்)\s*(?:la|ல|ல்|in|on)?\s+(.+?)(?:\s+(?:search|play|podu|paaru|thedu|pannu|பண்ணு|தேடு|போடு|காட்டு))+",
        low,
    )
    if yt_m and yt_m.group(1).strip() not in _NON_SEARCH_VERBS:
        intent.action = "search"
        intent.search_site = "youtube"
        intent.search_query = yt_m.group(1).strip()
        intent.is_complete_reversible = True
        return intent

    gg_m = re.search(
        r"(?:google|கூகுள்)\s*(?:la|ல|ல்|in|on)?\s+(.+?)(?:\s+(?:search|thedu|pannu|பண்ணு|தேடு))+",
        low,
    )
    if gg_m and gg_m.group(1).strip() not in _NON_SEARCH_VERBS:
        intent.action = "search"
        intent.search_site = "google"
        intent.search_query = gg_m.group(1).strip()
        intent.is_complete_reversible = True
        return intent

    # 12. Click / Double-Click / Right-Click (extract exact target label!)
    if any(w in low for w in ("click", "க்ளிக்", "கிளிக்", "select", "press")):
        if "double" in low or "டபுள்" in low:
            intent.action = "double_click"
        elif "right" in low or "ரைட்" in low:
            intent.action = "right_click"
        else:
            intent.action = "click"

        # Strip app locative prefix ("chrome-la ...") and action suffix ("tab click pannu") to isolate target label
        cleaned = low
        if intent.app:
            # Strip app only when used as a locative container ("chrome-la ...", "in chrome ...");
            # if user says "Settings click pannu", "Settings" IS the click target!
            cleaned_no_loc = re.sub(
                rf"\b(?:in\s+|on\s+)?{re.escape(intent.app)}[\-\s]+(?:la|le|in|on)\b",
                " ",
                cleaned,
            )
            cleaned = cleaned_no_loc
        cleaned = re.sub(
            r"\b(please|left|right|double|click|select|press|pannu|panno|panna|on|the|a|an|to|la|le|irukura|irukure|antha|intha|tabs?|button)\b",
            " ",
            cleaned,
        )
        cleaned = re.sub(r"(?:க்ளிக்|கிளிக்|டபுள்|ரைட்|பண்ணு|டேப்ஸ்|டேப்)", " ", cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        if cleaned and cleaned not in ("it", "here", "there", "that", "this"):
            intent.target = cleaned
            if intent.app and intent.target == intent.app:
                intent.app = ""  # Target button/tab itself (e.g., 'Settings' or 'YouTube'), not another window!
        # Note: Clicks require final confirmation (never fire speculatively on partial!)
        intent.is_complete_reversible = bool(re.search(r"(?:pannu|panno|பண்ணு)$", low))
        return intent

    # 13. Partial target extraction even BEFORE user says "click pannu" (e.g. "Chrome-la Plugins tab", "Switch to YouTube tab")
    if intent.zone_hint == "top_tabs" and not any(w in low for w in ("new", "close", "puthu", "புது", "மூடு", "க்ளோஸ்", "குளோஸ்")):
        cleaned = low
        if intent.app and intent.app not in ("youtube", "gmail", "github", "chatgpt", "maps", "google", "whatsapp"):
            cleaned = re.sub(rf"\b{re.escape(intent.app)}[\-\s]*(?:la|le|in|on)?\b", " ", cleaned)
        cleaned = re.sub(r"\b(tabs?|po|ku|open|switch|go|to|the|a|an|pannu|show|la|le)\b", " ", cleaned)
        cleaned = re.sub(r"(?:டேப்ஸ்|டேப்|திற|பண்ணு)", " ", cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        if cleaned:
            intent.target = cleaned
            if any(w in low for w in ("open", "switch", "go to", "po", "திற", "ஓபன்", "ஓப்பன்")):
                intent.action = "click"
        return intent

    # 14. Direct Open / Focus / Close App or Window (also handles "Go to the Chromium browser"!)
    if any(w in low for w in ("open", "launch", "start", "திற", "ஓபன்", "ஓப்பன்")) and intent.app:
        intent.action = "open"
        intent.is_complete_reversible = True
        return intent
    if any(w in low for w in ("switch", "focus", "show", "go to", "காட்டு", "மாத்து")):
        intent.action = "focus"
        intent.is_complete_reversible = True
        return intent
    if any(w in low for w in ("close", "மூடு", "க்ளோஸ்", "குளோஸ்")):
        intent.action = "close"
        intent.is_complete_reversible = False  # Closing can discard unsaved work -> wait full silence!
        return intent

    # 15. Telemetry
    if any(w in low for w in ("battery", "charge", "பேட்டரி", "ram", "cpu", "time enna", "what time", "current time", "what's the time", "மணி என்ன")):
        intent.action = "telemetry"
        intent.is_complete_reversible = True
        return intent

    return intent


def is_partial_complete_reversible(partial_text: str) -> bool:
    """Used by Silero VAD to decide between fast 160ms silence vs cautious 320ms silence."""
    low = partial_text.strip().lower().rstrip(".,!?")
    if not low:
        return False
    last_word = low.split()[-1]
    if last_word in INCOMPLETE_TAILS:
        return False
    parsed = parse_command_grammar(low)
    return parsed.is_complete_reversible and not parsed.negated


@dataclass
class ProvisionalPrediction:
    utterance_id: int
    target_query: str
    app_name: str
    zone_hint: str
    element: Any = None           # ScreenElement
    candidates: list[Any] = field(default_factory=list)
    screen_revision: int = 0
    resolved_ts: float = 0.0
    hits: int = 1


class SpeculativePredictor:
    """Predict-While-Speaking engine: resolves targets on partial speech, validates on final."""

    def __init__(self, screen_watcher: "LiveScreenWatcher | None" = None) -> None:
        self.screen_watcher = screen_watcher
        self._lock = threading.Lock()
        self._current: ProvisionalPrediction | None = None

    def clear(self) -> None:
        with self._lock:
            self._current = None

    def on_partial(self, utterance_id: int, partial_text: str, screen_revision: int) -> ProvisionalPrediction | None:
        """Speculatively prepare target coordinates while the user is still speaking.

        NEVER clicks or changes focus! Only resolves & caches the candidate target after
        matching target mention (strengthened on 2nd matching partial).
        """
        parsed = parse_command_grammar(partial_text)
        if parsed.negated:
            self.clear()
            return None

        query = parsed.target
        if not query or len(query) < 2 or not self.screen_watcher:
            return None

        with self._lock:
            if (
                self._current is not None
                and self._current.utterance_id == utterance_id
                and self._current.target_query.lower() == query.lower()
                and self._current.screen_revision == screen_revision
            ):
                self._current.hits += 1
                return self._current

        # Look up matching candidates in RAM (<1ms, zero focus change!)
        matches = self.screen_watcher.find_candidates(query, zone_hint=parsed.zone_hint)
        if not matches:
            return None

        pred = ProvisionalPrediction(
            utterance_id=utterance_id,
            target_query=query,
            app_name=parsed.app,
            zone_hint=parsed.zone_hint,
            element=matches[0],
            candidates=matches,
            screen_revision=screen_revision,
            resolved_ts=time.monotonic(),
            hits=1,
        )
        with self._lock:
            self._current = pred
        return pred

    def consume_for_final(
        self,
        utterance_id: int,
        parsed: ParsedIntent,
        current_revision: int,
    ) -> tuple[Any | None, list[Any], float]:
        """Validate cached prediction against final intent & current screen revision.

        Returns: (best_element_or_None, all_matching_candidates, target_ready_ts)
        """
        with self._lock:
            pred = self._current
            self._current = None

        if parsed.negated:
            return None, [], 0.0

        # Reuse pre-resolved target if same utterance, matching query, and unchanged screen revision!
        if (
            pred is not None
            and pred.utterance_id == utterance_id
            and pred.screen_revision == current_revision
            and parsed.target
            and pred.target_query.lower() == parsed.target.lower()
            and pred.element is not None
        ):
            return pred.element, pred.candidates, pred.resolved_ts

        # Otherwise perform fresh <1ms RAM lookup on final text
        if parsed.target and self.screen_watcher:
            matches = self.screen_watcher.find_candidates(parsed.target, zone_hint=parsed.zone_hint)
            if matches:
                return matches[0], matches, time.monotonic()

        return None, [], 0.0
