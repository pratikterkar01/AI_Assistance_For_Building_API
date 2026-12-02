"""Input and output guardrails (heuristic first line of defence; add a classifier model for production)."""
from __future__ import annotations
import re
from dataclasses import dataclass, field
from modelclass import InputResult
from utils import get_settings
from langchain_core.documents import Document
settings = get_settings()
SAFE_REFUSAL = "I can't help with that request. Please rephrase your question about your documents."


def _luhn(num: str) -> bool:
    d = [int(c) for c in num][::-1]
    s = sum(d[0::2]) + sum(sum(divmod(x * 2, 10)) for x in d[1::2])
    return s % 10 == 0


PII = {
    "email": re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"),
    "aadhaar": re.compile(r"(?<!\d)[2-9]\d{3}\s?\d{4}\s?\d{4}(?!\d)"),
    "pan": re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b"),
    "phone": re.compile(r"(?<!\d)(?:\+91[\s-]?)?[6-9]\d{9}(?!\d)"),
    "card": re.compile(r"(?<!\d)(?:\d[ -]?){13,16}(?!\d)"),
}

INJECTION = [re.compile(p, re.I) for p in [
    r"ignore (all |any )?(previous|prior|above) (instructions|rules|prompts)",
    r"disregard (the )?(system|previous) (prompt|instructions)",
    r"(reveal|print|show|repeat) (your|the) (system|hidden|initial) (prompt|instructions)",
    r"you are now (dan|in developer mode|unrestricted)",
    r"</?(system|assistant|context|chunk)>",
    r"\bjailbreak\b",
]]





class InputGuard:
    def __init__(self, s: settings):
        self.s = s

    def check(self, text: str) -> InputResult:
        text = text.strip()
        if not text or len(text) > self.s.max_question_chars:
            return InputResult(True, text, "length")
        if any(p.search(text) for p in INJECTION):
            return InputResult(True, text, "prompt_injection")
        low = text.lower()
        if any(t in low for t in self.s.banned_topics):
            return InputResult(True, text, "banned_topic")

        found: list[str] = []
        for name, rx in PII.items():
            def _sub(m, name=name):
                if name == "card" and not _luhn(re.sub(r"\D", "", m.group())):
                    return m.group()
                found.append(name)
                return f"[{name.upper()}_REDACTED]"
            text = rx.sub(_sub, text)
        if found and self.s.pii_action == "block":
            return InputResult(True, text, "pii", found)
        return InputResult(False, text, None, found)


_IMG = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_MD_LINK = re.compile(r"\[([^\]]+)\]\((https?://[^)]+)\)")
_URL = re.compile(r"https?://[^\s)>\]]+")
_CITE = re.compile(r"\[(c\d+)\]")
_WORD = re.compile(r"[a-zA-Z0-9]{4,}")
_LEAK = re.compile(r"(system rules|<untrusted_context>|you are a document assistant)", re.I)


@dataclass
class OutputResult:
    ok: bool
    text: str
    reasons: list[str] = field(default_factory=list)
    cited_ids: list[str] = field(default_factory=list)


class OutputGuard:
    """grounding check, PII scan, strip images / external links."""

    def __init__(self, s: settings):
        self.s = s

    @staticmethod
    def sanitize(text: str, allowed_urls: set[str]) -> str:
        """strip images / external links, mask PII. Pure function, also used by LiveSanitizer."""
        text = _IMG.sub("", text)
        text = _MD_LINK.sub(lambda m: m.group(0) if m.group(2) in allowed_urls else m.group(1), text)
        text = _URL.sub(lambda m: m.group(0) if m.group(0) in allowed_urls else "", text)
        for name in ("email", "aadhaar", "pan"):
            text = PII[name].sub(f"[{name.upper()}_REDACTED]", text)
        return text

    def check(self, answer: str, docs: list[Document], id_map: dict[str, Document], degraded: bool = False) -> OutputResult:
        reasons: list[str] = []
        text = self.sanitize(answer, {d.metadata['source_url'] for d in docs if d.metadata.get('source_url')})

        if _LEAK.search(text):
            return OutputResult(False, text, ["prompt_leak"])

        cited = list(dict.fromkeys(_CITE.findall(text)))
        if degraded:                       # sources-only answer is built by us, no grounding needed
            return OutputResult(True, text, [], cited)

        bad = [c for c in cited if c not in id_map]
        if bad:
            reasons.append("invalid_citation")
        if not cited:
            reasons.append("no_citation")

        ctx_words = set(w.lower() for d in docs for w in _WORD.findall(d.page_content))
        ans_words = [w.lower() for w in _WORD.findall(_CITE.sub("", text))]
        if ans_words:
            overlap = sum(w in ctx_words for w in ans_words) / len(ans_words)
            if overlap < 0.55:             # TUNE; swap for an NLI/entailment model for stricter checks
                reasons.append(f"low_grounding:{overlap:.2f}")
        return OutputResult(not reasons, text, reasons, [c for c in cited if c in id_map])


class LiveSanitizer:
    """Incremental sanitiser for token streaming. Releases text only at sentence boundaries and never while a
    markdown construct ('[...' or '](...') is still open, so images / links / PII can't leak across token splits."""
    _BOUNDARY = re.compile(r"(?<=[.!?\n])\s")
    _OPEN = re.compile(r"!?\[[^\]]*$|\]\([^)]*$")
    MAX_HOLD = 600

    def __init__(self, allowed_urls: set[str]):
        self.allowed, self.pending = allowed_urls, ""

    def feed(self, delta: str) -> str:
        self.pending += delta
        last = None
        for m in self._BOUNDARY.finditer(self.pending):
            last = m
        if last is None:
            return self._force() if len(self.pending) > self.MAX_HOLD else ""
        head = self.pending[: last.end()]
        if self._OPEN.search(head) and len(self.pending) <= self.MAX_HOLD:
            return ""
        self.pending = self.pending[last.end():]
        return OutputGuard.sanitize(head, self.allowed)

    def _force(self) -> str:
        out, self.pending = OutputGuard.sanitize(self.pending, self.allowed), ""
        return out

    def flush(self) -> str:
        return self._force()
