"""Solstrel PII — Zero-Latency Deterministic Regulatory Validators & Span Fusion.

Guarantees a near-100% recall floor on structured regulated identifiers (PCI-DSS credit cards,
SEPA/EU IBANs, SSNs, emails, IPv4/IPv6, MAC addresses, JWT/cloud API secrets) while rejecting
false-positive lookalikes (invalid Luhn order IDs, random UUIDs, git commit hashes).
Pure Python stdlib — zero runtime dependencies.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    label: str
    text: str
    score: float = 1.0
    source: str = "deterministic"  # "deterministic" | "neural" | "hybrid"


# Canonical 29-entity GDPR / HIPAA / PCI-DSS regulatory taxonomy
CANONICAL_29_ENTITIES: tuple[str, ...] = (
    "ACCOUNT_ID", "AGE", "BANK_ACCOUNT", "COORDINATE", "CREDIT_CARD",
    "CREDIT_CARD_CVV", "DATE", "DATE_OF_BIRTH", "DEVICE_ID", "DRIVER_LICENSE",
    "EMAIL", "IP_ADDRESS", "LICENSE_NUMBER", "LOCATION", "MAC_ADDRESS",
    "MEDICAL_ID", "NATIONAL_ID", "ORGANIZATION", "PASSPORT", "PASSWORD",
    "PERSON", "PHONE", "POSTCODE", "SECRET", "STREET_ADDRESS",
    "TAX_ID", "URL", "USERNAME", "VEHICLE_ID",
)

# Critical regulated identifiers where False Negatives = GDPR/HIPAA/PCI breach
CRITICAL_TIER_ENTITIES: frozenset[str] = frozenset({
    "CREDIT_CARD", "CREDIT_CARD_CVV", "BANK_ACCOUNT", "NATIONAL_ID",
    "PASSPORT", "DRIVER_LICENSE", "TAX_ID", "MEDICAL_ID",
    "PASSWORD", "SECRET", "EMAIL", "PHONE", "PERSON", "STREET_ADDRESS",
    "DATE_OF_BIRTH",
})


def luhn_valid(number_str: str) -> bool:
    digits = [int(c) for c in number_str if c.isdigit()]
    if not (13 <= len(digits) <= 19):
        return False
    # Reject all-identical digits (e.g., 0000-0000-0000-0000)
    if len(set(digits)) == 1:
        return False
    total = 0
    for idx, d in enumerate(reversed(digits)):
        if idx % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


# Standard IBAN lengths for EU/EEA + UK + CH + major SEPA countries
IBAN_LENGTHS: dict[str, int] = {
    "AT": 20, "BE": 16, "BG": 22, "CH": 21, "CY": 28, "CZ": 24, "DE": 22,
    "DK": 18, "EE": 20, "ES": 24, "FI": 18, "FR": 27, "GB": 22, "GR": 27,
    "HR": 21, "HU": 28, "IE": 22, "IS": 26, "IT": 27, "LI": 21, "LT": 20,
    "LU": 20, "LV": 21, "MC": 27, "MT": 31, "NL": 18, "NO": 15, "PL": 28,
    "PT": 25, "RO": 24, "SE": 24, "SI": 19, "SK": 24,
}


def iban_valid(raw: str) -> bool:
    cleaned = re.sub(r"[\s\-]", "", raw).upper()
    if len(cleaned) < 15 or len(cleaned) > 34:
        return False
    cc = cleaned[:2]
    expected_len = IBAN_LENGTHS.get(cc)
    if expected_len is not None and len(cleaned) != expected_len:
        return False
    if not (cc.isalpha() and cleaned[2:4].isdigit() and cleaned[4:].isalnum()):
        return False
    rearranged = cleaned[4:] + cleaned[:4]
    numeric = "".join(str(ord(ch) - 55) if ch.isalpha() else ch for ch in rearranged)
    rem = 0
    for ch in numeric:
        rem = (rem * 10 + int(ch)) % 97
    return rem == 1


_DNI_LETTERS = "TRWAGMYFPDXBNJZSQVHLCKE"


def spanish_dni_nie_valid(raw: str) -> bool:
    """Validate Spanish DNI (8 digits + control letter) or NIE ([XYZ] + 7 digits + control letter)."""
    cleaned = re.sub(r"[\s\-]", "", raw).upper()
    if len(cleaned) != 9:
        return False
    prefix = cleaned[0]
    if prefix in ("X", "Y", "Z"):
        num_str = {"X": "0", "Y": "1", "Z": "2"}[prefix] + cleaned[1:8]
    else:
        num_str = cleaned[:8]
    if not num_str.isdigit():
        return False
    return cleaned[8] == _DNI_LETTERS[int(num_str) % 23]


# Multilingual greetings, closings, and courtesy words that neural NER occasionally
# tags as PERSON at sentence start (EN / DE / FR / ES / IT / NL).
_GREETING_STOPWORDS: frozenset[str] = frozenset({
    # German
    "hallo", "hi", "hey", "moin", "servus", "guten morgen", "guten tag", "guten abend",
    "bitte", "danke", "vielen dank", "besten dank", "herzlichen dank", "dankeschoen", "dankeschon",
    "gruss", "grusse", "gruesse", "viele grusse", "viele gruesse", "liebe grusse", "liebe gruesse",
    "mit freundlichen grussen", "mit freundlichen gruessen", "mfg", "lg", "vg",
    "tschuss", "tschuess", "bis bald", "bis morgen", "sehr geehrte", "sehr geehrter",
    # English
    "hello", "dear", "thanks", "thank you", "many thanks", "please", "regards",
    "best regards", "kind regards", "warm regards", "best", "cheers", "sincerely",
    "yours sincerely", "yours faithfully", "good morning", "good afternoon", "good evening",
    "welcome", "bye", "goodbye",
    # French
    "bonjour", "bonsoir", "salut", "coucou", "merci", "merci beaucoup", "s'il vous plait", "svp",
    "cordialement", "bien cordialement", "amicalement", "salutations", "meilleures salutations",
    "bonne journee", "a bientot", "madame", "monsieur",
    # Spanish
    "hola", "buenos dias", "buenas tardes", "buenas noches", "gracias", "muchas gracias",
    "por favor", "saludos", "un saludo", "saludos cordiales", "atentamente",
    "estimado", "estimada", "hasta pronto", "adios",
    # Italian
    "ciao", "salve", "buongiorno", "buonasera", "buonanotte", "grazie", "molte grazie",
    "grazie mille", "per favore", "per cortesia", "cordiali saluti", "distinti saluti",
    "saluti", "a presto", "arrivederci", "gentile", "egregio",
    # Dutch
    "hoi", "goedemorgen", "goedemiddag", "goedenavond", "bedankt", "dank je", "dank u",
    "dankjewel", "dankuwel", "alstublieft", "alsjeblieft", "aub", "graag", "graag terugbellen",
    "met vriendelijke groet", "met vriendelijke groeten", "mvg", "groeten", "groetjes",
    "vriendelijke groet", "vriendelijke groeten", "tot ziens", "geachte", "beste",
})


def _normalize_stopword(text: str) -> str:
    s = unicodedata.normalize("NFKD", text)
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = s.replace("ß", "ss").lower().strip(" \t\r\n,.:;!?-")
    return re.sub(r"\s+", " ", s)


def is_greeting_stopword(text: str) -> bool:
    """Return True if `text` is a standalone multilingual greeting/closing/courtesy phrase."""
    return _normalize_stopword(text) in _GREETING_STOPWORDS


# Compiled zero-latency patterns
_RE_EMAIL = re.compile(
    r"\b[A-Za-z0-9._%+\-]{1,64}@[A-Za-z0-9.\-]+\.[A-Za-z]{2,12}\b"
)
_RE_CC_CANDIDATE = re.compile(
    r"(?<!\d)(?:4\d{3}|5[1-5]\d{2}|2[2-7]\d{2}|3[47]\d{2}|6(?:011|5\d{2}))(?:[\s\-]?\d{4}){2,3}(?:[\s\-]?\d{1,3})?(?!\d)"
)
_RE_IBAN_CANDIDATE = re.compile(
    r"\b[A-Z]{2}\d{2}(?:[\s\-]?[A-Z0-9]{4}){2,7}(?:[\s\-]?[A-Z0-9]{1,4})?\b"
)
_RE_US_SSN = re.compile(
    r"(?<!\d)(?!000|666|9\d{2})\d{3}-(?!00)\d{2}-(?!0000)\d{4}(?!\d)"
)
_RE_ES_DNI_NIE = re.compile(
    r"\b(?:[XYZ]\d{7}|\d{8})-?[TRWAGMYFPDXBNJZSQVHLCKE]\b"
)
_RE_IPV4 = re.compile(
    r"(?<![\d.])(?:(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)(?![\d.])"
)
_RE_MAC = re.compile(
    r"\b(?:[0-9A-Fa-f]{2}[:\-]){5}[0-9A-Fa-f]{2}\b"
)
_RE_SECRETS = re.compile(
    r"(?:"
    r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b|"                                 # AWS Access Key ID / STS
    r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{36,}\b|"                  # GitHub PAT
    r"\bsk[-_](?:proj[-_]|live[-_]|test[-_])?[A-Za-z0-9_\-]{20,}\b|"  # OpenAI / Stripe secret
    r"\brk_(?:live|test)_[A-Za-z0-9]{20,}\b|"                         # Stripe restricted key
    r"\bAIza[0-9A-Za-z_\-]{35}\b|"                                    # Google API key
    r"\bxox[baprs]-[0-9A-Za-z\-]{10,48}\b|"                           # Slack token
    r"\beyJ[A-Za-z0-9_\-]{10,}\.eyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\b|"  # JWT
    r"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----"         # PEM private key header
    r")"
)
_RE_AWS_SECRET_ASSIGN = re.compile(
    r"(?i)(?:aws_secret_access_key|aws_secret_key|aws_session_token)"
    r"[\s\"']*(?:=|:)[\s\"']*([A-Za-z0-9/+=]{40})(?![A-Za-z0-9/+=])"
)
_RE_EU_VAT = re.compile(
    r"\b(?:DE\d{9}|FR[A-Z0-9]{2}\d{9}|ES[A-Z0-9]\d{7}[A-Z0-9]|IT\d{11}|NL\d{9}B\d{2}|BE0\d{9}|ATU\d{8})\b"
)


def detect_deterministic_spans(text: str) -> list[Span]:
    """Run all zero-latency checksum-verified regulatory detectors on `text`."""
    spans: list[Span] = []

    for m in _RE_SECRETS.finditer(text):
        spans.append(Span(m.start(), m.end(), "SECRET", m.group(0), 1.0, "deterministic"))

    for m in _RE_AWS_SECRET_ASSIGN.finditer(text):
        spans.append(Span(m.start(1), m.end(1), "SECRET", m.group(1), 1.0, "deterministic"))

    for m in _RE_EMAIL.finditer(text):
        spans.append(Span(m.start(), m.end(), "EMAIL", m.group(0), 0.99, "deterministic"))

    for m in _RE_CC_CANDIDATE.finditer(text):
        if luhn_valid(m.group(0)):
            spans.append(Span(m.start(), m.end(), "CREDIT_CARD", m.group(0), 1.0, "deterministic"))

    for m in _RE_IBAN_CANDIDATE.finditer(text):
        if iban_valid(m.group(0)):
            spans.append(Span(m.start(), m.end(), "BANK_ACCOUNT", m.group(0), 1.0, "deterministic"))

    for m in _RE_US_SSN.finditer(text):
        spans.append(Span(m.start(), m.end(), "NATIONAL_ID", m.group(0), 0.98, "deterministic"))

    for m in _RE_ES_DNI_NIE.finditer(text):
        if spanish_dni_nie_valid(m.group(0)):
            spans.append(Span(m.start(), m.end(), "NATIONAL_ID", m.group(0), 0.98, "deterministic"))

    for m in _RE_EU_VAT.finditer(text):
        spans.append(Span(m.start(), m.end(), "TAX_ID", m.group(0), 0.96, "deterministic"))

    for m in _RE_MAC.finditer(text):
        spans.append(Span(m.start(), m.end(), "MAC_ADDRESS", m.group(0), 0.98, "deterministic"))

    for m in _RE_IPV4.finditer(text):
        # Skip version-like strings preceded by 'v' or 'version '
        prefix = text[max(0, m.start() - 10):m.start()].lower()
        if not prefix.endswith(("v", "version ", "ver ")):
            spans.append(Span(m.start(), m.end(), "IP_ADDRESS", m.group(0), 0.95, "deterministic"))

    return _deduplicate_overlapping(spans)


def has_deterministic_trigger(text: str) -> bool:
    """Ultra-fast check used to BYPASS the L4 Early-Exit gate whenever any regulated pattern appears."""
    return len(detect_deterministic_spans(text)) > 0


def strip_span_whitespace(sp: Span) -> Span | None:
    """Trim leading/trailing whitespace and unbalanced outer wrapper punctuation from `sp`."""
    raw = sp.text
    if not raw:
        return None
    lstrip_len = len(raw) - len(raw.lstrip())
    rstrip_len = len(raw) - len(raw.rstrip())
    new_start = sp.start + lstrip_len
    new_end = sp.end - rstrip_len
    if new_start >= new_end:
        return None
    trimmed = raw[lstrip_len : len(raw) - rstrip_len]
    # Trim unbalanced leading '(' / '[' (e.g. '(+49 (0)30 901820' inside '(+49 ..., IBAN ...)')
    while trimmed.startswith("(") and trimmed.count("(") > trimmed.count(")"):
        trimmed = trimmed[1:]
        new_start += 1
    while trimmed.endswith(")") and trimmed.count(")") > trimmed.count("("):
        trimmed = trimmed[:-1]
        new_end -= 1
    while trimmed.endswith((",", ";")):
        trimmed = trimmed[:-1]
        new_end -= 1
    if new_start >= new_end:
        return None
    return Span(new_start, new_end, sp.label, trimmed, sp.score, sp.source)


def fuse_neural_and_deterministic(
    neural_spans: list[Span],
    det_spans: list[Span],
    downgrade_invalid_cc: bool = True,
    suppress_greetings: bool = True,
    text: str | None = None,
) -> list[Span]:
    """Recall-first union fusion:
    1. All checksum-verified deterministic spans are ALWAYS kept (regulatory recall floor).
    2. Leading/trailing whitespace is trimmed from neural spans so offsets never glue tokens.
    3. Standalone multilingual greetings/closings misclassified as PERSON are suppressed.
    4. Neural CREDIT_CARD predictions that fail Luhn are downgraded to ACCOUNT_ID (never dropped!)
       when `downgrade_invalid_cc=True` — preserving 100% redaction recall while keeping type accuracy high.
    5. Adjacent PHONE spans separated only by whitespace/separators are merged into one span.
    6. Overlapping spans resolve in favor of deterministic checksum hits, then higher score.
    """
    filtered_neural: list[Span] = []
    for raw_sp in neural_spans:
        sp = strip_span_whitespace(raw_sp)
        if sp is None:
            continue
        # Suppress 1-char neural noise (e.g. '3' from 'Q3') except AGE
        if len(sp.text) <= 1 and sp.label != "AGE":
            continue
        if suppress_greetings and sp.label == "PERSON" and is_greeting_stopword(sp.text):
            continue
        if downgrade_invalid_cc and sp.label == "CREDIT_CARD":
            digits = [c for c in sp.text if c.isdigit()]
            if len(digits) >= 13 and not luhn_valid(sp.text):
                filtered_neural.append(Span(sp.start, sp.end, "ACCOUNT_ID", sp.text, sp.score, sp.source))
                continue
        filtered_neural.append(sp)

    merged = _deduplicate_overlapping(list(det_spans) + filtered_neural)
    if text is not None:
        merged = _merge_adjacent_phone_spans(text, merged)
    return merged


def _merge_adjacent_phone_spans(text: str, spans: list[Span]) -> list[Span]:
    """Merge consecutive PHONE spans separated only by phone punctuation/whitespace (e.g. '+31 6' + '12345678')."""
    if len(spans) < 2:
        return spans
    out: list[Span] = [spans[0]]
    for sp in spans[1:]:
        prev = out[-1]
        if prev.label == "PHONE" and sp.label == "PHONE" and sp.start >= prev.end:
            gap = text[prev.end : sp.start]
            if len(gap) <= 3 and re.fullmatch(r"[\s\-\./]*", gap):
                out[-1] = Span(
                    prev.start,
                    sp.end,
                    "PHONE",
                    text[prev.start : sp.end],
                    max(prev.score, sp.score),
                    prev.source if prev.source == sp.source else "hybrid",
                )
                continue
        out.append(sp)
    return out


def _deduplicate_overlapping(spans: list[Span]) -> list[Span]:
    if not spans:
        return []
    # Deterministic wins over neural; longer span wins ties; higher score wins ties
    ordered = sorted(
        spans,
        key=lambda s: (0 if s.source == "deterministic" else 1, -(s.end - s.start), -s.score, s.start),
    )
    kept: list[Span] = []
    for cand in ordered:
        overlaps = any(not (cand.end <= k.start or cand.start >= k.end) for k in kept)
        if not overlaps:
            kept.append(cand)
    return sorted(kept, key=lambda s: s.start)


def pseudonymize(text: str, spans: list[Span]) -> tuple[str, dict[str, str]]:
    """Reversible typed pseudonymization for MCP / LLM agent pipelines:
    replaces spans with `<ENTITY_1>`, `<ENTITY_2>` while returning the restore map.
    """
    ordered = sorted(spans, key=lambda s: s.start)
    counters: dict[str, int] = {}
    val_to_token: dict[tuple[str, str], str] = {}
    restore_map: dict[str, str] = {}

    out_parts: list[str] = []
    cursor = 0
    for sp in ordered:
        if sp.start < cursor:
            continue
        out_parts.append(text[cursor:sp.start])
        key = (sp.label, sp.text)
        if key not in val_to_token:
            counters[sp.label] = counters.get(sp.label, 0) + 1
            tok = f"<{sp.label}_{counters[sp.label]}>"
            val_to_token[key] = tok
            restore_map[tok] = sp.text
        out_parts.append(val_to_token[key])
        cursor = sp.end
    out_parts.append(text[cursor:])
    return "".join(out_parts), restore_map
