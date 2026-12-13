"""Solstrel PII Redactor EU — Zero-PyTorch CPU Multilingual PII & Secrets Redaction SDK."""
from .checksum_validators import CANONICAL_29_ENTITIES, CRITICAL_TIER_ENTITIES, Span, detect_deterministic_spans, pseudonymize
from .redactor import PIIRedactor, RedactionPolicy
__all__ = ["PIIRedactor", "RedactionPolicy", "Span", "CANONICAL_29_ENTITIES", "CRITICAL_TIER_ENTITIES", "detect_deterministic_spans", "pseudonymize"]
__version__ = "1.0.0"
