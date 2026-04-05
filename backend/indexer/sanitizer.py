"""Sensitive data detection and masking.

Scans text for secrets, PII, and credentials before sending to LLM.
Masks detected values with placeholders and provides an unmasking map
so the final answer can reference file locations without leaking secrets.
"""

import logging
import re
from dataclasses import dataclass

logger = logging.getLogger(__name__)

# Each pattern: (name, regex, placeholder_prefix)
_PATTERNS: list[tuple[str, re.Pattern, str]] = [
    # API keys and tokens
    ("aws_access_key", re.compile(r"(?:AKIA)[A-Z0-9]{16}"), "[AWS_KEY]"),
    ("aws_secret_key", re.compile(r"(?:aws_secret_access_key|AWS_SECRET)\s*[=:]\s*['\"]?([A-Za-z0-9/+=]{40})['\"]?"), "[AWS_SECRET]"),
    ("github_token", re.compile(r"(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9_]{36,255}"), "[GITHUB_TOKEN]"),
    ("gitlab_token", re.compile(r"glpat-[A-Za-z0-9\-_]{20,}"), "[GITLAB_TOKEN]"),
    ("slack_token", re.compile(r"xox[baprs]-[A-Za-z0-9\-]{10,}"), "[SLACK_TOKEN]"),
    ("anthropic_key", re.compile(r"sk-ant-[A-Za-z0-9\-_]{20,}"), "[ANTHROPIC_KEY]"),
    ("openai_key", re.compile(r"sk-[A-Za-z0-9]{20,}"), "[OPENAI_KEY]"),
    ("google_api_key", re.compile(r"AIza[A-Za-z0-9\-_]{35}"), "[GOOGLE_API_KEY]"),
    ("stripe_key", re.compile(r"(?:sk|pk)_(?:test|live)_[A-Za-z0-9]{20,}"), "[STRIPE_KEY]"),
    ("generic_bearer", re.compile(r"Bearer\s+[A-Za-z0-9\-_.~+/]+=*", re.IGNORECASE), "[BEARER_TOKEN]"),

    # Connection strings and URLs with credentials
    ("db_connection", re.compile(r"(?:postgres|mysql|mongodb|redis|amqp)://[^\s'\"]+:[^\s'\"]+@[^\s'\"]+"), "[DB_CONNECTION]"),
    ("url_with_password", re.compile(r"https?://[^:\s]+:[^@\s]+@[^\s'\"]+"), "[URL_WITH_CREDS]"),

    # Private keys
    ("private_key", re.compile(r"-----BEGIN (?:RSA |EC |DSA |OPENSSH )?PRIVATE KEY-----"), "[PRIVATE_KEY_BLOCK]"),

    # Passwords and secrets in assignments
    ("password_assignment", re.compile(
        r"""(?:password|passwd|pwd|secret|token|api_key|apikey|auth_token|access_token|private_key|client_secret)\s*[=:]\s*['"]([^'"]{8,})['"]""",
        re.IGNORECASE,
    ), "[SECRET_VALUE]"),

    # Environment variable values with secrets
    ("env_secret", re.compile(
        r"""(?:PASSWORD|SECRET|TOKEN|API_KEY|APIKEY|PRIVATE_KEY|CLIENT_SECRET|AUTH)\s*=\s*['"]?([^\s'"]{8,})['"]?""",
    ), "[ENV_SECRET]"),

    # Email addresses
    ("email", re.compile(r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}"), "[EMAIL]"),

    # IP addresses (not localhost or common private ranges in code)
    ("ip_address", re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\.){3}(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\b"), None),

    # Phone numbers
    ("phone", re.compile(r"(?:\+\d{1,3}[\s\-]?)?\(?\d{3}\)?[\s\-.]?\d{3}[\s\-.]?\d{4}\b"), "[PHONE]"),

    # SSN
    ("ssn", re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[SSN]"),

    # Credit card numbers (basic)
    ("credit_card", re.compile(r"\b(?:\d[ -]*?){13,16}\b"), None),
]

# IPs to skip (localhost, common private ranges in code examples)
_SAFE_IPS = frozenset({"127.0.0.1", "0.0.0.0", "localhost", "10.0.0.1", "192.168.1.1", "192.168.0.1"})

# Credit card prefixes (basic Luhn-skip; just check common BIN ranges)
_CC_PREFIXES = ("4", "5", "37", "6011", "3528")


def _is_likely_credit_card(match: str) -> bool:
    digits = re.sub(r"[\s\-]", "", match)
    if len(digits) < 13 or len(digits) > 16:
        return False
    if not any(digits.startswith(p) for p in _CC_PREFIXES):
        return False
    # Simple Luhn check
    total = 0
    for i, d in enumerate(reversed(digits)):
        n = int(d)
        if i % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


@dataclass(frozen=True)
class SanitizeResult:
    cleaned_text: str
    masked_count: int
    masked_types: frozenset[str]


def sanitize_text(text: str) -> SanitizeResult:
    """Detect and mask sensitive data in text before sending to LLM."""
    masked_count = 0
    masked_types: set[str] = set()
    result = text

    for name, pattern, placeholder in _PATTERNS:
        matches = list(pattern.finditer(result))
        if not matches:
            continue

        for match in reversed(matches):  # Reverse to preserve indices
            matched_text = match.group(0)

            # Special handling for IPs
            if name == "ip_address":
                if matched_text in _SAFE_IPS:
                    continue
                placeholder = "[IP_ADDRESS]"

            # Special handling for credit cards
            if name == "credit_card":
                if not _is_likely_credit_card(matched_text):
                    continue
                placeholder = "[CREDIT_CARD]"

            # For patterns with capture groups, mask only the captured group
            if match.lastindex and match.lastindex >= 1:
                start, end = match.start(1), match.end(1)
            else:
                start, end = match.start(), match.end()

            result = result[:start] + placeholder + result[end:]
            masked_count += 1
            masked_types.add(name)

    if masked_count > 0:
        logger.info("Sanitized %d sensitive values (%s)", masked_count, ", ".join(sorted(masked_types)))

    return SanitizeResult(
        cleaned_text=result,
        masked_count=masked_count,
        masked_types=frozenset(masked_types),
    )


def sanitize_chunks(chunks: list[dict]) -> list[dict]:
    """Sanitize a list of chunk metadata dicts, masking sensitive data in the text field."""
    sanitized = []
    for chunk in chunks:
        result = sanitize_text(chunk["text"])
        sanitized.append({**chunk, "text": result.cleaned_text})
    return sanitized
