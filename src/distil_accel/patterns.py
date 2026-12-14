from __future__ import annotations

import re
from collections.abc import Callable

URL_RE = re.compile(
    r"(?i)(?:https?://|www\.)\S+|(?:[a-z0-9-]+\.)+(?:com|net|org|ru|рф|io|me|app)\b\S*"
)
TOKEN_RE = re.compile(r"[^\s,;:!?()\[\]{}<>]+")
NUMBER_RE = re.compile(r"(?<!\w)(?:\+?\d[\d\s().,/-]{2,}\d|\d{3,})(?!\w)")

SPECIALISTS = ("url", "obfuscation", "numeric", "semantic")


def _has_latin(token: str) -> bool:
    return bool(re.search(r"[A-Za-z]", token))


def _has_cyrillic(token: str) -> bool:
    return bool(re.search(r"[А-Яа-яЁё]", token))


def _looks_obfuscated(token: str) -> bool:
    has_alpha = bool(re.search(r"[A-Za-zА-Яа-яЁё]", token))
    has_digit = bool(re.search(r"\d", token))
    mixed_scripts = _has_latin(token) and _has_cyrillic(token)
    alpha_numeric = has_alpha and has_digit and len(token) >= 4
    separators_inside = bool(re.search(r"[A-Za-zА-Яа-яЁё][._-][A-Za-zА-Яа-яЁё]", token))
    return mixed_scripts or alpha_numeric or separators_inside


def extract_url(text: str) -> str:
    return " ".join(match.group(0) for match in URL_RE.finditer(text))


def extract_obfuscation(text: str) -> str:
    return " ".join(token for token in TOKEN_RE.findall(text) if _looks_obfuscated(token))


def extract_numeric(text: str) -> str:
    return " ".join(match.group(0) for match in NUMBER_RE.finditer(text))


def extract_semantic(text: str) -> str:
    return text


EXTRACTORS: dict[str, Callable[[str], str]] = {
    "url": extract_url,
    "obfuscation": extract_obfuscation,
    "numeric": extract_numeric,
    "semantic": extract_semantic,
}


def pattern_routes(text: str) -> list[str]:
    """Return cheap specialist routes; semantic is a fallback route."""
    routes = [name for name in SPECIALISTS[:-1] if EXTRACTORS[name](text)]
    return routes or ["semantic"]


def routed_text(text: str, specialist: str) -> str:
    try:
        extracted = EXTRACTORS[specialist](text)
    except KeyError as error:
        raise ValueError(f"unknown specialist: {specialist}") from error
    return extracted or text

