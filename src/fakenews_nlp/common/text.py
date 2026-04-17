from __future__ import annotations

import html
import re
import unicodedata


URL_PATTERN = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
MULTISPACE_PATTERN = re.compile(r"\s+")
CONTROL_PATTERN = re.compile(r"[\x00-\x1f\x7f-\x9f]")


def clean_text(text: object, lowercase: bool = False, remove_urls: bool = True) -> str:
    if text is None:
        return ""

    value = str(text)
    value = html.unescape(value)
    value = unicodedata.normalize("NFKC", value)
    value = value.replace("\r", " ").replace("\n", " ").replace("\t", " ")
    value = CONTROL_PATTERN.sub(" ", value)
    if remove_urls:
        value = URL_PATTERN.sub(" ", value)
    value = MULTISPACE_PATTERN.sub(" ", value).strip()
    if lowercase:
        value = value.lower()
    return value


def join_title_and_text(title: str, text: str) -> str:
    title = clean_text(title, lowercase=False, remove_urls=False)
    text = clean_text(text, lowercase=False, remove_urls=False)
    if title and text:
        return f"{title} [SEP] {text}"
    return title or text


def liar_to_binary(label_text: str, half_true_policy: str = "drop") -> int | None:
    normalized = clean_text(label_text, lowercase=True, remove_urls=False)
    if normalized in {"false", "pants on fire", "pants-fire", "barely true", "barely-true"}:
        return 1
    if normalized in {"true", "mostly true", "mostly-true"}:
        return 0
    if normalized in {"half true", "half-true"}:
        if half_true_policy == "fake":
            return 1
        if half_true_policy == "real":
            return 0
        return None
    return None


def build_query_text(task_type: str, title: str, text: str) -> str:
    if task_type == "claim_veracity":
        return text
    return title or text
