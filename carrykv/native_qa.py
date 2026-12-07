from __future__ import annotations

import re


def parse_free_answer(answer: str) -> str | None:
    """Only an isolated two-digit answer, optional final period, is accepted."""
    match = re.fullmatch(r"\s*([0-9]{2})\.?\s*", answer)
    return match.group(1) if match else None
