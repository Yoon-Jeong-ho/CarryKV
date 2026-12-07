from __future__ import annotations

import re

from .extra_memory_writer import ROLE_ORDER

# Registered formats: plain/Markdown role heading; optional colon/newline;
# E/V labels with optional colon/whitespace; comma or semicolon between pools.
# Bodies are literal comma-separated strings (including multiword literals).
# JSON, prose-derived role inference and index-wise mapping repair are NOT used.
SECTION = re.compile(
    r"(?:[ \t]*(?:#{1,6}[ \t]+|[-*][ \t]+))?"
    r"(?:\*\*|__)?\b([A-Za-z][A-Za-z_-]*)(?:\*\*|__)?\s*:?\s+"
    r"(?:\*\*|__)?([EV])(?:\*\*|__)?\s*:?\s*\[([^\[\]]*)\]"
    r"\s*[,;]?\s*"
    r"(?:\*\*|__)?([EV])(?:\*\*|__)?\s*:?\s*\[([^\[\]]*)\]"
)
CUE = re.compile(
    r"\brespectively\b|matched pairs?|corresponding (?:index|indices)|"
    r"\b(?:bijection|one-to-one|unique assignment|unique mapping)\b",
    re.I,
)


def parse_inventory(summary):
    if not isinstance(summary, str):
        raise ValueError("summary text required")
    sections, reasons, spans, records = {}, [], [], []
    role_syntax = {}
    for match in SECTION.finditer(summary):
        role = match[1].casefold()
        spans.append((match.start(), match.end()))
        failures = []
        if role not in ROLE_ORDER:
            failures.append("unknown_role:" + role)
        if match[2] == match[4]:
            failures.append("missing_independent_E_V:" + role)
            role_syntax.setdefault(role, []).extend(failures)
            reasons.extend(failures)
            continue
        section = {"span": [match.start(), match.end()], "order": [match[2], match[4]], "role": role}
        for kind, body in ((match[2], match[3]), (match[4], match[5])):
            literals = [v.strip() for v in body.split(",")] if body.strip() else []
            if any(not v for v in literals):
                failures.append("empty_literal:" + role + ":" + kind)
            section[kind] = literals
            if len({v.casefold() for v in literals}) != len(literals):
                failures.append("duplicate_literal:" + role + ":" + kind)
            if len(literals) < 2:
                failures.append("pool_too_small:" + role + ":" + kind)
        records.append(section)
        if role in sections:
            failures.append("duplicate_role:" + role)
        else:
            sections[role] = section
        role_syntax.setdefault(role, []).extend(failures)
        reasons.extend(failures)
    cursor, residual = 0, []
    for start, end in spans:
        residual.append(summary[cursor:start])
        cursor = end
    residual.append(summary[cursor:])
    residual_text = "\n".join(t.strip() for t in residual if t.strip())
    if residual_text:
        reasons.append("residual_text_or_binding")
    if CUE.search(summary):
        reasons.append("explicit_mapping_or_order_cue")
    if not sections:
        reasons.append("no_complete_typed_global_pool")
    return {
        "sections": sections,
        "section_records": records,
        "role_syntax_reasons": role_syntax,
        "reasons": sorted(set(reasons)),
        "residual": residual_text,
        "syntax_valid": not reasons,
        "registered_surface_formats": "plain_markdown_colon_newline_comma_v1",
    }
