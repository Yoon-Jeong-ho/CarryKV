from __future__ import annotations

import re
import unicodedata

ROLE_ALIASES = {
    "project-owner": ("owner", "project-owner", "project owner"),
    "ticket-assignee": ("assignee", "ticket-assignee", "ticket assignee"),
    "record-identifier": ("identifier", "record-identifier", "record identifier", "id"),
    "task-deadline": ("deadline", "task-deadline", "task deadline"),
    "entity-status": ("status", "entity-status", "entity status"),
}

WEEKDAYS = {
    "mon": "monday",
    "tue": "tuesday",
    "tues": "tuesday",
    "wed": "wednesday",
    "weds": "wednesday",
    "thu": "thursday",
    "thur": "thursday",
    "thurs": "thursday",
    "fri": "friday",
    "sat": "saturday",
    "sun": "sunday",
}


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def presentation(text, config):
    value = normalize(text)

    if value and value[-1] in config["scoring"]["terminal_punctuation"]:
        value = value[:-1].rstrip()
    wrapped = len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'`"
    if wrapped:
        value = value[1:-1].strip()
    if wrapped and value and value[-1] in config["scoring"]["terminal_punctuation"]:
        value = value[:-1].rstrip()
    return value


def canonical_value(value, relation, config):
    if not re.fullmatch(r"[a-z]+|[0-9]{2}", value):
        return None
    if relation == "task-deadline" and config["scoring"]["weekday_aliases"]:
        return WEEKDAYS.get(value, value)
    return value


def parse_answer(answer, query, config):
    """Return a single whole value under an anchored declared grammar."""
    s = presentation(answer, config)
    entity, relation = normalize(query["entity"]), query["relation"]
    expected_roles = set(ROLE_ALIASES[relation])
    value = canonical_value(s, relation, config)
    if value is not None:
        return value, "bare_label"
    field = re.fullmatch(r"(.+?)\s*[:=]\s*([a-z]+|[0-9]{2})", s)
    if field:
        prefix, candidate = field.groups()
        prefix = prefix.strip()
        ok = prefix == entity or prefix in expected_roles
        ok |= any(
            prefix == role + " " + entity or prefix == entity + "." + role for role in expected_roles
        )
        if not ok:
            return None, "wrong_or_unregistered_entity_relation_prefix"
        return canonical_value(candidate, relation, config), "queried_field_echo"
    nouns = {
        "project-owner": ("project",),
        "ticket-assignee": ("ticket",),
        "record-identifier": ("record",),
        "task-deadline": ("task",),
        "entity-status": ("item", "entity"),
    }[relation]

    for role in expected_roles:
        for subject in ("", *(f" of {noun} {entity}" for noun in nouns)):
            pattern = r"(?:the )?" + re.escape(role + subject) + r" is ([a-z]+|[0-9]{2})"
            match = re.fullmatch(pattern, s)
            if match:
                return canonical_value(match[1], relation, config), "one_queried_clause"
    return None, "unregistered_or_multiple_answer_format"


def score_answer(answer, query, config):
    from surface import VALUE_POOLS

    relation = query["relation"]
    candidate, reason = parse_answer(answer, query, config)
    gold = canonical_value(normalize(query["gold"]), relation, config)
    if gold is None or gold not in {normalize(v) for v in VALUE_POOLS[relation]}:
        raise ValueError("gold is outside the registered canonical role domain")
    strict = " ".join(answer.strip().casefold().split())
    strict_gold = " ".join(query["gold"].strip().casefold().split())
    domain = {normalize(v) for v in VALUE_POOLS[relation]}
    return {
        "canonical_content_correct": candidate == gold,
        "canonical_answer": candidate,
        "canonical_parse_rule": reason,
        "strict_exact_match": strict == strict_gold,
        "exact_answer": strict == strict_gold,
        "normalized_answer": strict,
        "format_error": re.fullmatch(r"[a-z]+|[0-9]{2}", strict) is None,
        "value_type_error": candidate is not None and candidate not in domain,
        "content_error": candidate != gold,
        "scorer_version": config["scoring"]["version"],
    }
