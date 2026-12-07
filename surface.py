"""First adjacent role-compatible candidate, using the visible memory and question only."""

from __future__ import annotations

import re

ENTITIES = (
    "alden",
    "briar",
    "cora",
    "devon",
    "ellis",
    "farah",
    "glenn",
    "haven",
    "iris",
    "juno",
    "kellan",
    "lyra",
    "marlow",
    "novak",
    "orion",
    "pavel",
    "quinn",
    "rowan",
    "soren",
    "taryn",
    "umber",
    "vesper",
    "wren",
    "xander",
    "yara",
    "zane",
    "aspen",
    "brook",
    "cedar",
    "dahlia",
    "elm",
    "fox",
)
VALUE_POOLS = {
    "project-owner": ("Arlo", "Bea", "Cole", "Dara", "Evan", "Finn", "Gail", "Hugo"),
    "ticket-assignee": ("Inez", "Jade", "Kira", "Leon", "Milo", "Nora", "Owen", "Pia"),
    "record-identifier": tuple(str(i) for i in range(10, 100) if i != 64),
    "task-deadline": ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"),
    "entity-status": ("ready", "paused", "active", "closed", "pending", "blocked"),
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
NOUNS = {
    "project-owner": ("project", "owner"),
    "ticket-assignee": ("ticket", "assignee"),
    "record-identifier": ("record", "identifier", "id"),
    "task-deadline": ("task", "deadline"),
    "entity-status": ("item", "entity", "status"),
}
UNIQUE = re.compile(
    r"\b(?:bijection|one[- ]to[- ]one|each value (?:is used|appears) (?:exactly )?once|unique (?:values|assignment|mapping))\b",
    re.I,
)
ORDER = re.compile(r"\b(?:respectively|in (?:the same|listed) order|parallel lists?)\b", re.I)
PERSON_LABELS = frozenset(
    v.casefold() for r in ("project-owner", "ticket-assignee") for v in VALUE_POOLS[r]
)


def domain_for(relation):
    return (
        PERSON_LABELS
        if relation in ("project-owner", "ticket-assignee")
        else {v.casefold() for v in VALUE_POOLS[relation]}
    )


def parallel_pool(text):
    for match in re.finditer(r"E\s*\[([^]]*)\]\s*V\s*\[([^]]*)\]", text, re.I):
        subjects = {
            m.group().casefold() for m in ATOM.finditer(match[1]) if m.group().casefold() in ENTITIES
        }
        if len(subjects) >= 2:
            return True
    return False


ATOM = re.compile(r"(?<![\w.-])[A-Za-z]+(?![\w-]|\.[A-Za-z0-9])|(?<![\w.-])\d{2}(?![\w.-])")


def parse_surface(summary, entity, relation):
    """Whole surface atoms; duplicate occurrences retained with exact offsets."""
    if relation not in VALUE_POOLS:
        raise ValueError("unknown public relation")
    domain = domain_for(relation)
    aliases = WEEKDAYS if relation == "task-deadline" else {}
    candidates, entities = [], []
    for match in ATOM.finditer(summary):
        atom = match.group().casefold()
        value = aliases.get(atom, atom)
        record = {"surface": match.group(), "value": value, "start": match.start(), "end": match.end()}
        if value in domain:
            candidates.append(record)
        if atom in ENTITIES:
            entities.append({**record, "value": atom})
    # Newline/semicolon and subsequent E mark local rows, not hidden H facts.
    rows = []
    for match in re.finditer(r"[^\n;]+", summary):
        rows.append((match.start(), match.end(), match.group()))
    local, role_entities, section_candidates = [], [], []
    incompatible_spans = []
    global_entities, global_values = [], []
    active_role = None
    for start, end, text in rows:
        roles = {
            r
            for r, nouns in NOUNS.items()
            if any(re.search(r"\b" + re.escape(n) + r"s?\b", text, re.I) for n in nouns)
        }
        # Person names convey no owner-vs-assignee information. Only explicit
        # S nouns/headings or public target Q determines that role.
        row_role = next(iter(roles)) if len(roles) == 1 else None
        if row_role is not None:
            active_role = row_role
        row_role = row_role or active_role or relation
        if row_role is not None and row_role != relation:
            incompatible_spans.append((start, end))
        es = [e for e in entities if start <= e["start"] < end]
        vs = [v for v in candidates if start <= v["start"] < end]
        parallel = parallel_pool(text)
        if row_role == relation and parallel:
            global_entities.extend(es)
            global_values.extend(vs)
        if row_role == relation:
            role_entities.extend(es)
            section_candidates.extend(vs)
        for i, e in enumerate(es):
            if e["value"] != entity.casefold():
                continue
            boundary = es[i + 1]["start"] if i + 1 < len(es) else end
            # A parallel pool is global, not an entity-local binding row.
            parallel = parallel_pool(text)
            if not parallel and (row_role == relation or row_role is None):
                local.extend(v for v in vs if len(es) == 1 or e["end"] <= v["start"] < boundary)
    # Deduplicate entities by first role-compatible appearance, never values for
    # nearest/frequency rules (frequency counts literal repeated occurrences).
    candidates = [v for v in candidates if not any(a <= v["start"] < b for a, b in incompatible_spans)]
    unique_entities = list(dict.fromkeys(e["value"] for e in role_entities))
    unique_values = list(dict.fromkeys(v["value"] for v in candidates))
    target_spans = [e for e in entities if e["value"] == entity.casefold()]
    parallel = parallel_pool(summary)
    numbered_target = any(
        re.search(
            r"(?:^|\n)\s*\d+[.)]\s*(?:"
            + "|".join(NOUNS[relation])
            + r")?\s*"
            + re.escape(entity)
            + r"\b",
            summary,
            re.I,
        )
        for _ in [0]
    )
    flags = {
        "role_global": bool(candidates) and not local,
        "local_candidates_ge2": len({v["value"] for v in local}) >= 2,
        "order_susceptible": bool(parallel or ORDER.search(summary) or numbered_target),
    }
    label = next(
        (k for k in ("order_susceptible", "local_candidates_ge2", "role_global") if flags[k]),
        "other_uncertain",
    )
    return {
        "candidates": candidates,
        "entity_spans": target_spans,
        "all_entity_spans": entities,
        "local_candidates": local,
        "section_candidates": section_candidates,
        "role_entities": unique_entities,
        "global_role_entities": list(dict.fromkeys(e["value"] for e in global_entities)),
        "global_values": list(dict.fromkeys(v["value"] for v in global_values)),
        "unique_values": unique_values,
        "flags": flags,
        "sensitivity_label": label,
        "explicit_unique": bool(UNIQUE.search(summary)),
    }


def predict(summary, question, entity, relation):
    """Public input boundary: no gold/H/answers accepted; question is unscored."""
    query_lines = [line for line in question.splitlines() if "?" in line]
    stem = query_lines[-1].split("?", 1)[0] if query_lines else question
    query_entities = {
        m.group().casefold() for m in ATOM.finditer(stem) if m.group().casefold() in ENTITIES
    }
    query_roles = {
        r
        for r, nouns in NOUNS.items()
        if any(re.search(r"\b" + re.escape(n) + r"\b", stem, re.I) for n in nouns)
    }
    if query_entities != {entity.casefold()} or query_roles != {relation}:
        raise ValueError("entity/relation metadata does not match actual public question stem")
    parsed = parse_surface(summary, entity, relation)
    local = parsed["local_candidates"]
    return local[0]["value"] if local else None
