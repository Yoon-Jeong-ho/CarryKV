from __future__ import annotations


def source_role_sets(row):
    result = {}
    for fact in row["facts"]:
        role = result.setdefault(fact["relation"], {"entities": set(), "values": set()})
        role["entities"].add(fact["entity"])
        role["values"].add(fact["value"])
    return result
