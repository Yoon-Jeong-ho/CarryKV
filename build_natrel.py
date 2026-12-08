"""Rebuild the NatRel pairs from their fixed H0 dialogues and the two original seeds."""

import argparse
import json
import random
import re
from pathlib import Path

SCENARIO_SEED = 2026112511
N = 120
SHARDS = 4

NAMES = ['Ana', 'Ben', 'Chloe', 'David', 'Elena', 'Farid', 'Grace', 'Hiro', 'Ines', 'Jonas', 'Kavya', 'Liam',
         'Mina', 'Noah', 'Olga', 'Pablo', 'Quinn', 'Rosa', 'Samir', 'Tara', 'Umar', 'Vera', 'Wade', 'Xenia',
         'Yusuf', 'Zoe', 'Amara', 'Bruno', 'Carmen', 'Dmitri', 'Esther', 'Felix', 'Gwen', 'Hassan', 'Ivy', 'Jorge']
RELATIONS = {
    'city': {'label': 'city of residence', 'plural': 'Cities', 'question': 'Which city does {e} live in?',
             'values': ['Lisbon', 'Oslo', 'Kyoto', 'Lima', 'Nairobi', 'Toronto', 'Prague', 'Hanoi', 'Denver', 'Seville',
                        'Perth', 'Dakar', 'Zurich', 'Busan', 'Quito', 'Tallinn']},
    'job': {'label': 'occupation', 'plural': 'Jobs', 'question': "What is {e}'s job?",
            'values': ['nurse', 'pilot', 'baker', 'dentist', 'lawyer', 'plumber', 'teacher', 'chef', 'carpenter',
                       'translator', 'geologist', 'florist', 'paramedic', 'tailor', 'surveyor', 'welder']},
    'pet': {'label': 'pet', 'plural': 'Pets', 'question': 'What kind of pet does {e} have?',
            'values': ['parrot', 'rabbit', 'hamster', 'turtle', 'beagle', 'goldfish', 'ferret', 'gecko', 'canary',
                       'tortoise', 'poodle', 'chinchilla']},
    'instrument': {'label': 'musical instrument', 'plural': 'Instruments', 'question': 'Which instrument does {e} play?',
                   'values': ['cello', 'trumpet', 'banjo', 'flute', 'drums', 'harp', 'violin', 'saxophone', 'mandolin',
                              'clarinet', 'piano', 'trombone']},
    'month': {'label': 'birthday month', 'plural': 'Birthday months', 'question': "In which month is {e}'s birthday?",
              'values': ['January', 'February', 'March', 'April', 'June', 'July', 'August', 'September', 'October',
                         'November', 'December']},
    'language': {'label': 'language being learned', 'plural': 'Languages', 'question': 'Which language is {e} learning?',
                 'values': ['Swahili', 'Korean', 'Finnish', 'Turkish', 'Greek', 'Polish', 'Hindi', 'Dutch', 'Czech',
                            'Thai', 'Hebrew', 'Danish']},
    'sport': {'label': 'sport', 'plural': 'Sports', 'question': 'Which sport does {e} do?',
              'values': ['fencing', 'rowing', 'badminton', 'judo', 'curling', 'squash', 'karate', 'surfing', 'bowling',
                         'cricket', 'handball', 'climbing']},
    'dish': {'label': 'dish to bring', 'plural': 'Dishes', 'question': 'Which dish is {e} bringing?',
             'values': ['lasagna', 'paella', 'dumplings', 'tiramisu', 'falafel', 'ramen', 'tacos', 'goulash', 'risotto',
                        'baklava', 'gazpacho', 'pierogi']},
}
THEMES = ['planning a reunion of old friends', 'organising a neighbourhood potluck', 'onboarding new colleagues to a team',
          'arranging a weekend hiking trip', 'catching up after a long time', 'preparing a surprise party',
          'setting up a volunteer group', 'planning a family gathering', 'coordinating a book club',
          'organising a carpool for a conference', 'introducing flatmates to each other', 'planning a study group']


def scenarios():
    rng = random.Random(SCENARIO_SEED)
    specs = []
    relation_names = sorted(RELATIONS)
    for i in range(N):
        ra, rb_ = rng.sample(relation_names, 2)
        people = rng.sample(NAMES, 4)
        va = rng.sample(RELATIONS[ra]['values'], 4)
        vb = rng.sample(RELATIONS[rb_]['values'], 4)
        facts = []
        for j, person in enumerate(people):
            facts.append({'fact_id': f'f{2 * j:02d}', 'entity': person, 'relation': ra, 'value': va[j]})
            facts.append({'fact_id': f'f{2 * j + 1:02d}', 'entity': person, 'relation': rb_, 'value': vb[j]})
        order = [f['fact_id'] for f in facts]
        rng.shuffle(order)
        swap_relation = rng.choice([ra, rb_])
        a, b = rng.sample(range(4), 2)
        specs.append({'id': f'natrel_{i:04d}', 'theme': rng.choice(THEMES), 'people': people,
                      'relations': [ra, rb_], 'facts': facts, 'mention_order': order,
                      'swap': {'relation': swap_relation, 'entities': [people[a], people[b]]}})
    return specs


def writer_inputs(specs):
    per = N // SHARDS
    for k in range(SHARDS):
        public = []
        for s in specs[k * per:(k + 1) * per]:
            by = {f['fact_id']: f for f in s['facts']}
            public.append({'id': s['id'], 'theme': s['theme'], 'people': s['people'],
                           'facts_in_mention_order': [
                               {'person': by[f]['entity'], 'attribute': RELATIONS[by[f]['relation']]['label'],
                                'value': by[f]['value']} for f in s['mention_order']]})
        yield public


def word_re(value):
    flags = 0 if value[0].isupper() else re.IGNORECASE
    return re.compile(r'(?<![A-Za-z0-9])' + re.escape(value) + r'(?![A-Za-z0-9])', flags)


def sentences(text):
    return [m.group(0) for m in re.finditer(r'[^.!?\n]+[.!?]*', text) if m.group(0).strip()]


def check(spec, relations, text):
    errors = []
    turns = [t.strip() for t in re.split(r'\n\s*\n', text.strip()) if t.strip()]
    if not 12 <= len(turns) <= 28:
        errors.append(f'turn count {len(turns)} outside 12-28')
    for i, t in enumerate(turns):
        want = 'User:' if i % 2 == 0 else 'Assistant:'
        if not t.startswith(want):
            errors.append(f'turn {i} must start with "{want}"')
            break
    words = len(text.split())
    if not 380 <= words <= 760:
        errors.append(f'word count {words} outside 380-760')
    people = spec['people']
    own_values = {f['value'] for f in spec['facts']}
    for f in spec['facts']:
        hits = list(word_re(f['value']).finditer(text))
        if len(hits) != 1:
            errors.append(f"value '{f['value']}' occurs {len(hits)} times (must be exactly 1)")
            continue
        for t in turns:
            if t.startswith('Assistant:') and word_re(f['value']).search(t):
                errors.append(f"value '{f['value']}' appears in an Assistant turn")
        sent = next((s for s in sentences(text) if word_re(f['value']).search(s)), '')
        if not word_re(f['entity']).search(sent):
            errors.append(f"sentence with '{f['value']}' does not contain the name '{f['entity']}'")
        others = [p for p in people if p != f['entity'] and word_re(p).search(sent)]
        if others:
            errors.append(f"sentence with '{f['value']}' also names {others}")
    for p in people:
        if not word_re(p).search(text):
            errors.append(f"name '{p}' missing")
    for name, rel in relations.items():
        for v in rel['values']:
            if v not in own_values and word_re(v).search(text):
                errors.append(f"foreign pool value '{v}' ({name}) must not appear")
    if re.search(r'^\s*[-*\d]+[.)]?\s', text, flags=re.M):
        errors.append('list formatting is not allowed')
    return errors


QUESTION_SEED = 2026112512


def join(items):
    items = sorted(items, key=str.casefold)
    return ', '.join(items[:-1]) + ' and ' + items[-1]


def memory_text(spec, relations):
    parts = ['The user talked about four people: ' + join(spec['people']) + '.']
    for rel in spec['relations']:
        values = [f['value'] for f in spec['facts'] if f['relation'] == rel]
        parts.append(f"{relations[rel]['plural']} mentioned: {join(values)}.")
    return ' '.join(parts)


def mapping_text(spec, facts):
    rows = []
    for person in sorted(spec['people'], key=str.casefold):
        vals = [f['value'] for rel in spec['relations'] for f in facts if f['entity'] == person and f['relation'] == rel]
        rows.append(f"{person}: {', '.join(vals)}")
    return '; '.join(rows)


def swap_text(text, a, b):
    marker = '\u0000SWAP\u0000'
    ra, rb_ = word_re(a), word_re(b)
    if len(ra.findall(text)) != 1 or len(rb_.findall(text)) != 1:
        raise ValueError('swap values must occur exactly once')
    out = ra.sub(marker, text)
    out = rb_.sub(a, out)
    return out.replace(marker, b)


def rebuild(specs, originals):
    relations = RELATIONS
    rng = random.Random(QUESTION_SEED)
    pairs = []
    for spec, original in zip(specs, originals):
        if original['id'] != spec['id']:
            raise ValueError(f"unexpected pair at {spec['id']}")
        text = original['H0']['history_text'].strip() + '\n'
        errors = check(spec, relations, text)
        if errors:
            raise ValueError(f"{spec['id']}: {errors}")
        rel = spec['swap']['relation']
        ea, eb = spec['swap']['entities']
        by = {(f['entity'], f['relation']): f for f in spec['facts']}
        va, vb = by[(ea, rel)]['value'], by[(eb, rel)]['value']
        facts1 = [dict(f) for f in spec['facts']]
        for f in facts1:
            if f['relation'] == rel and f['entity'] == ea:
                f['value'] = vb
            elif f['relation'] == rel and f['entity'] == eb:
                f['value'] = va
        changed = [by[(ea, rel)]['fact_id'], by[(eb, rel)]['fact_id']]
        others = [f for f in spec['facts'] if f['fact_id'] not in changed]
        other_rel = [r for r in spec['relations'] if r != rel][0]
        same_rel = [f for f in others if f['relation'] == rel]
        cross_rel = [f for f in others if f['relation'] == other_rel]
        unchanged = [rng.choice(same_rel)['fact_id'], rng.choice(cross_rel)['fact_id']]

        def questions(facts):
            fb = {f['fact_id']: f for f in facts}
            out = []
            for i, (fid, kind) in enumerate([(changed[0], 'changed'), (changed[1], 'changed'),
                                             (unchanged[0], 'unchanged'), (unchanged[1], 'unchanged')]):
                f = fb[fid]
                out.append({'id': f'q{i}', 'fact_id': fid, 'entity': f['entity'], 'relation': f['relation'],
                            'gold': f['value'], 'intervention_target': kind,
                            'question': relations[f['relation']]['question'].format(e=f['entity']),
                            'candidates': sorted(x['value'] for x in facts if x['relation'] == f['relation'])})
            return out
        h1 = swap_text(text, va, vb)
        pairs.append({'id': spec['id'], 'theme': spec['theme'], 'relations': spec['relations'], 'people': spec['people'],
                      'swap': spec['swap'], 'memory_text': memory_text(spec, relations),
                      'H0': {'history_text': text, 'facts': spec['facts'], 'questions': questions(spec['facts']),
                             'mapping_text': mapping_text(spec, spec['facts'])},
                      'H1': {'history_text': h1, 'facts': facts1, 'questions': questions(facts1),
                             'mapping_text': mapping_text(spec, facts1)}})
    return pairs


def verify(data, output=None):
    folder = Path(data) / "inputs" / "natrel"
    specs = scenarios()
    for i, public in enumerate(writer_inputs(specs)):
        stored = folder / "specs" / f"writer_specs_{i}.json"
        if json.loads(stored.read_text(encoding="utf-8")) != public:
            raise ValueError(f"writer inputs differ in {stored.name}")
    source = (folder / "natrel_pairs.jsonl").read_bytes()
    originals = [json.loads(line) for line in source.splitlines()]
    if len(originals) != len(specs):
        raise ValueError("unexpected number of NatRel pairs")
    pairs = rebuild(specs, originals)
    encoded = "".join(json.dumps(p, ensure_ascii=False) + "\n" for p in pairs).encode("utf-8")
    if encoded != source:
        raise ValueError("reconstructed pairs differ from the archived JSONL")
    if output is not None:
        with Path(output).open("xb") as stream:
            stream.write(encoded)
    return len(pairs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parent / "data")
    parser.add_argument("--output", type=Path, help="Optional new file for the verified JSONL")
    args = parser.parse_args()
    print(f"Verified {verify(args.data, args.output)} NatRel pairs byte for byte.")
