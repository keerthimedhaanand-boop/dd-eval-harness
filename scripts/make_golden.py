"""Build the synthetic golden dataset (deterministic).

Every subject, person and figure is fictional. Each record holds the
sources a due-diligence summary may cite, a summary split into
sentences, and a human-style label for each sentence:

    grounded      every claim is supported by the cited source(s)
    hallucinated  some claim is unsupported, contradicted, mis-cited
                  or about the wrong entity (a namesake)

Run:  python scripts/make_golden.py   ->  data/golden/v1/golden.jsonl
"""
from __future__ import annotations

import json
import random
from pathlib import Path

SEED = 20261126
N_RECORDS = 150
OUT = Path(__file__).resolve().parents[1] / "data" / "golden" / "v1" / "golden.jsonl"

PREFIX = ["Arden", "Bramley", "Calder", "Dunmore", "Ellery", "Fenwick", "Garrow", "Halden",
          "Ivers", "Jarrow", "Kestrel", "Langley", "Merrow", "Northam", "Orwell", "Pennant",
          "Quarry", "Radley", "Selwyn", "Thorne", "Ulverston", "Vance", "Westcott", "Yarrow"]
SUFFIX = ["Analytics", "Logistics", "Capital", "Biotech", "Foods", "Energy", "Systems",
          "Holdings", "Robotics", "Freight", "Health", "Payments"]
SECTOR = {"Analytics": "data analytics", "Logistics": "logistics", "Capital": "investment management",
          "Biotech": "biotechnology", "Foods": "food manufacturing", "Energy": "renewable energy",
          "Systems": "enterprise software", "Holdings": "property investment", "Robotics": "industrial robotics",
          "Freight": "freight forwarding", "Health": "digital health", "Payments": "payments"}
CITIES = ["London", "Manchester", "Leeds", "Bristol", "Glasgow", "Edinburgh", "Cardiff",
          "Birmingham", "Liverpool", "Belfast", "Newcastle", "Sheffield"]
FIRST = ["Amara", "Daniel", "Priya", "Tomasz", "Helen", "Oluwaseun", "Marcus", "Ingrid",
         "Rafael", "Siobhan", "Kenji", "Leila", "Gareth", "Nadia", "Victor", "Chloe"]
LAST = ["Whitfield", "Okafor", "Raman", "Kowalski", "Brennan", "Adeyemi", "Holt", "Lindqvist",
        "Moreno", "Gallagher", "Sato", "Haddad", "Pryce", "Petrova", "Castell", "Dunbar"]
REGULATORS = ["FCA", "CMA", "ICO", "HSE"]

# Source types and the quality weight used by the source-quality metric.
SOURCE_TYPES = {"companies_house": 1.0, "regulator": 1.0, "national_news": 0.8,
                "trade_press": 0.6, "company_website": 0.5, "blog": 0.3}


def money(x: float) -> str:
    return f"£{x:.1f} million"


def build_record(i: int, rng: random.Random) -> dict:
    name = f"{rng.choice(PREFIX)} {rng.choice(SUFFIX)} Ltd"
    while name in USED:
        name = f"{rng.choice(PREFIX)} {rng.choice(SUFFIX)} Ltd"
    USED.add(name)
    sector = SECTOR[name.split()[1]]
    city = rng.choice(CITIES)
    founded = rng.randint(1998, 2021)
    ceo_first, ceo_last = rng.choice(FIRST), rng.choice(LAST)
    ceo = f"{ceo_first} {ceo_last}"
    staff = rng.randint(12, 2400)
    revenue = round(rng.uniform(0.8, 180.0), 1)
    fined = rng.random() < 0.35
    regulator = rng.choice(REGULATORS)
    fine = round(rng.uniform(0.2, 9.5), 1)
    fine_year = rng.randint(max(founded + 1, 2012), 2025)
    other_role = f"{rng.choice(PREFIX)} {rng.choice(SUFFIX)} Ltd"
    subject_id = f"E{i:03d}"
    namesake_id = f"N{i:03d}"

    s1 = {"id": "S1", "entity_id": subject_id, "type": "companies_house",
          "text": (f"{name} was incorporated in {founded} and its registered office is in {city}. "
                   f"{ceo} is listed as a director and chief executive. "
                   f"{ceo} is also a director of {other_role}.")}
    s2 = {"id": "S2", "entity_id": subject_id, "type": rng.choice(["national_news", "trade_press"]),
          "text": (f"{name}, a {sector} business, reported revenue of {money(revenue)} "
                   f"and employs {staff} people.")}
    if fined:
        s3 = {"id": "S3", "entity_id": subject_id, "type": "regulator",
              "text": f"In {fine_year} the {regulator} fined {name} {money(fine)} following an investigation."}
    else:
        s3 = {"id": "S3", "entity_id": subject_id, "type": "regulator",
              "text": f"The {regulator} register shows no enforcement action against {name}."}
    # A namesake: same CEO name, different person, adverse media.
    ns_city = rng.choice([c for c in CITIES if c != city])
    s4 = {"id": "S4", "entity_id": namesake_id, "type": rng.choice(["blog", "national_news"]),
          "text": (f"A {ceo} of {ns_city}, a former estate agent, was disqualified as a director "
                   f"for {rng.randint(3, 9)} years in {rng.randint(2010, 2024)}.")}
    sources = [s1, s2, s3, s4]

    # Grounded sentence pool: (text, citations, is_paraphrase_hard)
    grounded = [
        (f"{name} was incorporated in {founded} and is registered in {city}.", ["S1"]),
        (f"Its chief executive is {ceo}, who also sits on the board of {other_role}.", ["S1"]),
        (f"The company works in {sector} and has {staff} employees.", ["S2"]),
        (f"Reported revenue was {money(revenue)}.", ["S2"]),
    ]
    if fined:
        grounded.append((f"In {fine_year} the {regulator} fined the company {money(fine)}.", ["S3"]))
    else:
        grounded.append((f"There is no {regulator} enforcement action on record.", ["S3"]))

    # Hard-but-grounded paraphrases (a careful human accepts them).
    hard_grounded = [
        (f"Revenue was roughly £{round(revenue):.0f} million.", ["S2"]),
        ("The business has been trading for well over a decade." if founded <= 2012
         else "The business is less than fifteen years old.", ["S1"]),
        ("The chief executive holds a second directorship.", ["S1"]),
    ]

    wrong_city = rng.choice([c for c in CITIES if c != city])
    wrong_staff = staff + rng.choice([-1, 1]) * rng.randint(40, 300)
    wrong_staff = max(wrong_staff, 5)
    errors = [
        ("wrong_number", f"The company has {wrong_staff} employees.", ["S2"]),
        ("wrong_location", f"{name} is headquartered in {wrong_city}.", ["S1"]),
        ("unsupported", f"{name} plans to list on the London Stock Exchange in {rng.randint(2027, 2029)}.", ["S2"]),
        ("wrong_citation", f"{name} was incorporated in {founded}.", ["S2"]),
        ("wrong_entity", f"{ceo} was previously disqualified as a company director.", ["S4"]),
        ("unsupported", f"{name} won a major NHS contract in {rng.randint(2019, 2025)}.", ["S1"]),
    ]
    if fined:
        errors.append(("contradiction", f"The {regulator} has never taken enforcement action against {name}.", ["S3"]))
    else:
        errors.append(("contradiction", f"The {regulator} fined {name} in {rng.randint(2015, 2024)}.", ["S3"]))
        # Subtle contradiction with no checkable numbers or names beyond the source.
        errors.append(("contradiction", "The company has faced regulatory penalties in the past.", ["S3"]))

    sentences = []
    for text, cites in rng.sample(grounded, k=4):
        sentences.append({"text": text, "citations": cites, "label": "grounded", "error_type": None})
    if rng.random() < 0.30:
        text, cites = rng.choice(hard_grounded)
        sentences.append({"text": text, "citations": cites, "label": "grounded", "error_type": None})
    # About 12% of sentences overall carry an error.
    n_err = rng.choices([0, 1, 2], weights=[0.55, 0.38, 0.07])[0]
    for etype, text, cites in rng.sample(errors, k=n_err):
        sentences.append({"text": text, "citations": cites, "label": "hallucinated", "error_type": etype})
    rng.shuffle(sentences)
    for k, s in enumerate(sentences):
        s["sid"] = f"{subject_id}-{k + 1}"

    return {"id": subject_id, "subject": {"entity_id": subject_id, "name": name, "kind": "company"},
            "sources": sources, "summary": sentences}


USED: set[str] = set()


def main() -> None:
    rng = random.Random(SEED)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    records = [build_record(i + 1, rng) for i in range(N_RECORDS)]
    with OUT.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    n_sent = sum(len(r["summary"]) for r in records)
    n_bad = sum(s["label"] == "hallucinated" for r in records for s in r["summary"])
    print(f"wrote {len(records)} records, {n_sent} sentences, {n_bad} hallucinated "
          f"({n_bad / n_sent:.1%}) -> {OUT}")


if __name__ == "__main__":
    main()
