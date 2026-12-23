"""
The four-factor priority model from the problem statement.

    Priority = 0.4*Severity + 0.2*Frequency + 0.2*Urgency + 0.2*Impact

Each factor is scored 1-10 and the result maps to a level:
8-10 Critical, 6-7.9 High, 4-5.9 Medium, 1-3.9 Low.

One guard is applied on top, because the statement asks for it explicitly:
a low-severity complaint cannot become Critical on volume alone. If severity is
3 or below the score is capped at 7.9, so fifty minor reports stay High.
"""

from __future__ import annotations

import math

SEVERITY = {
    "drainage": 9.0, "tree_fall": 9.0, "pothole": 8.0, "water_leak": 7.0,
    "signal": 7.0, "garbage": 6.0, "streetlight": 5.0, "stray_animals": 5.0,
    "footpath": 4.0, "no_water": 8.0,
}

DEPARTMENT = {
    "drainage": "Storm Water Drain", "tree_fall": "Forest Cell",
    "pothole": "Road Infrastructure", "water_leak": "Water Supply Board",
    "signal": "Traffic Engineering", "garbage": "Solid Waste Management",
    "streetlight": "Electrical Maintenance", "stray_animals": "Animal Husbandry",
    "footpath": "Road Infrastructure", "no_water": "Water Supply Board",
}

# Words that raise urgency regardless of category: someone is in danger now.
DANGER = [
    ("live wire", 3.0), ("electrocut", 3.0), ("shock", 2.5), ("accident", 2.0),
    ("children", 2.0), ("school", 1.5), ("women", 1.5), ("skidding", 1.5),
    ("sewage", 1.5), ("dengue", 2.0), ("mosquito", 1.0), ("hospital", 1.0),
    ("night", 1.0), ("blind", 1.0), ("collapse", 2.0), ("open manhole", 3.0),
]

# Categories where one incident affects a whole street or ward, not one spot.
WIDE_REACH = {"water_leak", "no_water", "drainage", "streetlight", "signal"}

SLA_HOURS = {"Critical": 24, "High": 72, "Medium": 168, "Low": 336}


def level_for(score: float) -> str:
    if score >= 8:
        return "Critical"
    if score >= 6:
        return "High"
    if score >= 4:
        return "Medium"
    return "Low"


def danger_hits(texts) -> list[str]:
    blob = " ".join(texts).lower()
    return [word for word, _ in DANGER if word in blob]


def factors(members, now=None) -> dict:
    """Score one incident (a group of complaint rows) on the four factors."""
    texts = list(members["text"])
    size = len(members)
    category = members["category"].mode().iloc[0]

    severity = SEVERITY.get(category, 5.0)

    # Urgency: how recent the latest report is, plus anything dangerous in the words.
    latest = members["created_at"].max()
    reference = now if now is not None else members["created_at"].max()
    days_since = max((reference - latest).days, 0)
    if days_since <= 1:
        recency = 4.0
    elif days_since <= 3:
        recency = 3.0
    elif days_since <= 7:
        recency = 2.0
    else:
        recency = 1.0
    hits = danger_hits(texts)
    danger = min(sum(w for k, w in DANGER if k in hits), 5.0)
    urgency = min(10.0, 2.0 + recency + danger)

    # Impact: how many people are plausibly affected.
    impact = 2.0 + 1.5 * math.log2(size + 1)
    if category in WIDE_REACH:
        impact += 2.0
    impact = min(10.0, impact)

    # Frequency: volume of reports, the only factor that rewards repetition.
    frequency = min(10.0, 1.0 + 0.9 * size)

    score = 0.4 * severity + 0.2 * frequency + 0.2 * urgency + 0.2 * impact
    capped = False
    if severity <= 3.0 and score > 7.9:
        score = 7.9
        capped = True
    score = round(score, 1)

    return {
        "severity": round(severity, 1),
        "frequency": round(frequency, 1),
        "urgency": round(urgency, 1),
        "impact": round(impact, 1),
        "score": score,
        "level": level_for(score),
        "reports": size,
        "category": category,
        "days_since_last_report": days_since,
        "danger_words": hits,
        "capped_by_severity": capped,
        "department": DEPARTMENT.get(category, "General Administration"),
        "sla_hours": SLA_HOURS[level_for(score)],
    }


def explain(f: dict) -> str:
    parts = [
        f"Severity {f['severity']}/10 for {f['category'].replace('_', ' ')} "
        f"(weight 0.4, the largest).",
        f"Frequency {f['frequency']}/10 from {f['reports']} separate reports.",
        f"Urgency {f['urgency']}/10, last reported {f['days_since_last_report']} day(s) ago"
        + (f", danger words found: {', '.join(f['danger_words'])}." if f["danger_words"] else "."),
        f"Impact {f['impact']}/10 from how many people one {f['category'].replace('_', ' ')} affects.",
        f"Score = 0.4*{f['severity']} + 0.2*{f['frequency']} + 0.2*{f['urgency']} "
        f"+ 0.2*{f['impact']} = {f['score']} -> {f['level']}.",
    ]
    if f["capped_by_severity"]:
        parts.append("Capped at 7.9: severity is 3 or below, so volume alone cannot make this Critical.")
    return " ".join(parts)


def title_for(members) -> str:
    category = members["category"].mode().iloc[0].replace("_", " ").title()
    area = members["area"].mode().iloc[0] if "area" in members and len(members) else ""
    return f"{category} - {area}" if area else category


def summary_for(members, f: dict) -> str:
    category = f["category"].replace("_", " ")
    area = members["area"].mode().iloc[0] if "area" in members and len(members) else "the area"
    return (
        f"{f['reports']} complaint(s) about {category} near {area}, grouped as one incident. "
        f"First reported {members['created_at'].min():%d %b}, last {members['created_at'].max():%d %b}. "
        f"Recommended priority {f['level']} ({f['score']}/10), routed to {f['department']}, "
        f"SLA {f['sla_hours']}h."
    )
