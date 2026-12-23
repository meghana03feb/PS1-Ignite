"""
Generates a synthetic civic complaint dataset with known ground truth.

Why synthetic: the statement needs at least 500 complaints AND an honest
evaluation. By generating the complaints ourselves we know exactly which ones
describe the same real-world incident, so duplicate-detection precision can be
measured instead of claimed.

Each row is one complaint. Complaints that share an incident_id describe the
same underlying problem, written by different people in different words.

Run:  python data_gen.py --rows 600 --out complaints.csv
"""

import argparse
import random
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

# Change this to your city. The coordinates only need to be roughly right.
CITY_CENTER = (12.9716, 77.5946)   # Bengaluru

CATEGORIES = {
    "pothole": 0.9, "water_leak": 0.7, "streetlight": 0.6, "garbage": 0.65,
    "drainage": 0.8, "stray_animals": 0.55, "footpath": 0.5, "signal": 0.75, "tree_fall": 0.85,
}

ROADS = [
    "100 Feet Road", "MG Road", "Sarjapur Road", "Outer Ring Road", "Hosur Road",
    "Bannerghatta Road", "Old Airport Road", "Jayanagar 4th Block", "Indiranagar 12th Main",
    "Malleshwaram 8th Cross", "Koramangala 5th Block", "Whitefield Main Road",
    "Basavanagudi Circle", "Yelahanka Main Road", "Hebbal Flyover",
]

LANDMARKS = [
    "the bus stop", "the school gate", "the temple", "the petrol bunk", "the vegetable market",
    "the hospital entrance", "the metro station", "the bakery", "the park", "the bank",
    "the apartment block", "the college gate", "the signal", "the water tank",
]

TEMPLATES = {
    "pothole": [
        "Huge pothole on {road} near {landmark}. Two-wheelers are skidding every morning.",
        "There is a big hole in the road at {road} close to {landmark}, it has been there for {days} days.",
        "Road near {landmark} on {road} is badly damaged. Water collects inside and it is dangerous at night.",
        "Please fix the crater on {road} near {landmark}. Cars are swerving into the next lane.",
        "Deep pothole right in front of {landmark}, {road}. My scooter tyre burst yesterday.",
        "The road surface at {road} near {landmark} has broken up completely after the rain.",
    ],
    "water_leak": [
        "Water is leaking continuously from a pipe near {landmark} on {road}.",
        "Broken water main at {road} near {landmark}, drinking water is being wasted for {days} days.",
        "There is a leak near {landmark} and the whole road is flooded with clean water.",
        "Pipeline burst on {road} by {landmark}. Please send someone before the road caves in.",
        "Water flowing on the road near {landmark} for {days} days, nobody has come to check.",
    ],
    "streetlight": [
        "Street lights near {landmark} on {road} are not working for {days} days, it is pitch dark.",
        "The lamp post at {road} near {landmark} is dead. Women are scared to walk there after 8pm.",
        "No lighting near {landmark}, whole stretch of {road} is dark at night.",
        "Three street lights are off near {landmark}. Please repair them.",
        "Streetlight near {road} junction is flickering and then goes off completely.",
    ],
    "garbage": [
        "Garbage is not collected near {landmark} on {road} for {days} days, terrible smell.",
        "Someone is dumping waste near {landmark} and it is piling up on the footpath.",
        "The bin near {landmark} is overflowing, stray dogs are pulling it apart.",
        "Huge pile of rubbish at {road} near {landmark}. Mosquitoes are breeding there.",
        "Black spot for garbage near {landmark}, nobody has cleared it in {days} days.",
    ],
    "drainage": [
        "Drain is blocked near {landmark} on {road}, sewage is overflowing on the road.",
        "The storm drain at {road} near {landmark} is choked with silt and the road floods.",
        "Sewage water is flowing near {landmark} for {days} days, unbearable smell.",
        "Manhole cover is missing near {landmark}, open drain is dangerous for children.",
        "Drainage overflow near {landmark}, the whole stretch is full of dirty water.",
    ],
    "stray_animals": [
        "Pack of stray dogs near {landmark} on {road}, they chase two-wheelers at night.",
        "Many stray dogs near {landmark}, children are scared to walk to school.",
        "Stray cattle sitting on {road} near {landmark}, causing traffic and accidents.",
        "Dogs near {landmark} have become aggressive, one person was bitten last week.",
    ],
    "footpath": [
        "Footpath near {landmark} on {road} is broken, people are walking on the road.",
        "The pavement at {road} near {landmark} is dug up and not restored for {days} days.",
        "No footpath near {landmark}, pedestrians are forced onto the main road.",
        "Tiles on the footpath near {landmark} are loose, someone tripped yesterday.",
    ],
    "signal": [
        "Traffic signal at {road} near {landmark} is not working, total chaos in the morning.",
        "The signal near {landmark} is stuck on red for {days} days, long queues.",
        "Signal timing near {landmark} is wrong, only ten seconds green and huge jam.",
        "No power to the signal at {road} junction, nobody is managing the traffic.",
    ],
    "tree_fall": [
        "Tree has fallen across {road} near {landmark} and is blocking one full lane.",
        "A big branch is hanging over {road} near {landmark}, it may fall any time.",
        "Fallen tree near {landmark} for {days} days, no one has cleared it.",
        "Tree uprooted near {landmark} after the storm, blocking the footpath.",
    ],
}


def make_incident(rng, incident_id, category, start, used):
    for _ in range(50):
        road, landmark = rng.choice(ROADS), rng.choice(LANDMARKS)
        if (category, road, landmark) not in used:
            break
    used.add((category, road, landmark))
    templates = rng.sample(TEMPLATES[category], k=min(2, len(TEMPLATES[category])))
    lat = CITY_CENTER[0] + rng.uniform(-0.06, 0.06)
    lon = CITY_CENTER[1] + rng.uniform(-0.06, 0.06)
    count = int(rng.choices([1,2,3,4,5,6,8,10,12,15], weights=[18,18,15,12,10,8,6,5,4,4], k=1)[0])
    rows = []
    for _ in range(count):
        template = rng.choice(templates)
        text = template.format(road=road, landmark=landmark, days=rng.randint(2, 30))
        if rng.random() < 0.35:
            text += rng.choice([
                " Please look into it urgently.", " Nobody is responding to this.",
                " This is the third time I am complaining.", " Kindly take action.",
                " It is very dangerous for children and old people.",
            ])
        if rng.random() < 0.10:
            text = text.replace("road", "rod").replace("water", "watter")
        rows.append({
            "text": text,
            "category": category,
            "lat": round(lat + rng.uniform(-0.0015, 0.0015), 6),
            "lon": round(lon + rng.uniform(-0.0015, 0.0015), 6),
            "created_at": (start + timedelta(hours=rng.randint(0, 24 * 5))).isoformat(timespec="minutes"),
            "incident_id": incident_id,
        })
    return rows


def build(rows_target, seed):
    rng = random.Random(seed)
    start = datetime(2026, 12, 1, 8, 0)
    categories = list(CATEGORIES)
    weights = [CATEGORIES[c] for c in categories]
    records, incident, used = [], 0, set()
    while len(records) < rows_target:
        incident += 1
        category = rng.choices(categories, weights=weights, k=1)[0]
        records.extend(make_incident(rng, f"INC{incident:04d}", category, start, used))
    df = pd.DataFrame(records[:rows_target])
    df.insert(0, "complaint_id", [f"C{i:04d}" for i in range(1, len(df) + 1)])
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=600)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="complaints.csv")
    args = ap.parse_args()
    frame = build(args.rows, args.seed)
    frame.to_csv(args.out, index=False)
    print(f"wrote {args.out}: {len(frame)} complaints, {frame.incident_id.nunique()} real incidents")
