# SmartCivic AI

**Turning public complaints into actionable insights.**

IGNITE 2026, Problem Statement 1: semantic duplicate incident detection and
intelligent complaint clustering.

Hundreds of residents report the same pothole, water cut or garbage pile in
different words. This system detects that they mean the same thing, groups them
into one incident, scores how urgent it is, routes it to a department, and lets an
officer review, override and resolve it.

## Run it

1. Open a terminal in this folder (in VS Code: Terminal > New Terminal).
2. `python -m venv .venv`
3. Windows: `.venv\Scripts\activate` · Mac/Linux: `source .venv/bin/activate`
4. `pip install -r requirements.txt`
5. `streamlit run app.py`
6. Browser opens at http://localhost:8501

First start builds `smartcivic.db` from `complaints.csv` and clusters it, which
takes a few seconds. Delete `smartcivic.db` to start from the sample data again.

## What is in here

| File | Role |
|---|---|
| `app.py` | The whole interface: citizen pages and officer pages |
| `logic.py` | The matching engine: vectorising, similarity, clustering, evaluation |
| `concepts.py` | The civic concept layer that catches different wordings of one problem |
| `scoring.py` | The four-factor priority model, departments and SLAs |
| `store.py` | SQLite persistence: complaints, incidents, assessments, overrides, updates |
| `data_gen.py` | Generates the synthetic dataset with a known ground truth |
| `complaints.csv` | 634 sample complaints describing 153 real incidents |
| `requirements.txt` | Dependencies |

## Two roles

**Citizen** signs in with a name, submits a complaint with category, area, ward and
an optional photo, and tracks its status. A new complaint is saved to the database,
re-clustered immediately, and reported back with the similarity score of its best
match: above the threshold it joins that incident, below it opens a new one.

**Officer** gets a dashboard (complaints, incidents, duplicate rate, priority mix,
SLA breaches, trends), a searchable complaint table, the incident clusters with
every supporting complaint and its similarity score, a priority review page with
the full factor breakdown and an override that keeps the AI's original call in an
audit history, a map, and the accuracy measurements.

## How the matching works

Three signals, blended into one 0-1 score per pair of complaints:

1. **Wording.** TF-IDF over words and word pairs, cosine similarity.
2. **Meaning.** A concept layer maps "taps are dry", "water supply stopped" and
   "no water coming" onto the same token, so complaints with no words in common
   still match. This is what plain TF-IDF cannot do.
3. **Distance.** Complaints far apart are different incidents even when the words
   match. This is what stops every pothole in the city becoming one incident.

`sim = 0.65 x (0.5 x wording + 0.5 x meaning) + 0.35 x distance`

Complaints above the threshold are grouped by average-linkage clustering. The
threshold is a slider in the app, because the trade-off is the interesting part.

## Priority

From the problem statement:

`Priority = 0.4 x Severity + 0.2 x Frequency + 0.2 x Urgency + 0.2 x Impact`

Each factor is 1-10. 8-10 Critical, 6-7.9 High, 4-5.9 Medium, 1-3.9 Low. Severity
carries the largest weight, and if severity is 3 or below the score is capped at
7.9, so fifty minor reports cannot make something Critical.

## Measured accuracy

Against the ground truth in the generated data, at the default threshold 0.55:

| Precision | Recall | F1 | Cluster purity |
|---|---|---|---|
| 0.82 | 0.76 | 0.79 | 0.91 |

The "How it works" page recomputes this live and shows the whole threshold table,
so the number on screen is never stale.

## Where it fails, said out loud

- Recall is 0.76: some differently worded reports still are not grouped. The concept
  layer is hand-built for civic language, so an unusual phrasing falls outside it.
- A pothole fixed last week and a new one at the same spot look identical, because
  there is no status in the complaint text.
- The data is synthetic, so the numbers describe the method, not a real city.
- Sign-in is a demo: a name is enough. The production build would use Supabase Auth
  with row-level security, and the table design here already matches that shape.

Next steps: sentence embeddings in place of TF-IDF, a per-complaint duplicate state,
and a feedback loop where officer overrides retrain the threshold.

## Demo script, 90 seconds

1. **Officer dashboard.** 634 complaints, 153 incidents, 76% of reports absorbed into
   an existing incident. Point at the priority mix and the SLA count.
2. **Incident clusters.** Open the top one. One incident, 23 separate reports, each
   with the similarity score that put it there.
3. **Priority review.** Show Severity, Frequency, Urgency, Impact and the sentence
   that explains the score. Override it, give a reason, and show the audit history
   keeping both the AI call and the override.
4. **Citizen.** Submit "There is no water in our street since yesterday, all taps are
   dry." It scores 0.67 against an existing report and joins that incident live.
   Then submit something unrelated and watch it open a new incident instead.
5. **How it works.** The precision/recall table and the limitations. Measured
   weaknesses with fixes attached read as engineering judgement, not gaps.

## Data

All complaints are synthetic, generated by `data_gen.py`. The ground truth is the
generator's own record of which reports describe the same incident, which is what
makes honest measurement possible. No real complaint data was used.
