"""
Semantic duplicate detection and complaint clustering for civic complaints.

No API keys, no model downloads, no GPU. Three signals are blended:

  1. word overlap    TF-IDF over words and word pairs, cosine similarity
  2. meaning overlap the concept layer in concepts.py, which maps different
                     wordings of the same problem onto one token
  3. distance        complaints far apart are different incidents even when the
                     words match

Why three: words alone miss "taps are dry" against "water supply stopped", and
meaning alone would merge a pothole on one road with a pothole on another. Each
signal covers what the others cannot.

Run the evaluation on its own:  python logic.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize

import concepts

URGENCY = {
    "drainage": 0.95, "tree_fall": 0.90, "pothole": 0.85, "water_leak": 0.75,
    "signal": 0.75, "garbage": 0.65, "streetlight": 0.60, "stray_animals": 0.55,
    "footpath": 0.50, "no_water": 0.85,
}

EARTH_RADIUS_KM = 6371.0
GEO_SCALE_KM = 0.3
GEO_WEIGHT = 0.35      # share of the score that comes from distance
CONCEPT_WEIGHT = 0.5   # of the non-distance part, how much is meaning vs words


def load(path: str = "complaints.csv") -> pd.DataFrame:
    df = pd.read_csv(path)
    df["created_at"] = pd.to_datetime(df["created_at"])
    return df


def vectorise(texts):
    return normalize(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True,
                                     stop_words="english").fit_transform(texts))


def geo_similarity(lat, lon) -> np.ndarray:
    lat = np.radians(np.asarray(lat, dtype=float))
    lon = np.radians(np.asarray(lon, dtype=float))
    dlat = lat[:, None] - lat[None, :]
    dlon = lon[:, None] - lon[None, :]
    a = np.sin(dlat / 2) ** 2 + np.cos(lat[:, None]) * np.cos(lat[None, :]) * np.sin(dlon / 2) ** 2
    km = 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
    return np.exp(-km / GEO_SCALE_KM)


def similarity(df: pd.DataFrame, matrix=None, geo_weight: float = GEO_WEIGHT,
               concept_weight: float = CONCEPT_WEIGHT) -> np.ndarray:
    """Blend wording, meaning and distance into one 0-1 score per pair."""
    if matrix is None:
        matrix = vectorise(df["text"])
    text_sim = cosine_similarity(matrix)
    concept_sim = cosine_similarity(concepts.matrix(df["text"]))
    semantic = (1 - concept_weight) * text_sim + concept_weight * concept_sim
    sim = (1 - geo_weight) * semantic + geo_weight * geo_similarity(df["lat"], df["lon"])
    np.fill_diagonal(sim, 1.0)
    return sim


def cluster(sim: np.ndarray, threshold: float = 0.55):
    model = AgglomerativeClustering(
        n_clusters=None, metric="precomputed", linkage="average",
        distance_threshold=1.0 - threshold,
    )
    return model.fit_predict(1.0 - sim)


def priority_score(df: pd.DataFrame, labels, cluster_id: int) -> dict:
    members = df[labels == cluster_id]
    size = len(members)
    frequency = min(size / 10.0, 1.0)
    urgency = URGENCY.get(members["category"].mode().iloc[0], 0.5)
    latest = members["created_at"].max()
    age_days = max((df["created_at"].max() - latest).days, 0)
    recency = max(0.0, 1.0 - age_days / 7.0)
    score = 100 * (0.40 * frequency + 0.35 * urgency + 0.25 * recency)
    return {"score": round(score, 1), "reports": size, "urgency": urgency,
            "days_since_last_report": age_days}


def summarise(df: pd.DataFrame, labels) -> pd.DataFrame:
    rows = []
    for cid in np.unique(labels):
        members = df[labels == cid]
        p = priority_score(df, labels, cid)
        rep = members.assign(n=members["text"].str.len()).sort_values("n", ascending=False)["text"].iloc[0]
        rows.append({
            "cluster": int(cid), "size": len(members),
            "category": members["category"].mode().iloc[0],
            "representative": rep,
            "lat": round(members["lat"].mean(), 6), "lon": round(members["lon"].mean(), 6),
            "first_report": members["created_at"].min(), "last_report": members["created_at"].max(),
            "priority": p["score"], "urgency": p["urgency"],
            "days_since_last_report": p["days_since_last_report"],
        })
    return pd.DataFrame(rows).sort_values("priority", ascending=False).reset_index(drop=True)


def evaluate(df: pd.DataFrame, labels) -> dict:
    truth = df["incident_id"].to_numpy()
    pred = np.asarray(labels)
    table = pd.crosstab(pd.Series(pred, name="pred"), pd.Series(truth, name="true"))
    both = int(sum(n * (n - 1) // 2 for n in table.to_numpy().ravel()))
    same_pred = int(sum(n * (n - 1) // 2 for n in table.sum(axis=1)))
    same_true = int(sum(n * (n - 1) // 2 for n in table.sum(axis=0)))
    precision = both / same_pred if same_pred else 0.0
    recall = both / same_true if same_true else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"clusters": int(len(np.unique(pred))), "precision": round(precision, 3),
            "recall": round(recall, 3), "f1": round(f1, 3),
            "purity": round(float(table.max(axis=1).sum() / len(df)), 3)}


def assign_new(df: pd.DataFrame, labels, new_text: str, lat: float, lon: float,
               geo_weight: float = GEO_WEIGHT,
               concept_weight: float = CONCEPT_WEIGHT) -> dict:
    texts = list(df["text"]) + [new_text]
    matrix = vectorise(texts)
    text_sim = cosine_similarity(matrix[-1], matrix[:-1]).ravel()
    concept_matrix = concepts.matrix(texts)
    concept_sim = cosine_similarity(concept_matrix[-1:], concept_matrix[:-1]).ravel()
    semantic = (1 - concept_weight) * text_sim + concept_weight * concept_sim
    geo = geo_similarity([lat] + list(df["lat"]), [lon] + list(df["lon"]))[0, 1:]
    sim = (1 - geo_weight) * semantic + geo_weight * geo
    best = int(sim.argmax())
    return {"cluster": int(labels[best]), "similarity": round(float(sim[best]), 3),
            "closest_complaint": df["text"].iloc[best]}


if __name__ == "__main__":
    df = load()
    matrix = vectorise(df["text"])
    sim = similarity(df, matrix)
    for threshold in (0.45, 0.5, 0.55, 0.6, 0.65):
        labels = cluster(sim, threshold)
        print(f"threshold {threshold}: {evaluate(df, labels)}")
