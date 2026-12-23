"""CityPulse AI — Preprocessing, Hybrid Dense+BM25 Retrieval, 3-Gate Anti-Drift & Auto-Labeling."""
from __future__ import annotations

import logging
import math
import re
import time
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from backend.config import (
    ABBREVIATIONS,
    ACUTE_CATEGORIES,
    CATEGORY_CONCEPTS,
    CITY_CENTER,
    EMBED_DIM,
    EMBED_MODEL,
    HAZARD_PHRASES,
    HYBRID_BM25_WEIGHT,
    HYBRID_DENSE_WEIGHT,
    LANDMARKS,
    NEGATION_WORDS,
    RERANKER_MODEL,
    RERANKER_TIMEOUT_S,
    SEED_EMBEDDINGS_PATH,
    SEMANTIC_BRIDGE_GROUPS,
    USE_RERANKER,
    VAGUE_STOPWORDS,
)

logger = logging.getLogger(__name__)

# Regex patterns for PII protection
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
PHONE_RE = re.compile(r"(?<!\d)(?:\+?\d[\d\s\-]{8,14}\d)(?!\d)")
TOKEN_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)?")
EXACT_ID_RE = re.compile(r"\b(?:lane|pole|lp|ward|block|sector|gate|street|st)\s*-?\s*\d+\b", re.IGNORECASE)
POLE_CODE_RE = re.compile(r"\b[a-z]{1,3}-\d{2,5}\b", re.IGNORECASE)

# Title stop words for automatic cluster labeling
TITLE_STOP = frozenset(
    {
        "the", "and", "for", "with", "from", "near", "opp", "opposite", "outside",
        "beside", "along", "behind", "around", "across", "inside", "that", "this",
        "here", "there", "very", "just", "only", "still", "again", "after", "into",
        "over", "under", "about", "call", "email", "please", "phone", "redacted",
        "contact", "reach", "whole", "entire", "road", "street", "lane", "corner",
        "are", "was", "were", "has", "have", "been", "not", "without", "all",
    }
)


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance between two GPS points in meters."""
    r = 6_371_000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * r * math.asin(min(1.0, math.sqrt(a)))


def l2_normalize(mat: np.ndarray) -> np.ndarray:
    arr = np.asarray(mat, dtype=np.float32)
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        return arr / norm if norm > 1e-9 else arr
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms > 1e-9, norms, 1.0)
    return arr / norms


def redact_pii(text: str) -> str:
    """Mask email addresses and phone numbers while preserving surrounding context."""
    out = EMAIL_RE.sub("[EMAIL_REDACTED]", text)
    out = PHONE_RE.sub("[PHONE_REDACTED]", out)
    return out


def expand_abbreviations(text: str) -> str:
    """Expand common civic abbreviations (rd->road, nr->near, st->street, elec->electric, opp->opposite)."""
    def _sub(match: re.Match) -> str:
        word = match.group(0)
        return ABBREVIATIONS.get(word.lower(), word)
    return re.sub(r"\b[a-zA-Z]{2,5}\b", _sub, text)


def tokenize(text: str) -> List[str]:
    return [t.lower() for t in TOKEN_RE.findall(text)]


def extract_exact_ids(text: str) -> List[str]:
    """Extract lane/pole/block identifiers (e.g. 'lane 4', 'lp-402') for precision trap handling."""
    ids = [re.sub(r"\s+", " ", m.group(0).lower().strip()) for m in EXACT_ID_RE.finditer(text)]
    ids += [m.group(0).lower() for m in POLE_CODE_RE.finditer(text)]
    return sorted(set(ids))


def has_negated_hazard(text: str) -> bool:
    """Return True if a hazard term appears with a negation word within the preceding 3 tokens."""
    toks = tokenize(text)
    if not toks:
        return False
    for phrase in HAZARD_PHRASES:
        p_toks = tokenize(phrase)
        plen = len(p_toks)
        for i in range(0, len(toks) - plen + 1):
            if toks[i:i + plen] == p_toks:
                window = toks[max(0, i - 3):i]
                if any(w in NEGATION_WORDS for w in window):
                    return True
    return False


def has_active_hazard(text: str) -> Tuple[bool, List[str]]:
    """Return (triggered, matched_phrases) ONLY when NOT negated in preceding 3 tokens."""
    toks = tokenize(text)
    matched: List[str] = []
    for phrase in HAZARD_PHRASES:
        p_toks = tokenize(phrase)
        plen = len(p_toks)
        for i in range(0, len(toks) - plen + 1):
            if toks[i:i + plen] == p_toks:
                window = toks[max(0, i - 3):i]
                if not any(w in NEGATION_WORDS for w in window):
                    if phrase not in matched:
                        matched.append(phrase)
    return (len(matched) > 0, matched)


def resolve_landmark(text: str, explicit_landmark: str | None = None) -> Tuple[Optional[Tuple[float, float]], Optional[str]]:
    """Resolve missing GPS coordinates from explicit landmark or built-in landmark dictionary."""
    candidates = []
    if explicit_landmark:
        candidates.append(explicit_landmark.lower().strip())
    low = text.lower()
    for name, coords in LANDMARKS.items():
        if name in low or all(tok in low for tok in name.split()[:2]):
            if name in low:
                return coords, name.title()
            candidates.append(name)
    for cand in candidates:
        for name, coords in LANDMARKS.items():
            if cand in name or name in cand:
                return coords, name.title()
    return None, None


def nearest_landmark_name(lat: float, lon: float) -> str:
    best_name = "City Center"
    best_d = float("inf")
    for name, (lla, llo) in LANDMARKS.items():
        d = haversine_m(lat, lon, lla, llo)
        if d < best_d:
            best_d = d
            best_name = name.title()
    return best_name


def detect_category(clean_text: str) -> str:
    """Detect best civic category using ontology matching with negation protection."""
    low = clean_text.lower()
    scores: Dict[str, float] = {}
    toks = tokenize(low)

    for cat, phrases in CATEGORY_CONCEPTS.items():
        s = 0.0
        for p in phrases:
            p_toks = tokenize(p)
            plen = len(p_toks)
            if p in low:
                # Check negation within 3 words before phrase
                negated = False
                for i in range(0, len(toks) - plen + 1):
                    if toks[i:i + plen] == p_toks:
                        if any(w in NEGATION_WORDS for w in toks[max(0, i - 3):i]):
                            negated = True
                        break
                if negated:
                    continue
                s += 1.0 + 0.25 * (plen - 1)
        if s > 0:
            scores[cat] = s

    if not scores:
        return "general"
    return max(scores.items(), key=lambda kv: kv[1])[0]


def split_multi_issue(clean_text: str) -> List[str]:
    """Split mixed two-issue complaints joined by ' and ' when both halves carry distinct categories."""
    if " and " not in clean_text.lower():
        return []
    parts = [p.strip() for p in re.split(r"\band\b", clean_text, flags=re.IGNORECASE) if len(p.strip()) >= 6]
    if len(parts) < 2:
        return []
    cats = []
    out = []
    for part in parts:
        c = detect_category(part)
        if c != "general" and c not in cats:
            cats.append(c)
            out.append(f"{c}: {part}")
    return out if len(cats) >= 2 else []


def is_vague_report(clean_text: str) -> bool:
    """Flag very short or generic vague messages as Needs Clarification."""
    toks = [t for t in tokenize(clean_text) if t not in {"phone", "redacted", "email"}]
    if len(toks) <= 2:
        return True
    meaningful = [t for t in toks if t not in VAGUE_STOPWORDS and len(t) > 2]
    return len(meaningful) == 0


class NLPEngine:
    """Pluggable Semantic Embedding + BM25 Hybrid + Optional CrossEncoder Reranker."""

    def __init__(self, embed_model_name: str = EMBED_MODEL, use_reranker: bool = USE_RERANKER):
        self.embed_model_name = embed_model_name
        self.use_reranker = use_reranker
        self.active_backend = "local-hybrid-svd-384"

        self._st_model = None
        self._reranker = None

        # Local semantic fallback components (deterministic, zero-download, 384-dim L2-normalized)
        self._word_tfidf: Optional[TfidfVectorizer] = None
        self._char_tfidf: Optional[TfidfVectorizer] = None
        self._svd: Optional[TruncatedSVD] = None
        self._cat_names: List[str] = list(CATEGORY_CONCEPTS.keys())

        # BM25 sparse index over cleaned tokens
        self._bm25: Optional[BM25Okapi] = None
        self._bm25_corpus_tokens: List[List[str]] = []

        self._try_load_transformers()

    def _try_load_transformers(self) -> None:
        """Attempt to load sentence-transformers & optional CrossEncoder; fall back cleanly."""
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore

            self._st_model = SentenceTransformer(self.embed_model_name)
            self.active_backend = self.embed_model_name
            logger.info("Loaded neural SentenceTransformer: %s", self.embed_model_name)
        except Exception:
            self._st_model = None
            self.active_backend = "local-hybrid-svd-384"

        if self.use_reranker:
            try:
                import torch  # type: ignore
                from sentence_transformers import CrossEncoder  # type: ignore

                self._reranker = CrossEncoder(
                    RERANKER_MODEL,
                    activation_fn=torch.nn.Sigmoid(),
                )
                logger.info("Loaded Stage-2 CrossEncoder reranker: %s", RERANKER_MODEL)
            except Exception as exc:
                logger.warning("CrossEncoder unavailable (%s); falling back to hybrid dense+BM25.", exc)
                self._reranker = None

    def preprocess(self, raw_text: str) -> Dict[str, Any]:
        """Full cleaning + PII masking + abbreviation expansion + edge-case detection."""
        display_text = redact_pii(raw_text).strip()
        expanded = expand_abbreviations(display_text.lower())
        clean_text = re.sub(r"([!?.,;:])\1+", r"\1", expanded)
        clean_text = re.sub(r"[^a-z0-9\s\-.,:/\[\]_]", " ", clean_text)
        clean_text = re.sub(r"\s+", " ", clean_text).strip()
        sub_issues = split_multi_issue(clean_text)
        category = detect_category(clean_text)
        vague = is_vague_report(clean_text)
        neg_flag = 1 if has_negated_hazard(clean_text) else 0
        exact_ids = extract_exact_ids(clean_text)

        return {
            "raw_text": raw_text,
            "display_text": display_text,
            "clean_text": clean_text,
            "category": category,
            "sub_issues": sub_issues,
            "needs_clarification": vague,
            "negation_flag": neg_flag,
            "exact_ids": exact_ids,
        }

    def fit_corpus(self, clean_texts: List[str]) -> None:
        """Fit BM25 index and (if in local fallback mode) deterministic semantic SVD space."""
        self._bm25_corpus_tokens = [tokenize(t) or ["empty"] for t in clean_texts]
        self._bm25 = BM25Okapi(self._bm25_corpus_tokens)

        if self._st_model is None:
            # Build enriched concept-augmented corpus so semantic SVD aligns paraphrases cleanly
            ontology_docs = [" ".join(phrases) for phrases in CATEGORY_CONCEPTS.values()]
            fit_docs = list(clean_texts) + ontology_docs
            self._word_tfidf = TfidfVectorizer(
                ngram_range=(1, 2),
                min_df=1,
                max_features=4000,
                sublinear_tf=True,
            )
            self._char_tfidf = TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(3, 5),
                min_df=2,
                max_features=4000,
                sublinear_tf=True,
            )
            from scipy.sparse import hstack

            w_mat = self._word_tfidf.fit_transform(fit_docs)
            c_mat = self._char_tfidf.fit_transform(fit_docs)
            combined = hstack([w_mat * 1.35, c_mat * 0.65]).tocsr()

            # Target 384 - concept_dims SVD dims so total embedding dimension is always 384
            concept_dims = len(self._cat_names) + len(SEMANTIC_BRIDGE_GROUPS)
            n_svd = min(EMBED_DIM - concept_dims, combined.shape[1] - 1, combined.shape[0] - 1)
            n_svd = max(8, n_svd)
            self._svd = TruncatedSVD(n_components=n_svd, random_state=42)
            self._svd.fit(combined)

    def _concept_projection(self, clean_texts: List[str]) -> np.ndarray:
        """Semantic ontology projection mapping paraphrases & causal siblings into shared space."""
        out = np.zeros((len(clean_texts), len(self._cat_names) + len(SEMANTIC_BRIDGE_GROUPS)), dtype=np.float32)
        for row_idx, txt in enumerate(clean_texts):
            low = txt.lower()
            toks = tokenize(low)
            cat_hits = np.zeros(len(self._cat_names), dtype=np.float32)
            for c_idx, cat in enumerate(self._cat_names):
                phrases = CATEGORY_CONCEPTS[cat]
                score = 0.0
                for p in phrases:
                    if p in low:
                        p_toks = tokenize(p)
                        neg = False
                        for i in range(0, len(toks) - len(p_toks) + 1):
                            if toks[i:i + len(p_toks)] == p_toks:
                                if any(w in NEGATION_WORDS for w in toks[max(0, i - 3):i]):
                                    neg = True
                                break
                        if not neg:
                            score += 1.0
                cat_hits[c_idx] = min(1.0, score / 1.5)

            out[row_idx, :len(self._cat_names)] = cat_hits * 1.15
            # Add semantic bridge dimensions (e.g. pipe_burst <-> waterlogging <-> sinking_road)
            for b_idx, group in enumerate(SEMANTIC_BRIDGE_GROUPS):
                g_score = max(
                    (cat_hits[self._cat_names.index(g)] for g in group if g in self._cat_names),
                    default=0.0,
                )
                out[row_idx, len(self._cat_names) + b_idx] = g_score * 2.25
        return out

    def encode_batch(self, clean_texts: List[str]) -> np.ndarray:
        """Return L2-normalized float32 embeddings of shape (N, 384)."""
        if not clean_texts:
            return np.zeros((0, EMBED_DIM), dtype=np.float32)

        if self._st_model is not None:
            vecs = self._st_model.encode(
                clean_texts, normalize_embeddings=True, show_progress_bar=False
            )
            return np.asarray(vecs, dtype=np.float32)

        if self._word_tfidf is None or self._char_tfidf is None or self._svd is None:
            self.fit_corpus(clean_texts)

        from scipy.sparse import hstack

        w_mat = self._word_tfidf.transform(clean_texts)
        c_mat = self._char_tfidf.transform(clean_texts)
        combined = hstack([w_mat * 1.35, c_mat * 0.65]).tocsr()
        svd_vecs = self._svd.transform(combined).astype(np.float32)
        concept_vecs = self._concept_projection(clean_texts)

        # Pad to exact EMBED_DIM if small corpus limited SVD rank
        raw = np.concatenate([svd_vecs * 0.50, concept_vecs * 1.60], axis=1)
        if raw.shape[1] < EMBED_DIM:
            pad = np.zeros((raw.shape[0], EMBED_DIM - raw.shape[1]), dtype=np.float32)
            raw = np.concatenate([raw, pad], axis=1)
        elif raw.shape[1] > EMBED_DIM:
            raw = raw[:, :EMBED_DIM]

        return l2_normalize(raw)

    def encode_one(self, clean_text: str) -> np.ndarray:
        return self.encode_batch([clean_text])[0]

    def bm25_pair_score(self, query_text: str, doc_text: str) -> float:
        """Normalized BM25 + exact-ID sensitive overlap score in [0, 1]."""
        q_toks = [t for t in tokenize(query_text) if t not in TITLE_STOP]
        d_toks = [t for t in tokenize(doc_text) if t not in TITLE_STOP]
        if not q_toks or not d_toks:
            return 0.0

        # Exact token IDF-weighted overlap
        d_set = set(d_toks)
        q_set = set(q_toks)
        overlap = len(q_set & d_set) / max(1, min(len(q_set), len(d_set)))

        bm25_norm = overlap
        if self._bm25 is not None:
            scores = self._bm25.get_scores(q_toks)
            max_s = float(np.max(scores)) if len(scores) > 0 else 0.0
            if max_s > 1e-6:
                # Score doc against query terms using mean IDF approximation
                idf_sum = sum(self._bm25.idf.get(t, 0.0) for t in q_set)
                matched_idf = sum(self._bm25.idf.get(t, 0.0) for t in (q_set & d_set))
                bm25_norm = matched_idf / idf_sum if idf_sum > 1e-6 else overlap

        # Exact ID trap penalty: "Lane 4" vs "Lane 14" or "LP-402" vs "LP-412"
        q_ids = extract_exact_ids(query_text)
        d_ids = extract_exact_ids(doc_text)
        if q_ids and d_ids and set(q_ids) != set(d_ids):
            bm25_norm *= 0.15

        return float(round(max(0.0, min(1.0, bm25_norm)), 4))

    def rerank_pair(self, text_a: str, text_b: str) -> Optional[float]:
        """Optional Stage-2 CrossEncoder reranker with circuit-breaker timeout fallback."""
        if not self.use_reranker or self._reranker is None:
            return None
        try:
            t0 = time.monotonic()
            score = float(self._reranker.predict([(text_a, text_b)])[0])
            if (time.monotonic() - t0) > RERANKER_TIMEOUT_S:
                return None
            return round(max(0.0, min(1.0, score)), 4)
        except Exception as exc:
            logger.warning("Reranker circuit breaker triggered: %s", exc)
            return None

    def hybrid_score(
        self,
        dense_sim: float,
        bm25_score: float,
        query_text: str = "",
        anchor_text: str = "",
        cross_enc_score: Optional[float] = None,
    ) -> float:
        """Compute hybrid semantic + sparse score with exact-ID mismatch safeguard."""
        score = HYBRID_DENSE_WEIGHT * dense_sim + HYBRID_BM25_WEIGHT * bm25_score
        if cross_enc_score is not None:
            score = 0.55 * score + 0.45 * cross_enc_score

        # Strong penalty when BOTH texts specify distinct numeric lane/pole IDs
        if query_text and anchor_text:
            q_ids = extract_exact_ids(query_text)
            a_ids = extract_exact_ids(anchor_text)
            if q_ids and a_ids and set(q_ids) != set(a_ids):
                score *= 0.42

        return float(round(max(0.0, min(1.0, score)), 4))

    def generate_cluster_title(
        self,
        records: List[Dict[str, Any]],
        anchor_emb: np.ndarray | None,
        center_lat: float,
        center_lon: float,
    ) -> str:
        """Dynamically generate cluster title from medoid complaint + top terms + nearest landmark."""
        if not records:
            return f"Incident near {nearest_landmark_name(center_lat, center_lon)}"

        # Pick medoid text closest to anchor embedding
        best_text = records[0].get("display_text") or records[0].get("raw_text", "")
        best_sim = -1.0
        for r in records:
            emb = r.get("_emb")
            if emb is not None and anchor_emb is not None:
                sim = float(np.dot(emb, anchor_emb))
                if sim > best_sim:
                    best_sim = sim
                    best_text = r.get("display_text") or r.get("raw_text", "")

        # Extract concise informative tokens
        all_tokens: List[str] = []
        for r in records:
            for tok in tokenize(r.get("clean_text") or r.get("display_text", "")):
                if len(tok) >= 3 and tok not in TITLE_STOP and not tok.isdigit():
                    all_tokens.append(tok)

        counts = Counter(all_tokens)
        top_terms = [w for w, _ in counts.most_common(4)]
        landmark = nearest_landmark_name(center_lat, center_lon)

        # Clean medoid snippet if short, otherwise combine top terms neatly
        cleaned_medoid = re.sub(r"\[(?:PHONE|EMAIL)_REDACTED\]", "", best_text).strip(" ,.-")
        if len(cleaned_medoid) <= 58 and len(records) <= 2:
            return cleaned_medoid

        # Include exact lane/pole ID if dominant across cluster
        exact_ids = extract_exact_ids(" ".join(r.get("clean_text", "") for r in records))
        id_suffix = f" ({exact_ids[0].upper()})" if exact_ids and len(exact_ids) == 1 else ""

        phrase = " ".join(top_terms[:3]).title() if top_terms else "Civic Incident"
        if landmark.lower().split()[0] in phrase.lower():
            return f"{phrase}{id_suffix}"
        return f"{phrase} — {landmark}{id_suffix}"

    def active_window_hours(self, category: str, acute_hours: float = 6.0, chronic_hours: float = 72.0) -> float:
        return acute_hours if category in ACUTE_CATEGORIES else chronic_hours


_ENGINE_SINGLETON: Optional[NLPEngine] = None


def get_nlp_engine(load_from_cache: bool = True) -> NLPEngine:
    global _ENGINE_SINGLETON
    if _ENGINE_SINGLETON is None:
        _ENGINE_SINGLETON = NLPEngine()
        # Attempt to fit vocabulary quickly from seed CSV if available
        from backend.config import SEED_CSV_PATH
        if load_from_cache and SEED_CSV_PATH.exists():
            import csv
            texts = []
            with SEED_CSV_PATH.open("r", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    texts.append(_ENGINE_SINGLETON.preprocess(row["raw_text"])["clean_text"])
            if texts:
                _ENGINE_SINGLETON.fit_corpus(texts)
    return _ENGINE_SINGLETON
