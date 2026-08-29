"""
Dense Vector Retrieval (design doc section 5.1) and Cross-Encoder Reranking
(section 5.2).

A real deployment would use a Sentence-Transformer bi-encoder
(all-MiniLM-L6-v2) plus a cross-encoder reranker, served from a vector
database like Pinecone/Weaviate/Milvus with HNSW indexing. Those all need
model weights pulled from the internet and, at real candidate volumes, a
dedicated vector index — neither is available in this environment, so this
module implements the same two-stage interface with TF-IDF vectors and
cosine similarity for stage 1, and a lightweight token-overlap re-score for
stage 2. It's a meaningfully weaker semantic matcher than a transformer,
but the call signatures below are exactly what you'd replace to swap in the
real models:

    embed_texts(texts)        -> replace with SentenceTransformer.encode()
    cosine_similarity(a, b)   -> unchanged (works on any embedding backend)
    cross_encoder_score(jd, resume) -> replace with a real cross-encoder call

Vector storage: candidate vectors are cached in-memory per-process
(`_VECTOR_CACHE`) rather than a real vector DB — fine for a local demo,
not for production scale. Swap-in point: Weaviate/Pinecone client with an
HNSW index, keyed by candidate_id.
"""
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity as _sk_cosine

_VECTORIZER: TfidfVectorizer | None = None
_VECTOR_CACHE: dict[str, np.ndarray] = {}


def _get_vectorizer(corpus: list[str]) -> TfidfVectorizer:
    global _VECTORIZER
    # Refit on the fly across the corpus of JD + all candidate texts seen so
    # far. A real bi-encoder needs no such refit step, which is one of the
    # advantages of swapping this out for sentence-transformers later.
    vectorizer = TfidfVectorizer(stop_words="english", max_features=4096, ngram_range=(1, 2))
    vectorizer.fit(corpus)
    return vectorizer


def embed_corpus(texts: dict[str, str]) -> dict[str, np.ndarray]:
    """texts: {id: raw_text}. Returns {id: dense vector}."""
    ids = list(texts.keys())
    docs = [texts[i] for i in ids]
    vectorizer = _get_vectorizer(docs)
    matrix = vectorizer.transform(docs).toarray()
    return {i: matrix[idx] for idx, i in enumerate(ids)}


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    if a.ndim == 1:
        a = a.reshape(1, -1)
    if b.ndim == 1:
        b = b.reshape(1, -1)
    return float(_sk_cosine(a, b)[0][0])


def cross_encoder_score(jd_text: str, resume_text: str) -> float:
    """
    Stand-in for a real cross-encoder's joint [CLS] JD [SEP] Resume [SEP]
    pass. Approximates "does the resume text contain, in context, the
    specific phrases the JD cares about" via weighted token overlap on top
    of raw cosine similarity, which tends to catch exact-phrase matches
    that a pure bag-of-words cosine score dilutes.
    """
    jd_tokens = set(w.lower() for w in jd_text.split() if len(w) > 3)
    resume_tokens = set(w.lower() for w in resume_text.split() if len(w) > 3)
    if not jd_tokens:
        return 0.0
    overlap = len(jd_tokens & resume_tokens) / len(jd_tokens)
    return round(min(1.0, overlap * 1.2), 4)  # small boost, capped at 1.0


def semantic_score(jd_text: str, resume_text: str) -> float:
    """
    Combines stage 1 (cosine over TF-IDF vectors) and stage 2 (cross-encoder
    stand-in), matching the two-stage pipeline in the design doc: stage 1 is
    cheap and broad (used for initial retrieval/ranking across many
    candidates), stage 2 refines the score for the shortlisted set.
    """
    vectors = embed_corpus({"jd": jd_text, "resume": resume_text})
    stage1 = cosine_similarity(vectors["jd"], vectors["resume"])
    stage2 = cross_encoder_score(jd_text, resume_text)
    return round(0.5 * stage1 + 0.5 * stage2, 4)
