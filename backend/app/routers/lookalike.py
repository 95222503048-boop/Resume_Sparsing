"""
Look-Alike Candidate Modeling (design doc section 6.1).
Instead of a recruiter writing Boolean queries, they pick an existing
candidate and get back the nearest neighbors by resume-text similarity.
"""
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.database import get_db
from app.models import Candidate
from app.ranking.embeddings import embed_corpus, cosine_similarity

router = APIRouter(prefix="/lookalike", tags=["lookalike"])


def _profile_text(profile: dict) -> str:
    parts = [profile.get("summary_text") or ""]
    for exp in profile.get("experience", []):
        parts.append(exp.get("title") or "")
        parts.extend(exp.get("bullets", []))
    parts.extend(profile.get("skills", []))
    return "\n".join(p for p in parts if p)


@router.get("/{candidate_id}")
def find_lookalikes(candidate_id: str, limit: int = 5, db: Session = Depends(get_db)):
    target = db.query(Candidate).filter(Candidate.id == candidate_id).first()
    if not target:
        raise HTTPException(404, "Candidate not found")

    others = db.query(Candidate).filter(Candidate.id != candidate_id).all()
    if not others:
        return {"candidate_id": candidate_id, "results": []}

    texts = {candidate_id: _profile_text(target.profile_json)}
    for o in others:
        texts[o.id] = _profile_text(o.profile_json)

    vectors = embed_corpus(texts)
    target_vector = vectors[candidate_id]

    scored = []
    for o in others:
        sim = cosine_similarity(target_vector, vectors[o.id])
        scored.append({
            "candidate_id": o.id,
            "similarity": round(sim, 4),
            "source_filename": o.source_filename,
            "skills": o.profile_json.get("skills", []),
            "top_title": (o.profile_json.get("experience") or [{}])[0].get("title"),
        })

    scored.sort(key=lambda r: r["similarity"], reverse=True)
    return {"candidate_id": candidate_id, "results": scored[:limit]}
