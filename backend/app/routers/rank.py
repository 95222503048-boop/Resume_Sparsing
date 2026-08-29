from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.database import get_db
from app.models import Candidate, JobDescription, Score
from app.ranking.explain import generate_explanation
from app.ranking.scorer import score_candidate
from app.schemas import RecruiterDecisionUpdate

router = APIRouter(prefix="/rank", tags=["ranking"])


@router.post("/jobs/{job_id}")
def rank_candidates(job_id: int, db: Session = Depends(get_db)):
    job = db.query(JobDescription).filter(JobDescription.id == job_id).first()
    if not job:
        raise HTTPException(404, "Job not found")

    candidates = db.query(Candidate).all()
    if not candidates:
        return {"job_id": job_id, "results": []}

    results = []
    for candidate in candidates:
        breakdown = score_candidate(job.raw_text, job.required_skills, candidate.profile_json)
        explanation = generate_explanation(breakdown, job.required_skills)

        score_record = Score(
            candidate_id=candidate.id,
            job_id=job.id,
            fit_score=breakdown.fit_score,
            semantic_component=breakdown.semantic_component,
            experience_component=breakdown.experience_component,
            skill_overlap_component=breakdown.skill_overlap_component,
            explanation_json=explanation,
        )
        db.add(score_record)

        results.append({
            "candidate_id": candidate.id,
            "job_id": job.id,
            "fit_score": breakdown.fit_score,
            "semantic_component": breakdown.semantic_component,
            "experience_component": breakdown.experience_component,
            "skill_overlap_component": breakdown.skill_overlap_component,
            "explanation": explanation,
            "candidate_summary": {
                "source_filename": candidate.source_filename,
                "total_years_experience": candidate.profile_json.get("total_years_experience"),
                "skills": candidate.profile_json.get("skills", []),
                "top_title": (candidate.profile_json.get("experience") or [{}])[0].get("title"),
            },
        })

    db.commit()
    results.sort(key=lambda r: r["fit_score"], reverse=True)
    return {"job_id": job_id, "results": results}


@router.patch("/scores/{score_id}/decision")
def record_decision(score_id: int, payload: RecruiterDecisionUpdate, db: Session = Depends(get_db)):
    """
    Model Drift Monitoring (design doc section 8.3): captures the
    recruiter's accept/reject action against a ranked candidate. In
    production this feeds a retraining pipeline that adjusts the Heuristic
    Multiplier Matrix weights when highly-ranked candidates are
    consistently rejected; here it's persisted so that signal exists to
    build that pipeline against.
    """
    if payload.decision not in ("accepted", "rejected"):
        raise HTTPException(400, "decision must be 'accepted' or 'rejected'")
    score = db.query(Score).filter(Score.id == score_id).first()
    if not score:
        raise HTTPException(404, "Score not found")
    score.recruiter_decision = payload.decision
    db.commit()
    return {"score_id": score_id, "decision": payload.decision}
