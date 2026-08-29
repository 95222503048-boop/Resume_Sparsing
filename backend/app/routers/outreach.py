"""
Automated Outreach Generation (design doc section 6.3).

The doc calls for generative AI to draft hyper-personalized outreach
referencing a specific parsed achievement. No LLM is wired up here — this
builds the same templated shape from the strongest quantified bullet found
in the candidate's parsed experience. Swap-in point: pass the same
`top_achievement` + job title into an LLM prompt for more natural prose.
"""
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.database import get_db
from app.models import Candidate, JobDescription

router = APIRouter(prefix="/outreach", tags=["outreach"])


def _find_top_achievement(profile: dict) -> str | None:
    for exp in profile.get("experience", []):
        for bullet in exp.get("bullets", []):
            if exp.get("quantified_bullet_count", 0) > 0:
                return bullet
    return None


@router.get("/{candidate_id}/jobs/{job_id}")
def generate_outreach(candidate_id: str, job_id: int, db: Session = Depends(get_db)):
    candidate = db.query(Candidate).filter(Candidate.id == candidate_id).first()
    job = db.query(JobDescription).filter(JobDescription.id == job_id).first()
    if not candidate or not job:
        raise HTTPException(404, "Candidate or job not found")

    profile = candidate.profile_json
    top_title = (profile.get("experience") or [{}])[0].get("title") or "your background"
    achievement = _find_top_achievement(profile)

    lines = [f"Subject: Your work on {top_title} caught our eye for the {job.title} role", ""]
    lines.append(f"Hi there,")
    lines.append("")
    lines.append(f"I came across your background as a {top_title} and thought of our open {job.title} role.")
    if achievement:
        lines.append(f'What stood out: "{achievement}" — that\'s exactly the kind of impact we\'re looking for.')
    matched = [s for s in job.required_skills if s in set(profile.get("skills", []))]
    if matched:
        lines.append(f"Your experience with {', '.join(matched[:3])} lines up closely with what the team needs.")
    lines.append("")
    lines.append("Would you be open to a short call this week to talk through the role?")
    lines.append("")
    lines.append("Best,")
    lines.append("The Recruiting Team")

    return {"candidate_id": candidate_id, "job_id": job_id, "email_draft": "\n".join(lines)}
