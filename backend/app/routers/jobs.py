from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.database import get_db
from app.models import JobDescription
from app.ontology.ontology import get_ontology
from app.parsing.ner import extract_skills_from_text
from app.schemas import JobDescriptionCreate

router = APIRouter(prefix="/jobs", tags=["jobs"])


@router.post("/")
def create_job(payload: JobDescriptionCreate, db: Session = Depends(get_db)):
    ontology = get_ontology()
    raw_hits = extract_skills_from_text(payload.raw_text)
    required_skills = ontology.normalize_many(raw_hits)

    job = JobDescription(title=payload.title, raw_text=payload.raw_text, required_skills=required_skills)
    db.add(job)
    db.commit()
    db.refresh(job)
    return {
        "id": job.id,
        "title": job.title,
        "raw_text": job.raw_text,
        "required_skills": job.required_skills,
    }


@router.get("/")
def list_jobs(db: Session = Depends(get_db)):
    jobs = db.query(JobDescription).order_by(JobDescription.created_at.desc()).all()
    return [
        {"id": j.id, "title": j.title, "raw_text": j.raw_text, "required_skills": j.required_skills}
        for j in jobs
    ]


@router.get("/{job_id}")
def get_job(job_id: int, db: Session = Depends(get_db)):
    job = db.query(JobDescription).filter(JobDescription.id == job_id).first()
    if not job:
        raise HTTPException(404, "Job not found")
    return {"id": job.id, "title": job.title, "raw_text": job.raw_text, "required_skills": job.required_skills}


@router.delete("/{job_id}")
def delete_job(job_id: int, db: Session = Depends(get_db)):
    job = db.query(JobDescription).filter(JobDescription.id == job_id).first()
    if not job:
        raise HTTPException(404, "Job not found")
    db.delete(job)
    db.commit()
    return {"deleted": job_id}
