import os
import shutil
import tempfile

from fastapi import APIRouter, Depends, HTTPException, UploadFile
from sqlalchemy.orm import Session

from app.database import get_db
from app.models import Candidate
from app.parsing.serializer import parse_resume_file
from app.privacy.redact import redact_profile

router = APIRouter(prefix="/candidates", tags=["candidates"])

ALLOWED_EXTENSIONS = {".pdf", ".docx"}


@router.post("/upload")
async def upload_candidate(file: UploadFile, db: Session = Depends(get_db)):
    ext = os.path.splitext(file.filename or "")[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(400, f"Unsupported file type '{ext}'. Upload a .pdf or .docx resume.")

    with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name

    try:
        profile = parse_resume_file(tmp_path)
    except Exception as e:
        raise HTTPException(422, f"Could not parse resume: {e}")
    finally:
        os.unlink(tmp_path)

    redacted = redact_profile(profile)

    record = Candidate(
        id=profile["candidate_id"],
        source_filename=file.filename,
        profile_json=profile,
        redacted_json=redacted,
    )
    db.merge(record)
    db.commit()

    return {"candidate_id": profile["candidate_id"], "profile": profile}


@router.get("/")
def list_candidates(db: Session = Depends(get_db)):
    records = db.query(Candidate).order_by(Candidate.created_at.desc()).all()
    return [
        {"id": r.id, "source_filename": r.source_filename, "profile": r.profile_json}
        for r in records
    ]


@router.get("/{candidate_id}")
def get_candidate(candidate_id: str, redacted: bool = False, db: Session = Depends(get_db)):
    record = db.query(Candidate).filter(Candidate.id == candidate_id).first()
    if not record:
        raise HTTPException(404, "Candidate not found")
    return record.redacted_json if redacted else record.profile_json


@router.delete("/{candidate_id}")
def delete_candidate(candidate_id: str, db: Session = Depends(get_db)):
    record = db.query(Candidate).filter(Candidate.id == candidate_id).first()
    if not record:
        raise HTTPException(404, "Candidate not found")
    db.delete(record)
    db.commit()
    return {"deleted": candidate_id}
