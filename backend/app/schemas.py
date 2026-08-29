from pydantic import BaseModel


class JobDescriptionCreate(BaseModel):
    title: str
    raw_text: str


class JobDescriptionOut(BaseModel):
    id: int
    title: str
    raw_text: str
    required_skills: list[str]

    class Config:
        from_attributes = True


class CandidateOut(BaseModel):
    id: str
    source_filename: str | None
    profile: dict

    class Config:
        from_attributes = True


class ScoreOut(BaseModel):
    candidate_id: str
    job_id: int
    fit_score: float
    semantic_component: float
    experience_component: float
    skill_overlap_component: float
    explanation: list[str]
    candidate_summary: dict
    recruiter_decision: str | None = None


class RecruiterDecisionUpdate(BaseModel):
    decision: str  # 'accepted' | 'rejected'
