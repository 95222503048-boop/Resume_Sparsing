"""
Data Storage Layer (design doc section 8.2).

Production target: PostgreSQL for relational data (recruiter profiles, job
requisitions, interview stages, structured resume JSON), a vector database
(Weaviate) for embeddings, and Neo4j for the skill ontology graph. For local
development this uses SQLite through the same SQLAlchemy models — the ORM
layer means swapping DATABASE_URL to a Postgres connection string is the
only change needed to move to Postgres; the vector/graph pieces are already
isolated in app/ranking and app/ontology respectively (see their module
docstrings for the production swap-in points).
"""
from sqlalchemy import Column, DateTime, Float, ForeignKey, Integer, JSON, String, func
from sqlalchemy.orm import relationship

from app.database import Base


class Candidate(Base):
    __tablename__ = "candidates"

    id = Column(String, primary_key=True)  # candidate_id, e.g. "cnd_98765"
    source_filename = Column(String, nullable=True)
    profile_json = Column(JSON, nullable=False)      # full parsed profile (section 3.3 schema)
    redacted_json = Column(JSON, nullable=False)      # PII-redacted view (section 7.1)
    created_at = Column(DateTime(timezone=True), server_default=func.now())

    scores = relationship("Score", back_populates="candidate", cascade="all, delete-orphan")


class JobDescription(Base):
    __tablename__ = "job_descriptions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    title = Column(String, nullable=False)
    raw_text = Column(String, nullable=False)
    required_skills = Column(JSON, nullable=False, default=list)
    created_at = Column(DateTime(timezone=True), server_default=func.now())

    scores = relationship("Score", back_populates="job", cascade="all, delete-orphan")


class Score(Base):
    __tablename__ = "scores"

    id = Column(Integer, primary_key=True, autoincrement=True)
    candidate_id = Column(String, ForeignKey("candidates.id"), nullable=False)
    job_id = Column(Integer, ForeignKey("job_descriptions.id"), nullable=False)

    fit_score = Column(Float, nullable=False)
    semantic_component = Column(Float, nullable=False)
    experience_component = Column(Float, nullable=False)
    skill_overlap_component = Column(Float, nullable=False)
    explanation_json = Column(JSON, nullable=False)  # list[str] XAI bullets (section 6.2)

    recruiter_decision = Column(String, nullable=True)  # 'accepted' | 'rejected' | null — model drift feedback (section 8.3)
    created_at = Column(DateTime(timezone=True), server_default=func.now())

    candidate = relationship("Candidate", back_populates="scores")
    job = relationship("JobDescription", back_populates="scores")
