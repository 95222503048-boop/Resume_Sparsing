"""
The Heuristic Multiplier Matrix (design doc section 5.3).

Final Fit Score (0-100) = semantic * 50% + experience_constraint * 30% + skill_overlap * 20%
"""
import re
from dataclasses import dataclass

from app.config import WEIGHT_EXPERIENCE, WEIGHT_SEMANTIC, WEIGHT_SKILL_OVERLAP
from app.ontology.ontology import get_ontology
from app.ranking.embeddings import semantic_score

YEARS_REQUIRED_RE = re.compile(r"(\d+)\+?\s*(?:years|yrs)", re.IGNORECASE)


@dataclass
class ScoreBreakdown:
    fit_score: float
    semantic_component: float
    experience_component: float
    skill_overlap_component: float
    required_years: float | None
    candidate_years: float
    matched_skills: list[str]
    missing_skills: list[str]


def _experience_constraint_score(required_years: float | None, candidate_years: float) -> float:
    """
    1.0 if candidate meets/exceeds the requirement (or none is stated).
    Below the bar, apply a linear decay penalty rather than a hard cutoff —
    a candidate at 4 years against a 5-year requirement should still be
    visible to a recruiter, just ranked lower.
    """
    if not required_years or required_years <= 0:
        return 1.0
    if candidate_years >= required_years:
        return 1.0
    ratio = candidate_years / required_years
    return round(max(0.0, ratio), 4)


def extract_required_years(jd_text: str) -> float | None:
    match = YEARS_REQUIRED_RE.search(jd_text)
    return float(match.group(1)) if match else None


def score_candidate(jd_text: str, jd_skills: list[str], candidate_profile: dict) -> ScoreBreakdown:
    ontology = get_ontology()

    resume_text_parts = [candidate_profile.get("summary_text") or ""]
    for exp in candidate_profile.get("experience", []):
        resume_text_parts.append(exp.get("title") or "")
        resume_text_parts.append(exp.get("company") or "")
        resume_text_parts.extend(exp.get("bullets", []))
    resume_text = "\n".join(p for p in resume_text_parts if p)

    semantic = semantic_score(jd_text, resume_text)

    required_years = extract_required_years(jd_text)
    candidate_years = candidate_profile.get("total_years_experience", 0.0)
    experience_component = _experience_constraint_score(required_years, candidate_years)

    candidate_skills = candidate_profile.get("skills", [])
    skill_overlap = ontology.skill_overlap_score(jd_skills, candidate_skills)

    fit_score = (
        semantic * WEIGHT_SEMANTIC
        + experience_component * WEIGHT_EXPERIENCE
        + skill_overlap * WEIGHT_SKILL_OVERLAP
    ) * 100

    candidate_set = set(candidate_skills)
    matched = [s for s in jd_skills if s in candidate_set]
    missing = [s for s in jd_skills if s not in candidate_set]

    return ScoreBreakdown(
        fit_score=round(fit_score, 1),
        semantic_component=semantic,
        experience_component=experience_component,
        skill_overlap_component=skill_overlap,
        required_years=required_years,
        candidate_years=candidate_years,
        matched_skills=matched,
        missing_skills=missing,
    )
