"""
Data standardization / JSON serialization (design doc section 3.3).
Produces a payload matching the schema shape shown in the doc.
"""
import re
import uuid

from app.ontology.ontology import get_ontology
from app.parsing.extract_text import extract_text_lines
from app.parsing.ner import extract_contact, extract_experience_entries, extract_skills_from_text
from app.parsing.segmenter import segment

DEGREE_PATTERNS = [
    (r"\bph\.?d\.?\b", "PhD"),
    (r"\bmaster'?s?\b|\bm\.?s\.?c?\.?\b|\bmba\b", "Masters"),
    (r"\bbachelor'?s?\b|\bb\.?s\.?c?\.?\b|\bb\.?a\.?\b|\bb\.?tech\b", "Bachelors"),
    (r"\bassociate'?s?\b", "Associate"),
]


def _detect_degree(education_text: str) -> str | None:
    low = education_text.lower()
    for pattern, label in DEGREE_PATTERNS:
        if re.search(pattern, low):
            return label
    return None


def _detect_major(education_text: str) -> str | None:
    m = re.search(r"(?:in|of)\s+([A-Z][A-Za-z &]+?)(?:,|\.|\n|$)", education_text)
    return m.group(1).strip() if m else None


def parse_resume_file(path: str, candidate_id: str | None = None) -> dict:
    ontology = get_ontology()

    lines = extract_text_lines(path)
    sections = segment(lines)

    contact = extract_contact(sections.get("header", []))

    exp_lines = sections.get("experience", [])
    experience_entries = extract_experience_entries(exp_lines)

    total_months = sum(e.duration_months or 0 for e in experience_entries)
    total_years_experience = round(total_months / 12, 1)

    all_experience_text = "\n".join(exp_lines)
    skills_section_text = "\n".join(sections.get("skills", []))
    projects_text = "\n".join(sections.get("projects", []))

    raw_skill_hits = extract_skills_from_text(
        "\n".join([all_experience_text, skills_section_text, projects_text])
    )
    canonical_skills = ontology.normalize_many(raw_skill_hits)
    canonical_skills = ontology.expand_implicit_skills(canonical_skills)  # section 4.2

    experience_payload = []
    for e in experience_entries:
        entry_skills = ontology.normalize_many(extract_skills_from_text("\n".join(e.bullets)))
        experience_payload.append({
            "company": e.company,
            "title": e.title,
            "date_start": e.date_start,
            "date_end": e.date_end,
            "duration_months": e.duration_months,
            "technologies_used": entry_skills,
            "bullets": e.bullets,
            "quantified_bullet_count": e.quantified_bullet_count,
        })

    education_text = "\n".join(sections.get("education", []))

    profile = {
        "candidate_id": candidate_id or f"cnd_{uuid.uuid4().hex[:8]}",
        "contact": contact,
        "total_years_experience": total_years_experience,
        "experience": experience_payload,
        "education": {
            "degree_level": _detect_degree(education_text),
            "major": _detect_major(education_text),
            "raw_text": education_text or None,
        },
        "skills": canonical_skills,
        "summary_text": "\n".join(sections.get("summary", [])) or None,
        "raw_sections": sections,
    }
    return profile
