"""
Run with: pytest tests/ -v
(requires the backend requirements installed — see README)
"""
import os

import pytest

from app.ontology.ontology import get_ontology
from app.parsing.ner import extract_skills_from_text
from app.parsing.serializer import parse_resume_file
from app.privacy.redact import redact_profile
from app.ranking.scorer import score_candidate

SAMPLE_RESUME = os.path.join(os.path.dirname(__file__), "sample_data", "sample_resume.docx")


@pytest.fixture(scope="module")
def profile():
    return parse_resume_file(SAMPLE_RESUME)


def test_parses_contact_info(profile):
    assert profile["contact"]["email"] == "jordan.rivera@example.com"
    assert "linkedin.com/in/jordanrivera" in (profile["contact"]["linkedin"] or "")


def test_extracts_experience_entries(profile):
    assert len(profile["experience"]) == 2
    assert profile["experience"][0]["company"] == "FinTech Innovators"
    assert profile["experience"][0]["duration_months"] > 0


def test_normalizes_and_infers_skills(profile):
    # "K8s"-style synonyms should normalize; PyTorch/Django-style implicit
    # inference isn't triggered by this sample, but Kubernetes must map cleanly.
    assert "Kubernetes" in profile["skills"]
    assert "PostgreSQL" in profile["skills"]


def test_ontology_synonym_normalization():
    ontology = get_ontology()
    assert ontology.normalize("K8s") == "Kubernetes"
    assert ontology.normalize("google cloud") == "GCP"
    assert ontology.normalize("not-a-real-skill") is None


def test_ontology_adjacency_partial_credit():
    ontology = get_ontology()
    # React and Vue.js are both in the frontend_frameworks adjacency group
    assert 0 < ontology.adjacency("React", "Vue.js") < 1
    assert ontology.adjacency("React", "React") == 1.0
    assert ontology.adjacency("React", "PostgreSQL") == 0.0


def test_implicit_skill_inference():
    ontology = get_ontology()
    expanded = ontology.expand_implicit_skills(["PyTorch"])
    assert "Python" in expanded
    assert "Machine Learning" in expanded


def test_scoring_rewards_matched_skills(profile):
    jd_text = "Senior engineer, 3+ years, Python and Kubernetes required."
    jd_skills = get_ontology().normalize_many(extract_skills_from_text(jd_text))
    breakdown = score_candidate(jd_text, jd_skills, profile)
    assert breakdown.fit_score > 0
    assert "Kubernetes" in breakdown.matched_skills


def test_scoring_penalizes_experience_shortfall(profile):
    jd_text = "Requires 50+ years of experience in Python."
    jd_skills = ["Python"]
    breakdown = score_candidate(jd_text, jd_skills, profile)
    assert breakdown.experience_component < 1.0


def test_redaction_strips_pii_but_keeps_metrics(profile):
    redacted = redact_profile(profile)
    assert redacted["contact"]["email"] == "[REDACTED]"
    # metric numbers in bullets must survive redaction (regression test)
    all_bullets = " ".join(
        b for entry in redacted["experience"] for b in entry["bullets"]
    )
    assert "2000+" in all_bullets or "40%" in all_bullets
