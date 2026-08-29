"""
Custom Named Entity Recognition (design doc section 3.2).

A fine-tuned RoBERTa BIO-tagger needs a labeled HR training set and a GPU
to serve — not something to stand up for a local demo. This module gets
the same *output shape* (ORG / ROLE / DATE tuples, contact fields, skill
mentions) using regex and dictionary lookups against the segmented text.

Swap-in point for production: replace `extract_experience_entries` and
`extract_contact` with calls to the trained transformer; keep the same
return types (`ExperienceEntry`, dict) and nothing downstream has to change.
"""
import re
from dataclasses import dataclass, field

from app.ontology.ontology import get_ontology

EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
PHONE_RE = re.compile(r"(\+?\d{1,3}[\s.-]?)?(\(?\d{3}\)?[\s.-]?)\d{3}[\s.-]?\d{4}")
LINKEDIN_RE = re.compile(r"(linkedin\.com/in/[\w-]+)", re.IGNORECASE)

DATE_RANGE_RE = re.compile(
    r"(?P<start>(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+\d{4}|\d{4})"
    r"\s*(?:-|–|to)\s*"
    r"(?P<end>(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+\d{4}|\d{4}|Present|Current)",
    re.IGNORECASE,
)

MONTHS = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
}

# <Action Verb> + <Noun> + <Quantitative Metric> pattern (design doc 3.2,
# "Action-Metric Parsing"). Looks for a bullet containing a number/percent,
# which is a strong proxy for a quantified achievement without needing a
# full dependency parse.
METRIC_RE = re.compile(r"(\d+(\.\d+)?\s?%|\$\s?\d[\d,]*|\b\d{2,}\+?\b)")
ACTION_VERBS = [
    "reduced", "decreased", "increased", "improved", "grew", "scaled",
    "built", "led", "launched", "automated", "optimized", "cut", "saved",
    "delivered", "designed", "migrated", "accelerated", "generated",
]


@dataclass
class ExperienceEntry:
    company: str | None
    title: str | None
    date_start: str | None
    date_end: str | None
    duration_months: int | None
    bullets: list[str] = field(default_factory=list)
    quantified_bullet_count: int = 0
    technologies_used: list[str] = field(default_factory=list)


def extract_contact(header_lines: list[str]) -> dict:
    blob = "\n".join(header_lines)
    email = EMAIL_RE.search(blob)
    phone = PHONE_RE.search(blob)
    linkedin = LINKEDIN_RE.search(blob)
    return {
        "email": email.group(0) if email else None,
        "phone": phone.group(0) if phone else None,
        "linkedin": linkedin.group(1) if linkedin else None,
    }


def _parse_month_year(token: str) -> tuple[int, int] | None:
    token = token.strip().lower()
    if token in ("present", "current"):
        from datetime import date
        today = date.today()
        return today.year, today.month
    m = re.match(r"([a-z]{3,})[a-z]*\.?\s+(\d{4})", token)
    if m:
        mon = MONTHS.get(m.group(1)[:3])
        if mon:
            return int(m.group(2)), mon
    y = re.match(r"^(\d{4})$", token)
    if y:
        return int(y.group(1)), 1
    return None


def _months_between(start: str, end: str) -> int | None:
    s = _parse_month_year(start)
    e = _parse_month_year(end)
    if not s or not e:
        return None
    return max(0, (e[0] - s[0]) * 12 + (e[1] - s[1]))


def extract_experience_entries(exp_lines: list[str]) -> list[ExperienceEntry]:
    """
    Groups an "Experience" section's lines into per-role blocks. A new block
    starts at any line containing a recognizable date range (a reasonable
    proxy for "Company — Title — Dates" header lines in most resume formats).
    """
    entries: list[ExperienceEntry] = []
    current: ExperienceEntry | None = None

    for raw_line in exp_lines:
        line = raw_line.strip()
        if not line:
            continue

        date_match = DATE_RANGE_RE.search(line)
        if date_match:
            if current:
                entries.append(current)
            start, end = date_match.group("start"), date_match.group("end")
            header_text = (line[: date_match.start()] + line[date_match.end():]).strip(" -–|,")
            parts = re.split(r"\s[-–|]\s|,\s", header_text)
            company = parts[0].strip() if parts else None
            title = parts[1].strip() if len(parts) > 1 else None
            current = ExperienceEntry(
                company=company or None,
                title=title or None,
                date_start=start,
                date_end=end,
                duration_months=_months_between(start, end),
            )
            continue

        if current is None:
            current = ExperienceEntry(company=None, title=None, date_start=None, date_end=None, duration_months=None)

        if line.startswith(("-", "•", "*")) or len(line) > 25:
            current.bullets.append(line.lstrip("-•* "))
            if METRIC_RE.search(line) and any(v in line.lower() for v in ACTION_VERBS):
                current.quantified_bullet_count += 1

    if current:
        entries.append(current)
    return entries


def extract_skills_from_text(text: str) -> list[str]:
    """Scans free text for any known ontology synonym and returns the raw hits found."""
    ontology = get_ontology()
    text_lower = text.lower()
    hits = []
    for synonym in ontology._synonym_to_canonical.keys():
        # word-boundary match so "go" doesn't match inside "google"
        pattern = r"(?<![a-z0-9])" + re.escape(synonym) + r"(?![a-z0-9])"
        if re.search(pattern, text_lower):
            hits.append(synonym)
    return hits
