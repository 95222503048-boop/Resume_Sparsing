"""
Heuristic + ML segmentation (design doc section 3.1, second bullet).

Groups lines into logical sections (Experience, Education, Skills, ...) by
combining two signals: relative font size (a bigger, often-bold line is
likely a header) and a keyword dictionary of common resume section titles.
This is the "heuristic" half of the doc's "Heuristic + ML Segmentation" —
the ML half (a trained header classifier) is the natural next upgrade once
there's labeled training data from real usage.
"""
import re

from app.parsing.extract_text import Line

SECTION_KEYWORDS = {
    "experience": ["experience", "work experience", "employment", "professional experience"],
    "education": ["education", "academic background"],
    "skills": ["skills", "technical skills", "core competencies", "technologies"],
    "summary": ["summary", "objective", "profile"],
    "projects": ["projects", "personal projects"],
    "certifications": ["certifications", "licenses"],
}

HEADER_LINE_RE = re.compile(r"^[A-Z][A-Za-z /&]{2,40}$")


def _looks_like_header(line: Line, median_size: float) -> str | None:
    text_clean = line.text.strip().lower().rstrip(":")
    for section, keywords in SECTION_KEYWORDS.items():
        if text_clean in keywords:
            return section

    # Fallback: an all-caps or title-case short line, notably larger than
    # the document's median font size, is treated as an unrecognized header
    # and filed under "other" rather than silently merged into the section above.
    if line.font_size and median_size and line.font_size >= median_size * 1.15:
        if HEADER_LINE_RE.match(line.text.strip()) and len(line.text.split()) <= 5:
            return "other"
    return None


def segment(lines: list[Line]) -> dict[str, list[str]]:
    sizes = [l.font_size for l in lines if l.font_size]
    median_size = sorted(sizes)[len(sizes) // 2] if sizes else 0

    sections: dict[str, list[str]] = {"header": []}
    current = "header"

    for line in lines:
        detected = _looks_like_header(line, median_size)
        if detected:
            current = detected
            sections.setdefault(current, [])
            continue
        sections.setdefault(current, []).append(line.text)

    return sections
