"""
Algorithmic Blind Auditions (design doc section 7.1).

Redacts identity-correlated fields from a candidate profile before it's
shown to the ranking engine's *explanation* surface or exported for
audit review. Ranking math itself already only ever touches skills/
experience/embeddings, never name or contact fields — this module is for
producing a redacted view for humans (e.g. a blind-review UI) and for
export/audit logs.
"""
import re

GRAD_YEAR_RE = re.compile(r"\b(19|20)\d{2}\b")
CLUB_RE = re.compile(
    r"(president|member|treasurer|secretary) of ([A-Z][\w& ]+)",
    re.IGNORECASE,
)


def redact_profile(profile: dict) -> dict:
    redacted = dict(profile)

    redacted["contact"] = {
        "email": "[REDACTED]" if profile.get("contact", {}).get("email") else None,
        "phone": "[REDACTED]" if profile.get("contact", {}).get("phone") else None,
        "linkedin": "[REDACTED]" if profile.get("contact", {}).get("linkedin") else None,
    }

    education = dict(profile.get("education") or {})
    if education.get("raw_text"):
        education["raw_text"] = GRAD_YEAR_RE.sub("[YEAR REDACTED]", education["raw_text"])
    redacted["education"] = education

    def _scrub_clubs(text: str | None) -> str | None:
        # Only strips club/org affiliations (a gender/culture bias vector).
        # Deliberately does NOT touch bare 4-digit numbers here: experience
        # bullets routinely contain metrics like "2000+ transactions/sec"
        # that a naive year-pattern would misidentify and clobber.
        if not text:
            return text
        return CLUB_RE.sub(lambda m: f"{m.group(1)} of [Organization Redacted]", text)

    redacted["summary_text"] = _scrub_clubs(profile.get("summary_text"))

    scrubbed_experience = []
    for entry in profile.get("experience", []):
        e = dict(entry)
        e["bullets"] = [_scrub_clubs(b) for b in entry.get("bullets", [])]
        scrubbed_experience.append(e)
    redacted["experience"] = scrubbed_experience

    redacted.pop("raw_sections", None)  # raw text may still contain a name in the header
    redacted["candidate_id"] = profile["candidate_id"]  # keep only the anonymous internal ID
    return redacted
