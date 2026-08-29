"""
Explainable AI (XAI) Justifications (design doc section 6.2).

The doc calls for an LLM (e.g. GPT-4 API) to write the 3-bullet summary.
No LLM API is wired up here — this generates the same 3-bullet shape from
the score breakdown directly with templates, which is deterministic and
free to run at any volume. Swap-in point: replace `generate_explanation`'s
body with a call to your LLM of choice, passing the same ScoreBreakdown
fields as the prompt context — the function signature doesn't need to change.
"""
from app.ranking.scorer import ScoreBreakdown


def generate_explanation(breakdown: ScoreBreakdown, jd_skills: list[str]) -> list[str]:
    bullets = []

    if breakdown.matched_skills:
        shown = ", ".join(breakdown.matched_skills[:4])
        bullets.append(f"Matches {len(breakdown.matched_skills)} of {len(jd_skills)} required skills, including {shown}.")
    else:
        bullets.append("No direct skill matches were found against the listed requirements.")

    if breakdown.required_years:
        if breakdown.candidate_years >= breakdown.required_years:
            bullets.append(
                f"Meets the experience bar: {breakdown.candidate_years} years against a "
                f"{breakdown.required_years}-year requirement."
            )
        else:
            bullets.append(
                f"Below the stated experience bar: {breakdown.candidate_years} years against a "
                f"{breakdown.required_years}-year requirement."
            )
    else:
        bullets.append(f"Candidate has {breakdown.candidate_years} years of parsed experience; the JD does not state a minimum.")

    if breakdown.missing_skills:
        shown = ", ".join(breakdown.missing_skills[:3])
        bullets.append(f"Note: lacks direct experience in {shown}, though adjacent skills may offset this.")
    else:
        bullets.append("Note: no missing required skills detected.")

    return bullets
