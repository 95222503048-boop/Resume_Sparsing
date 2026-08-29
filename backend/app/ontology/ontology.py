"""
Stand-in for the Neo4j-backed Skill Ontology described in the design doc
(section 4). For a project of this scope a real graph database is
overkill for local development, so the ontology is expressed as a JSON
document and loaded into in-memory lookup tables. The interface below
(normalize, adjacency_score, expand_implicit_skills) is the same shape
you'd want if this were swapped for real Cypher queries against Neo4j —
only the storage layer would change.
"""
import json
from functools import lru_cache

from app.config import ONTOLOGY_PATH


class SkillOntology:
    def __init__(self, path: str = ONTOLOGY_PATH):
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)

        self.canonical_skills: dict[str, list[str]] = raw["canonical_skills"]
        self.adjacency_groups: dict[str, list[str]] = raw["adjacency_groups"]
        self.implicit_rules: dict[str, list[str]] = raw["implicit_skill_rules"]
        self.adjacency_score: float = raw.get("adjacency_score", 0.7)

        # Build a reverse lookup: any synonym/alias -> canonical node name
        self._synonym_to_canonical: dict[str, str] = {}
        for canonical, synonyms in self.canonical_skills.items():
            self._synonym_to_canonical[canonical.lower()] = canonical
            for syn in synonyms:
                self._synonym_to_canonical[syn.lower()] = canonical

        # Build a reverse lookup: canonical skill -> its adjacency group name
        self._skill_to_group: dict[str, str] = {}
        for group, members in self.adjacency_groups.items():
            for m in members:
                self._skill_to_group[m] = group

    def normalize(self, raw_term: str) -> str | None:
        """Map a raw extracted term (e.g. 'K8s') to its canonical node (e.g. 'Kubernetes')."""
        return self._synonym_to_canonical.get(raw_term.strip().lower())

    def normalize_many(self, raw_terms: list[str]) -> list[str]:
        seen = set()
        result = []
        for term in raw_terms:
            canonical = self.normalize(term)
            if canonical and canonical not in seen:
                seen.add(canonical)
                result.append(canonical)
        return result

    def expand_implicit_skills(self, canonical_skills: list[str]) -> list[str]:
        """
        If a candidate lists PyTorch/TensorFlow, infer Python + Machine Learning
        automatically, per design doc section 4.2, even if not explicitly stated.
        """
        expanded = set(canonical_skills)
        for skill in canonical_skills:
            for implied in self.implicit_rules.get(skill, []):
                expanded.add(implied)
        return sorted(expanded)

    def adjacency(self, skill_a: str, skill_b: str) -> float:
        """
        Returns 1.0 for an exact canonical match, `adjacency_score` (default 0.7)
        if both skills sit in the same adjacency group (e.g. React vs Vue.js),
        else 0.0. This is what lets a JD asking for Vue.js award partial credit
        to a React-only candidate instead of a hard rejection.
        """
        if skill_a == skill_b:
            return 1.0
        group_a = self._skill_to_group.get(skill_a)
        group_b = self._skill_to_group.get(skill_b)
        if group_a and group_a == group_b:
            return self.adjacency_score
        return 0.0

    def skill_overlap_score(self, jd_skills: list[str], candidate_skills: list[str]) -> float:
        """
        Jaccard-style overlap, generalized to award partial (adjacency) credit
        instead of an all-or-nothing match. Returns a value in [0, 1].
        """
        if not jd_skills:
            return 1.0
        candidate_set = set(candidate_skills)
        total = 0.0
        for jd_skill in jd_skills:
            if jd_skill in candidate_set:
                total += 1.0
            else:
                best = max((self.adjacency(jd_skill, c) for c in candidate_set), default=0.0)
                total += best
        return round(total / len(jd_skills), 4)


@lru_cache(maxsize=1)
def get_ontology() -> SkillOntology:
    return SkillOntology()
