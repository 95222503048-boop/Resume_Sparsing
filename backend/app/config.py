import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "app", "data")
ONTOLOGY_PATH = os.path.join(DATA_DIR, "skills_ontology.json")
DATABASE_URL = os.environ.get("DATABASE_URL", f"sqlite:///{os.path.join(BASE_DIR, 'resume_ranker.db')}")

# Scoring weights for the Heuristic Multiplier Matrix (see design doc section 5.3)
WEIGHT_SEMANTIC = 0.5
WEIGHT_EXPERIENCE = 0.3
WEIGHT_SKILL_OVERLAP = 0.2
