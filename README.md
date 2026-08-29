# Sift — Resume Parsing & Candidate Ranking

A working implementation of the platform described in the project brief:
resumes go in, standardized candidate profiles come out, and candidates get
ranked against a job description with an explainable, auditable score.

This is built to **run locally today** (`pip install`, `uvicorn`, open
`index.html`) rather than requiring a GPU cluster, a Postgres instance, and
three separate databases before you can see it work. Every place the brief
calls for infrastructure this project doesn't stand up — LayoutLMv3, a
fine-tuned NER transformer, Weaviate, Neo4j, Celery/RabbitMQ, Kubernetes —
is implemented with a lightweight equivalent **behind the same interface**,
with a docstring at the top of the file explaining exactly what to swap in
for production scale. See "Production swap-in map" below for the full list.

## What's implemented

| Design doc section | What's here |
|---|---|
| 3.1 Spatial-aware parsing | `pdfplumber` word-bounding-box clustering (PDF) + paragraph order (DOCX) — solves the two-column problem without a trained layout model |
| 3.1 Heuristic + ML segmentation | Font-size + keyword header detection, grouping lines into Experience/Education/Skills/etc. |
| 3.2 Custom NER | Regex + dictionary extraction of contact info, company/title/date-range entities, and quantified-achievement bullets |
| 3.3 JSON serialization | Structured candidate profile matching the brief's schema |
| 4.1–4.2 Skill ontology & adjacency | `skills_ontology.json` — canonical skills, synonym mapping, adjacency groups, implicit-skill inference (PyTorch → Python + ML) |
| 5.1–5.3 Ranking pipeline | TF-IDF cosine similarity (stage 1) + token-overlap reranking (stage 2) + the Heuristic Multiplier Matrix (semantic 50% / experience 30% / skill overlap 20%) |
| 6.1 Look-alike modeling | `/lookalike/{candidate_id}` — nearest neighbors by resume-text similarity |
| 6.2 Explainable AI | Template-generated 3-bullet match justifications from the actual score breakdown |
| 6.3 Automated outreach | `/outreach/{candidate_id}/jobs/{job_id}` — drafts a personalized email referencing a real parsed achievement |
| 7.1 Blind auditions | `redact_profile()` strips name/email/phone/linkedin/grad-year/club-affiliation before a candidate is shown for blind review |
| 8.3 Model drift feedback | `PATCH /rank/scores/{id}/decision` records recruiter accept/reject actions against each score, ready to feed a retraining pipeline |

## Production swap-in map

Every simplification below is isolated behind a stable function signature —
swapping the implementation doesn't require touching the callers.

| This project uses | Production target | Where |
|---|---|---|
| Regex/dictionary NER | Fine-tuned RoBERTa (BIO tagging) | `app/parsing/ner.py` |
| pdfplumber bounding boxes | LayoutLMv3 | `app/parsing/extract_text.py` |
| TF-IDF + cosine | Sentence-Transformers bi-encoder (`all-MiniLM-L6-v2`) | `app/ranking/embeddings.py` |
| Token-overlap rerank | Real cross-encoder | `app/ranking/embeddings.py` |
| In-memory vectors | Weaviate / Pinecone (HNSW) | `app/ranking/embeddings.py` |
| JSON file ontology | Neo4j graph | `app/ontology/ontology.py` |
| SQLite | PostgreSQL | change `DATABASE_URL` in `app/config.py` — the ORM layer doesn't change |
| Synchronous FastAPI upload | S3 + RabbitMQ + Celery workers | `app/routers/candidates.py` |
| Template XAI bullets / outreach | GPT-4 (or similar) API call | `app/ranking/explain.py`, `app/routers/outreach.py` |

## Project structure

```
resume-ranker/
├── backend/
│   ├── app/
│   │   ├── main.py                # FastAPI app
│   │   ├── config.py               # paths, scoring weights, DB URL
│   │   ├── database.py / models.py / schemas.py
│   │   ├── data/skills_ontology.json
│   │   ├── parsing/                # extract_text, segmenter, ner, serializer
│   │   ├── ontology/ontology.py
│   │   ├── ranking/                # embeddings, scorer, explain
│   │   ├── privacy/redact.py
│   │   └── routers/                # candidates, jobs, rank, lookalike, outreach
│   ├── tests/
│   │   ├── test_parsing.py
│   │   └── sample_data/sample_resume.docx
│   ├── requirements.txt
│   └── Dockerfile
├── frontend/
│   ├── index.html                  # single-page recruiter dashboard, no build step
│   └── Dockerfile
├── docker-compose.yml
└── README.md
```

## Running it locally

### Backend

```bash
cd backend
python3 -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

The API is now at `http://localhost:8000` — interactive docs at
`http://localhost:8000/docs`.

### Frontend

The frontend is a single static HTML file with no build step. Just open it:

```bash
cd frontend
python3 -m http.server 8080
# then visit http://localhost:8080
```

Or just double-click `frontend/index.html` — it talks to the API at
`http://localhost:8000` by default. To point it elsewhere, set
`window.SIFT_API_BASE` in a `<script>` tag before `index.html`'s own script
runs, or edit the `API` constant near the top of the `<script>` block.

### Tests

```bash
cd backend
pip install pytest
pytest tests/ -v
```

### Docker

```bash
docker compose up --build
# backend:  http://localhost:8000
# frontend: http://localhost:8080
```

## Using it

1. Open the frontend. Paste a job description and title, click **Save job
   description**.
2. Drag a few `.pdf` or `.docx` resumes into the upload zone.
3. Candidates are automatically ranked against the selected job — each card
   shows the fit score, the semantic/experience/skill-overlap breakdown, and
   a 3-bullet explanation of *why* that score was given.
4. Click **Draft outreach** on a card to generate a personalized email
   referencing a real achievement pulled from that candidate's resume.
5. **Shortlist** / **Pass** on a card records a recruiter decision — this is
   the signal a production retraining pipeline (design doc §8.3) would
   consume to detect and correct model drift.

## Ethical AI notes (design doc §7)

- `redact_profile()` (`app/privacy/redact.py`) strips name-correlated fields
  and generalizes club/organization affiliations before a profile is shown
  for blind review, and strips graduation years from education text —
  while leaving numeric *metrics* in experience bullets untouched (a
  regression test in `test_parsing.py` covers this, since a naive
  "redact 4-digit numbers" rule would otherwise clobber things like
  "2000+ transactions/sec").
- This project does **not** implement adversarial debiasing of vector
  embeddings (design doc §7.2) — that requires a trained embedding model
  and a labeled bias-evaluation set, neither of which fits a starter
  project. The TF-IDF vectors used here don't carry the same
  gender/name-association risks a pretrained language model would, but
  that's an accident of the simpler technique, not a designed-in
  protection — flag this explicitly if this codebase is extended with a
  real transformer embedding model.

## Known limitations

- **Parsing accuracy**: the regex/heuristic parser handles common resume
  layouts well but isn't as robust as a trained NER model — most failure
  modes are unusual date formats or resumes with no clear section headers.
- **Semantic scoring is weaker than a real transformer**: TF-IDF measures
  word overlap, not meaning, so it won't catch two truly different phrasings
  of the same skill (e.g. "led a team" vs "managed direct reports") the way
  a fine-tuned embedding model would.
- **Single-process, in-memory vector cache**: fine for a demo or small
  team; re-embeds the whole corpus on every ranking call rather than
  maintaining a persistent index.
