from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.database import Base, engine
from app.routers import candidates, jobs, lookalike, outreach, rank

Base.metadata.create_all(bind=engine)

app = FastAPI(
    title="Resume Parsing & Candidate Ranking API",
    description=(
        "Parses resumes into a standardized profile, normalizes skills against "
        "a canonical ontology, and ranks candidates against job descriptions "
        "using a semantic + experience + skill-overlap scoring matrix."
    ),
    version="1.0.0",
)

origins = [
    "http://localhost:8080",
    "http://localhost:5173",
    "https://resume-sparsing.vercel.app"
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tighten this to your recruiter-portal origin in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(candidates.router)
app.include_router(jobs.router)
app.include_router(rank.router)
app.include_router(lookalike.router)
app.include_router(outreach.router)


@app.get("/health")
def health():
    return {"status": "ok"}
