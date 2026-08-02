from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.models.db import init_db
from app.routers import datasets, models, explain

app = FastAPI(
    title="ExplainAI Studio",
    description="Explainable AI Platform — SHAP, LIME, counterfactuals, fairness, drift. 100% local.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"],
)

app.include_router(datasets.router)
app.include_router(models.router)
app.include_router(explain.router)


@app.on_event("startup")
def startup():
    init_db()


@app.get("/")
def root():
    return {"status": "ok", "service": "ExplainAI Studio", "mode": "100% local"}


@app.get("/health")
def health():
    return {"status": "healthy"}
