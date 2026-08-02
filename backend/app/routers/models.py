import json
import pickle

import pandas as pd
from fastapi import APIRouter, HTTPException, Depends
from sqlalchemy.orm import Session

from app.core.schemas import TrainModelRequest
from app.core.xai_engine import train_model
from app.models.db import Dataset, ModelRecord, get_db

router = APIRouter(prefix="/models", tags=["models"])


@router.post("/train")
def train(req: TrainModelRequest, db: Session = Depends(get_db)):
    ds = db.query(Dataset).filter(Dataset.name == req.dataset_name).first()
    if not ds:
        raise HTTPException(404, f"Dataset '{req.dataset_name}' not found.")

    df = pd.read_csv(ds.file_path)
    if req.target_column not in df.columns:
        raise HTTPException(400, f"Target column '{req.target_column}' not found.")

    tm = train_model(
        df, target_column=req.target_column, task=req.task,
        test_size=req.test_size, n_estimators=req.n_estimators,
    )

    existing = db.query(ModelRecord).filter(ModelRecord.name == req.model_name).first()
    row = existing or ModelRecord(name=req.model_name)
    row.dataset_name = req.dataset_name
    row.target_column = req.target_column
    row.task = req.task
    row.feature_names_json = json.dumps(tm.feature_names)
    row.metrics_json = json.dumps(tm.metrics)
    row.model_blob = pickle.dumps(tm)
    if not existing:
        db.add(row)
    db.commit()
    db.refresh(row)

    return {
        "model_id": row.id, "name": row.name, "task": row.task,
        "feature_names": tm.feature_names, "metrics": tm.metrics,
    }


@router.get("/")
def list_models(db: Session = Depends(get_db)):
    rows = db.query(ModelRecord).all()
    return [
        {
            "id": r.id, "name": r.name, "dataset_name": r.dataset_name,
            "target_column": r.target_column, "task": r.task,
            "feature_names": json.loads(r.feature_names_json),
            "metrics": json.loads(r.metrics_json),
        }
        for r in rows
    ]


@router.get("/{model_id}")
def get_model(model_id: int, db: Session = Depends(get_db)):
    r = db.query(ModelRecord).filter(ModelRecord.id == model_id).first()
    if not r:
        raise HTTPException(404, "Model not found")
    return {
        "id": r.id, "name": r.name, "dataset_name": r.dataset_name,
        "target_column": r.target_column, "task": r.task,
        "feature_names": json.loads(r.feature_names_json),
        "metrics": json.loads(r.metrics_json),
    }


def load_trained_model(model_id: int, db: Session):
    r = db.query(ModelRecord).filter(ModelRecord.id == model_id).first()
    if not r:
        raise HTTPException(404, "Model not found")
    return pickle.loads(r.model_blob), r
