import json
import os

import pandas as pd
from fastapi import APIRouter, UploadFile, File, HTTPException, Depends
from sqlalchemy.orm import Session

from app.models.db import Dataset, get_db

router = APIRouter(prefix="/datasets", tags=["datasets"])
DATA_DIR = "./data/uploads"
os.makedirs(DATA_DIR, exist_ok=True)


@router.post("/upload")
def upload_dataset(file: UploadFile = File(...), db: Session = Depends(get_db)):
    if not file.filename.endswith(".csv"):
        raise HTTPException(400, "Only CSV files are supported.")

    path = os.path.join(DATA_DIR, file.filename)
    with open(path, "wb") as f:
        f.write(file.file.read())

    df = pd.read_csv(path)
    numeric_df = df.select_dtypes(include="number")
    if numeric_df.shape[1] < 2:
        raise HTTPException(400, "Dataset needs at least 2 numeric columns.")

    name = file.filename.rsplit(".", 1)[0]
    existing = db.query(Dataset).filter(Dataset.name == name).first()
    if existing:
        existing.file_path = path
        existing.columns_json = json.dumps(list(numeric_df.columns))
        existing.row_count = len(df)
    else:
        existing = Dataset(
            name=name, file_path=path,
            columns_json=json.dumps(list(numeric_df.columns)), row_count=len(df),
        )
        db.add(existing)
    db.commit()
    db.refresh(existing)

    return {
        "dataset_name": existing.name,
        "numeric_columns": list(numeric_df.columns),
        "row_count": existing.row_count,
        "preview": df.head(10).to_dict(orient="records"),
    }


@router.get("/")
def list_datasets(db: Session = Depends(get_db)):
    rows = db.query(Dataset).all()
    return [
        {"id": r.id, "name": r.name, "columns": json.loads(r.columns_json), "row_count": r.row_count}
        for r in rows
    ]
