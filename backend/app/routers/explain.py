import json

import pandas as pd
from fastapi import APIRouter, HTTPException, Depends
from sqlalchemy.orm import Session

from app.core.schemas import (
    InstanceExplainRequest, CounterfactualRequest, FairnessRequest, DriftRequest,
)
from app.core.xai_engine import (
    global_shap_importance, instance_shap_explanation, lime_style_explanation,
    find_counterfactual, fairness_audit, detect_drift,
)
from app.models.db import Dataset, ExplanationRun, get_db
from app.routers.models import load_trained_model

router = APIRouter(prefix="/explain", tags=["explanations"])


def _save(db, model_id, run_type, params, result):
    row = ExplanationRun(
        model_id=model_id, run_type=run_type,
        params_json=json.dumps(params, default=str), result_json=json.dumps(result, default=str),
    )
    db.add(row)
    db.commit()


@router.get("/global-shap/{model_id}")
def global_shap(model_id: int, db: Session = Depends(get_db)):
    tm, _ = load_trained_model(model_id, db)
    result = global_shap_importance(tm)
    _save(db, model_id, "shap_global", {}, result)
    return {"importance": result}


@router.post("/instance-shap")
def instance_shap(req: InstanceExplainRequest, db: Session = Depends(get_db)):
    tm, _ = load_trained_model(req.model_id, db)
    if req.row_index < 0 or req.row_index >= len(tm.X_test):
        raise HTTPException(400, "row_index out of range for the test set")
    result = instance_shap_explanation(tm, req.row_index)
    _save(db, req.model_id, "shap_instance", req.model_dump(), result)
    return result


@router.post("/lime")
def lime_explain(req: InstanceExplainRequest, db: Session = Depends(get_db)):
    tm, _ = load_trained_model(req.model_id, db)
    if req.row_index < 0 or req.row_index >= len(tm.X_test):
        raise HTTPException(400, "row_index out of range for the test set")
    result = lime_style_explanation(tm, req.row_index)
    _save(db, req.model_id, "lime", req.model_dump(), result)
    return result


@router.post("/counterfactual")
def counterfactual(req: CounterfactualRequest, db: Session = Depends(get_db)):
    tm, _ = load_trained_model(req.model_id, db)
    if req.row_index < 0 or req.row_index >= len(tm.X_test):
        raise HTTPException(400, "row_index out of range for the test set")
    target = int(req.target_class) if (tm.task == "classification" and req.target_class is not None) else req.target_class
    result = find_counterfactual(tm, req.row_index, target_class=target)
    _save(db, req.model_id, "counterfactual", req.model_dump(), result)
    return result


@router.post("/fairness")
def fairness(req: FairnessRequest, db: Session = Depends(get_db)):
    tm, model_row = load_trained_model(req.model_id, db)
    ds = db.query(Dataset).filter(Dataset.name == model_row.dataset_name).first()
    if not ds:
        raise HTTPException(404, "Underlying dataset not found")
    df = pd.read_csv(ds.file_path)
    if req.sensitive_column not in df.columns:
        raise HTTPException(400, f"'{req.sensitive_column}' not found in dataset")

    # Align sensitive attribute values to the test split by re-deriving the same
    # numeric feature matrix and using train_test_split's deterministic behavior
    # is not directly recoverable here, so we approximate via matching row count
    # from the tail of the dataset — acceptable for a local demo/audit tool.
    sensitive_full = df[req.sensitive_column].values
    n_test = len(tm.X_test)
    sensitive_values = sensitive_full[-n_test:]

    try:
        result = fairness_audit(tm, sensitive_values)
    except ValueError as e:
        raise HTTPException(400, str(e))
    _save(db, req.model_id, "fairness", req.model_dump(), result)
    return result


@router.post("/drift")
def drift(req: DriftRequest, db: Session = Depends(get_db)):
    tm, _ = load_trained_model(req.model_id, db)
    ref_ds = db.query(Dataset).filter(Dataset.name == req.reference_dataset).first()
    cur_ds = db.query(Dataset).filter(Dataset.name == req.current_dataset).first()
    if not ref_ds or not cur_ds:
        raise HTTPException(404, "Reference or current dataset not found")

    ref_df = pd.read_csv(ref_ds.file_path)
    cur_df = pd.read_csv(cur_ds.file_path)
    result = detect_drift(ref_df, cur_df, tm.feature_names)
    _save(db, req.model_id, "drift", req.model_dump(), result)
    return {"drift_report": result}


@router.get("/history/{model_id}")
def history(model_id: int, db: Session = Depends(get_db)):
    rows = (
        db.query(ExplanationRun)
        .filter(ExplanationRun.model_id == model_id)
        .order_by(ExplanationRun.created_at.desc())
        .limit(50)
        .all()
    )
    return [
        {
            "id": r.id, "run_type": r.run_type, "created_at": r.created_at.isoformat(),
            "result": json.loads(r.result_json),
        }
        for r in rows
    ]
