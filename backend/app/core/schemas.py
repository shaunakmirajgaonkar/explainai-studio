from pydantic import BaseModel


class TrainModelRequest(BaseModel):
    dataset_name: str
    model_name: str
    target_column: str
    task: str = "classification"
    test_size: float = 0.2
    n_estimators: int = 200


class InstanceExplainRequest(BaseModel):
    model_id: int
    row_index: int


class CounterfactualRequest(BaseModel):
    model_id: int
    row_index: int
    target_class: float | None = None


class FairnessRequest(BaseModel):
    model_id: int
    sensitive_column: str


class DriftRequest(BaseModel):
    model_id: int
    reference_dataset: str
    current_dataset: str
