import os
import pickle
from datetime import datetime

from sqlalchemy import create_engine, Column, Integer, String, Text, DateTime, LargeBinary
from sqlalchemy.orm import declarative_base, sessionmaker

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./data/explainai.db")

engine = create_engine(
    DATABASE_URL, connect_args={"check_same_thread": False} if "sqlite" in DATABASE_URL else {}
)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


class Dataset(Base):
    __tablename__ = "datasets"
    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(255), unique=True, index=True)
    file_path = Column(String(512))
    columns_json = Column(Text)
    row_count = Column(Integer)
    created_at = Column(DateTime, default=datetime.utcnow)


class ModelRecord(Base):
    __tablename__ = "models"
    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(255), unique=True, index=True)
    dataset_name = Column(String(255), index=True)
    target_column = Column(String(255))
    task = Column(String(32))
    feature_names_json = Column(Text)
    metrics_json = Column(Text)
    model_blob = Column(LargeBinary)     # pickled TrainedModel
    created_at = Column(DateTime, default=datetime.utcnow)


class ExplanationRun(Base):
    __tablename__ = "explanation_runs"
    id = Column(Integer, primary_key=True, index=True)
    model_id = Column(Integer, index=True)
    run_type = Column(String(64))    # shap_global | shap_instance | lime | counterfactual | fairness | drift
    params_json = Column(Text)
    result_json = Column(Text)
    created_at = Column(DateTime, default=datetime.utcnow)


def init_db():
    os.makedirs("./data", exist_ok=True)
    Base.metadata.create_all(bind=engine)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
