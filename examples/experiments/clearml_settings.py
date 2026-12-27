import hashlib
import os
from dataclasses import dataclass
from pathlib import Path

os.environ["CLEARML_VCS_WORK_DIR"] = "src"

# GitHub builds one image for each version of these two files and takes its name from here.
REPOSITORY = Path(__file__).parent.parent.parent
IMAGE_FILES = (REPOSITORY / "uv.lock").read_bytes() + (REPOSITORY / "Dockerfile").read_bytes()
JOB_IMAGE = f"ghcr.io/thewillyp/meta_learn:{hashlib.sha256(IMAGE_FILES).hexdigest()[:12]}"


@dataclass
class SlurmParams:
    options: str


@dataclass
class AwsParams:
    max_hours: float | None


ONLY_HYDRA_READER = {
    "hydra": True,
    "detect_repository": True,
    "matplotlib": False,
    "tensorflow": False,
    "tensorboard": False,
    "tfdefines": False,
    "pytorch": False,
    "xgboost": False,
    "scikit": False,
    "joblib": False,
    "fastai": False,
    "lightgbm": False,
    "megengine": False,
    "catboost": False,
    "gradio": False,
}
