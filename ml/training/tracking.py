import os
from contextlib import contextmanager
from hashlib import file_digest
from pathlib import Path


TRACKING_DB = Path(__file__).resolve().parents[2] / "artifacts/mlflow.db"


@contextmanager
def training_run(enabled: bool, experiment: str, name: str):
    if not enabled:
        yield None
        return

    try:
        import mlflow
    except ModuleNotFoundError as error:
        if error.name != "mlflow":
            raise
        raise SystemExit("--mlflow를 사용하려면 pip install -r requirements-tracking.txt를 실행하세요.") from error

    uri = os.environ.get("MLFLOW_TRACKING_URI")
    if not uri:
        TRACKING_DB.parent.mkdir(parents=True, exist_ok=True)
        uri = f"sqlite:///{TRACKING_DB.as_posix()}"
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(experiment)
    with mlflow.start_run(run_name=name) as run:
        print(f"MLflow · {experiment} · run ID {run.info.run_id}", flush=True)
        yield mlflow


def sha256(path: Path) -> str:
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def log_training_outputs(tracking, checkpoint: Path, *reports: Path):
    tracking.log_artifact(str(checkpoint), artifact_path="checkpoints")
    tracking.set_tag("checkpoint_sha256", sha256(checkpoint))
    for report in reports:
        tracking.log_artifact(str(report), artifact_path="reports")
