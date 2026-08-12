from __future__ import annotations

import mlflow

EXPERIMENT_NAME = "creditlens"


def get_experiment():
    # MLflow's filesystem store is in maintenance mode as of 2.x; sqlite is
    # the currently-recommended lightweight local backend.
    mlflow.set_tracking_uri("sqlite:///mlruns.db")
    mlflow.set_experiment(EXPERIMENT_NAME)
