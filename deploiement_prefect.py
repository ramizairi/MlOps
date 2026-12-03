from prefect import serve
from prefect.schedules import Cron

from pipeline_prefect import FLOWS

CRONS = {"all": "0 2 * * *", "train": "0 3 * * 1", "predict": "0 * * * *"}

if __name__ == "__main__":
    deployments = []
    for name, flow in FLOWS.items():
        schedules = (
            [Cron(CRONS[name], timezone="Africa/Tunis")] if name in CRONS else []
        )
        deployment = flow.to_deployment(name=f"ml-pipeline-{name}", schedules=schedules)
        deployments.append(deployment)
    serve(*deployments, limit=1)
