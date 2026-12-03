"""Récepteur local. Seuls les push authentifiés déclenchent le flow code."""

import hashlib
import hmac
import os

from fastapi import FastAPI, HTTPException, Request
from prefect.deployments import run_deployment

app = FastAPI()


@app.post("/github")
async def github(request: Request):
    secret = os.environ["GITHUB_WEBHOOK_SECRET"].encode()
    body = await request.body()
    expected = "sha256=" + hmac.new(secret, body, hashlib.sha256).hexdigest()
    if not hmac.compare_digest(
        expected, request.headers.get("X-Hub-Signature-256", "")
    ):
        raise HTTPException(403, "Signature incorrecte")
    if request.headers.get("X-GitHub-Event") != "push":
        return {"status": "ignored"}
    delivery = request.headers.get("X-GitHub-Delivery")
    if not delivery:
        raise HTTPException(400, "Identifiant de livraison absent")
    run = await run_deployment(
        "code/ml-pipeline-code", timeout=0, idempotency_key=delivery
    )
    return {"run_id": str(run.id)}
