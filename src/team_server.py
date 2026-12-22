"""Single-process team server for the local authenticated tunnel."""

import json
import secrets
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import Response
from fastapi.security import HTTPBasic

from . import api, lab

base = Path.home() / ".local/share/biomatrix"
api.adaption_explain = lambda prediction: prediction
auth = HTTPBasic(auto_error=False)
app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
lab.attach(app)


@app.middleware("http")
async def login(request: Request, call_next):
    try:
        c = await auth(request)
    except HTTPException:
        c = None
    accounts = json.loads((base / "accounts.json").read_text())
    if (
        not c
        or c.username not in accounts
        or not secrets.compare_digest(accounts[c.username].encode(), c.password.encode())
    ):
        return Response(status_code=401, headers={"WWW-Authenticate": 'Basic realm="BioMatrix"'})
    if request.method != "GET" and request.headers.get("origin") not in (
        None,
        "https://" + request.headers.get("host", ""),
        "http://127.0.0.1:8010",
    ):
        return Response(status_code=403)
    request.state.member = c.username
    response = await call_next(request)
    response.headers["Cache-Control"] = "private, no-store"
    response.headers["X-Frame-Options"] = "DENY"
    return response


app.mount("/", api.app)


def serve():
    uvicorn.run(app, host="127.0.0.1", port=8010, timeout_graceful_shutdown=5)


if __name__ == "__main__":
    serve()
