from pathlib import Path
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from .models import NegotiateRequest, RenegotiateRequest
from .negotiator_engine import GroupNegotiatorGraph
from .sample_data import SAMPLE_TRIP

app = FastAPI(
    title="Eighty Days — Group Negotiator AI Prototype",
    version="0.1.0",
    description="Standalone microservice for multi-user trip consensus, spatial clustering, and hybrid RAG compromises."
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

engine = GroupNegotiatorGraph()
STATIC_DIR = Path(__file__).resolve().parent.parent / "static"


@app.get("/", response_class=HTMLResponse)
def serve_ui():
    return (STATIC_DIR / "index.html").read_text(encoding="utf-8")


@app.get("/api/v1/sample-trip")
def get_sample_trip():
    return SAMPLE_TRIP


@app.post("/api/v1/negotiate")
def negotiate_trip(payload: NegotiateRequest):
    return engine.run(payload)


@app.post("/api/v1/renegotiate")
def renegotiate_trip(payload: RenegotiateRequest):
    return engine.renegotiate(payload.instruction, payload.current_request)
