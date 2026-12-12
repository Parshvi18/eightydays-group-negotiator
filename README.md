# Eighty Days — Group Negotiator AI (Standalone Prototype)

An independent, drop-in prototype of the **Group Negotiator AI** feature for `eightydays.ai`.
It runs locally with **zero external API keys** so you can test the full workflow immediately, and is structured as a clean FastAPI microservice ready to integrate into Eighty Days' NestJS/TypeScript backend later.

## Quick Start (2 minutes)

```bash
python -m venv venv
# Windows: venv\Scripts\activate
# macOS/Linux: source venv/bin/activate

pip install -r requirements.txt
python run.py
```

Open **http://127.0.0.1:8000** in your browser.

## What You Can Test
1. **Conflict Profiling:** Automatically flags budget clashes (e.g., Thalassa vetoed by Rohan) and dietary gaps (e.g., Bombil lacking vegan options for Maya).
2. **Spatial Clustering + 2-Opt Routing:** Groups pins into geographic day clusters (North Goa, Panjim, South Goa) and orders stops to eliminate backtracking.
3. **Hybrid Vector + Geo RAG Compromises:** When a day lacks an inclusive food/chill stop, the engine queries curated Eighty Days playlists within an 8 km radius matching the group's blended preference vector.
4. **Live Re-Negotiation:** Type natural instructions like *"Make it more budget friendly for Rohan"* or *"Make it less packed"* in the top bar.

## Integrating into Eighty Days Later
- **API Contract:** Call `POST /api/v1/negotiate` from Eighty Days' NestJS backend whenever a user clicks **"Build Group Plan"** on a shared trip board.
- **Swap Local Vector Store -> Qdrant/pgvector:** Replace `LocalVectorRAG` in `app/negotiator_engine.py` with your production Qdrant or `pgvector` client.
- **Swap Template Synthesizer -> LLM:** Plug `OPENAI_API_KEY` or `GEMINI_API_KEY` into `node_4_synthesize` for richer conversational rationales.
