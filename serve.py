#!/usr/bin/env python3
"""Drop-in TypeSafe Jev `/v1/systemone` HTTP server (FastAPI + uvicorn).

Matches TypeSafe's wire contract:
  - POST /v1/systemone (JSON with `model`, `state`, `questions`, optional `assets` base64 images)
  - Validates: `TypeSafe-Danger-Zone-Images: true` required when `assets` has images (else HTTP 400),
    non-empty `instructions` string per question, <= 255 options per choice/score (else HTTP 422),
    valid question types (`noul`, `choice`, `score`).
  - GET /healthz (runs concurrently on event loop while GPU route runs in FastAPI threadpool)
  - Thread-safe serialized GPU inference (`SystemOneEngine._lock`), 1 shared-state prefill + 1 batched pass.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import Body, FastAPI, Header, HTTPException

sys.path.insert(0, str(Path(__file__).resolve().parent))
from engine import SystemOneEngine


def create_app(engine: SystemOneEngine, model_label: str) -> FastAPI:
    app = FastAPI(title="Jev Replica (System One)")

    @app.get("/healthz")
    def healthz():
        active_temps = engine.pointer_head.temps if engine.pointer_head is not None else engine.temps
        return {"status": "ok", "model": model_label, "mode": engine.mode, "temps": active_temps}

    @app.post("/v1/systemone")
    def systemone(
        body: dict[str, Any] = Body(...),
        typesafe_danger_zone_images: str | None = Header(default=None, alias="TypeSafe-Danger-Zone-Images"),
    ):
        if "state" not in body or "questions" not in body:
            raise HTTPException(status_code=422, detail="Missing required fields: 'state' and 'questions'")
        questions = body["questions"]
        if not isinstance(questions, dict) or len(questions) == 0:
            raise HTTPException(status_code=422, detail="'questions' must be a non-empty object")

        assets = body.get("assets") or {}
        has_images = any(isinstance(v, dict) and v.get("type") == "image" for v in assets.values())
        if has_images and str(typesafe_danger_zone_images).lower() != "true":
            raise HTTPException(
                status_code=400,
                detail="Images are experimental. Send the header `TypeSafe-Danger-Zone-Images: true`.",
            )

        for qn, qspec in questions.items():
            if not isinstance(qspec, dict) or qspec.get("type") not in ("noul", "choice", "score"):
                raise HTTPException(status_code=422, detail=f"Unsupported or invalid question '{qn}'")
            instr = qspec.get("instructions")
            if not isinstance(instr, str) or not instr.strip():
                raise HTTPException(status_code=422, detail=f"Question '{qn}' requires non-empty 'instructions'")
            qt = qspec["type"]
            if qt == "choice":
                crit = qspec.get("criteria")
                if not isinstance(crit, dict) or len(crit) < 2 or len(crit) > 255:
                    raise HTTPException(status_code=422, detail=f"Choice '{qn}' requires 2..255 criteria entries")
            elif qt == "score":
                crit = qspec.get("criteria")
                if not isinstance(crit, list) or len(crit) < 2 or len(crit) > 255:
                    raise HTTPException(status_code=422, detail=f"Score '{qn}' requires 2..255 criteria levels")

        res = engine.predict_item(body)
        return {
            "model": model_label,
            "answers": res["answers"],
            "usage": res["usage"],
        }

    return app


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--mode", choices=["logit", "pointer"], default="pointer")
    ap.add_argument("--adapter", default="")
    ap.add_argument("--head", default="")
    ap.add_argument("--temps-json", default="")
    ap.add_argument("--model-label", default="jev-replica-1.0")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8009)
    args = ap.parse_args()

    temps = json.loads(args.temps_json) if args.temps_json else None
    eng = SystemOneEngine(
        model_id=args.model,
        mode=args.mode,
        adapter_dir=args.adapter or None,
        head_path=args.head or None,
        temps=temps,
        decimals=2,
    )
    _ = eng.predict_item({"state": "warmup", "questions": {"q": {"type": "noul", "instructions": "ok?"}}})
    app = create_app(eng, args.model_label)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
