"""Offline tests for FastAPI routes and AWS Lambda Function URL handler."""

from __future__ import annotations

import json

from fastapi.testclient import TestClient


def test_fastapi_health_and_custom_analyze_offline(monkeypatch) -> None:
    monkeypatch.setenv("CONV_INTEL_OFFLINE", "1")
    from conv_intel.api import app

    client = TestClient(app)
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["service"] == "conversation-intelligence-ami"

    resp = client.post(
        "/api/analyze",
        json={
            "transcript_text": (
                "[00:01] Speaker A: Let's target a 25 euro retail price.\n"
                "[00:04] Speaker B [OVERLAP]: I will model the BOM margins by Wednesday.\n"
            ),
            "mode": "diarized_structured",
            "run_judge": True,
        },
    )
    assert resp.status_code == 200
    payload = resp.json()
    assert payload["meeting_id"] == "CUSTOM-TRANSCRIPT"
    assert payload["extraction"]["action_items"][0]["owner"] in ("Speaker A", "Speaker B")
    assert payload["judge"]["rubric_quality_1_to_5"] >= 4.0


def test_fastapi_analyze_rejects_empty_request(monkeypatch) -> None:
    monkeypatch.setenv("CONV_INTEL_OFFLINE", "1")
    from conv_intel.api import app

    client = TestClient(app)
    resp = client.post("/api/analyze", json={"mode": "diarized_structured"})
    assert resp.status_code == 400


def test_lambda_handler_health_options_and_analyze(monkeypatch) -> None:
    monkeypatch.setenv("CONV_INTEL_OFFLINE", "1")
    from backend import lambda_handler

    opt = lambda_handler.handler({"requestContext": {"http": {"method": "OPTIONS", "path": "/api/analyze"}}})
    assert opt["statusCode"] == 200

    health = lambda_handler.handler({"requestContext": {"http": {"method": "GET", "path": "/api/health"}}})
    assert health["statusCode"] == 200
    hbody = json.loads(health["body"])
    assert hbody["runtime"] == "aws_lambda_function_url"
    assert hbody["live_bedrock_enabled"] is False
    assert hbody["live_polly_enabled"] is False

    analyze_recorded = lambda_handler.handler(
        {
            "requestContext": {"http": {"method": "POST", "path": "/api/analyze"}},
            "body": json.dumps(
                {
                    "meeting_id": "ES2004d",
                    "mode": "diarized_structured",
                    "run_judge": True,
                }
            ),
        }
    )
    assert analyze_recorded["statusCode"] == 200
    abody = json.loads(analyze_recorded["body"])
    assert abody["live_bedrock"] is False
    assert abody["recorded_benchmark"] is True
    assert abody["extraction"]["mode"] == "diarized_structured"

    analyze_custom = lambda_handler.handler(
        {
            "requestContext": {"http": {"method": "POST", "path": "/api/analyze"}},
            "body": json.dumps(
                {
                    "transcript_text": "Speaker A: Drop the voice chip.\nSpeaker B: I will update the spec.",
                    "mode": "diarized_structured",
                }
            ),
        }
    )
    assert analyze_custom["statusCode"] == 403

    not_found = lambda_handler.handler({"requestContext": {"http": {"method": "GET", "path": "/api/unknown"}}})
    assert not_found["statusCode"] == 404

    tts = lambda_handler.handler(
        {
            "requestContext": {"http": {"method": "POST", "path": "/api/tts"}},
            "body": json.dumps({"text": "Speaker B will send the updated bill of materials.", "voice_id": "Joanna"}),
        }
    )
    assert tts["statusCode"] == 403
