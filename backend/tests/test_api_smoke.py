from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

from app.main import app


def _make_pdf_bytes(tmp_path: Path) -> bytes:
    p = tmp_path / "sample.pdf"
    c = canvas.Canvas(str(p), pagesize=letter)
    c.setFont("Helvetica-Bold", 16)
    c.drawString(72, 740, "Attention Mechanism")
    c.setFont("Helvetica", 11)
    c.drawString(72, 705, "Scaled dot-product attention computes Attention(Q,K,V) = softmax(QK^T / sqrt(d_k)) V.")
    c.save()
    return p.read_bytes()


def test_api_health_voices_courses_and_pdf_viewer(tmp_path: Path) -> None:
    client = TestClient(app)

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    health_data = r_health.json()
    assert health_data["status"] == "ok"
    assert health_data.get("audio_llm_model")
    assert health_data.get("audio_llm_configured") is True
    assert not any("whis" in k.lower() for k in health_data)

    r_voices = client.get("/api/voices")
    assert r_voices.status_code == 200
    voices = r_voices.json()
    assert set(voices.keys()) == {"en", "fr", "ar"}

    # Create course
    r_create = client.post(
        "/api/courses",
        json={"title": "Transformers 101", "description": "Attention & Self-Attention"},
    )
    assert r_create.status_code == 200
    course_id = r_create.json()["course_id"]

    # Upload real PDF
    pdf_bytes = _make_pdf_bytes(tmp_path)
    r_up = client.post(
        f"/api/courses/{course_id}/upload",
        files=[("files", ("attention.pdf", pdf_bytes, "application/pdf"))],
        data={"extract_immediately": "true"},
    )
    assert r_up.status_code == 200
    sources = r_up.json()
    assert len(sources) == 1
    source_id = sources[0]["source_id"]
    assert sources[0]["extracted_unit_count"] >= 1

    # Add raw student note
    r_note = client.post(
        f"/api/courses/{course_id}/notes",
        data={
            "title": "My Notes",
            "content": "Scaled dot-product attention divides by sqrt(d_k) to prevent vanishing softmax gradients.",
            "extract_immediately": "true",
        },
    )
    assert r_note.status_code == 200

    # Render exact cited PDF page for Source Drawer
    r_page = client.get(f"/api/courses/sources/{source_id}/pdf-page?page=1")
    assert r_page.status_code == 200
    assert r_page.headers["content-type"] == "image/png"
    assert len(r_page.content) > 500

    # Evaluation dashboard endpoint
    r_dash = client.get("/api/evaluation/dashboard")
    assert r_dash.status_code == 200
    assert "summary" in r_dash.json()

    # Clean up test course
    r_del = client.delete(f"/api/courses/{course_id}")
    assert r_del.status_code == 200
