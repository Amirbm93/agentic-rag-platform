"""
Smoke tests for the API layer. These mock out the heavy pipeline calls
(CrewAI/LlamaIndex/Ollama) so they run fast without live services -- use the
docker-compose stack for full integration testing.
"""
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health():
    resp = client.get("/api/v1/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


@patch("app.api.routes_chat.run_agentic_rag", return_value="Mocked answer [doc.pdf, p.1]")
@patch("app.api.routes_chat.retrieve", return_value=[])
@patch("app.api.routes_chat.add_message")
@patch("app.api.routes_chat.get_history", return_value=[])
def test_chat_endpoint(mock_history, mock_add, mock_retrieve, mock_run):
    resp = client.post("/api/v1/chat", json={"message": "What does the document say?"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["answer"] == "Mocked answer [doc.pdf, p.1]"
    assert "session_id" in body


@patch("app.api.routes_openai_compat.run_agentic_rag", return_value="Mocked answer")
@patch("app.api.routes_openai_compat.add_message")
@patch("app.api.routes_openai_compat.get_history", return_value=[])
def test_openai_compat_chat_completions(mock_history, mock_add, mock_run):
    resp = client.post(
        "/api/v1/chat/completions",
        json={"model": "agentic-rag", "messages": [{"role": "user", "content": "hello"}]},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["choices"][0]["message"]["content"] == "Mocked answer"


def test_openai_compat_models():
    resp = client.get("/api/v1/models")
    assert resp.status_code == 200
    assert resp.json()["data"][0]["id"] == "agentic-rag"
