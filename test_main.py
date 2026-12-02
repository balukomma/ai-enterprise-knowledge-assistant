from fastapi.testclient import TestClient
from main import app
client = TestClient(app)
def test_health():
    assert client.get("/health").json() == {"status":"ok"}
def test_invalid_pdf():
    assert client.post("/upload",files={"file":("bad.pdf",b"bad")}).status_code == 400
def test_empty_question():
    assert client.post("/ask",json={"doc_id":"x","question":""}).status_code == 422
