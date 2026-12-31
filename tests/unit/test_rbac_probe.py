from types import SimpleNamespace

from fastapi.testclient import TestClient

from src.api.main import app
from src.api.routes import rbac_probe
from src.services.auth_service import create_token


def _headers(role):
    token = create_token(user_id=role, name=role, role=role, department="test")
    return {"Authorization": f"Bearer {token}"}


def test_probe_requires_authentication():
    response = TestClient(app).get("/v1/rbac/probe?doc_type=10k")
    assert response.status_code in (401, 403)


def test_probe_uses_type_and_confidentiality_filters(monkeypatch):
    seen = {}

    class Client:
        def count(self, **kwargs):
            seen.update(kwargs)
            return SimpleNamespace(count=0)

        def close(self):
            pass

    monkeypatch.setattr(rbac_probe, "get_qdrant_client", Client)
    monkeypatch.setattr(rbac_probe, "get_permissions", lambda role: {
        "allowed_doc_types": ["10k"], "allowed_confidentiality": ["public"]
    })
    response = TestClient(app).get("/v1/rbac/probe?doc_type=10q", headers=_headers("analyst"))
    assert response.json() == {"doc_type": "10q", "role": "analyst", "allowed": False, "accessible_chunk_count": 0}
    assert seen["exact"] is True
    conditions = seen["count_filter"].must
    assert [(x.key, x.match.model_dump(exclude_none=True)) for x in conditions] == [
        ("doc_type", {"any": ["10k"]}),
        ("confidentiality", {"any": ["public"]}),
        ("doc_type", {"value": "10q"}),
    ]


def test_probe_admin_filter_and_database_failure(monkeypatch):
    monkeypatch.setattr(rbac_probe, "get_permissions", lambda role: {
        "allowed_doc_types": ["*"], "allowed_confidentiality": ["*"]
    })
    monkeypatch.setattr(rbac_probe, "_count_accessible", lambda *args: 42)
    client = TestClient(app)
    assert client.get("/rbac/probe?doc_type=10q", headers=_headers("admin")).json() == {
        "doc_type": "10q", "role": "admin", "allowed": True, "accessible_chunk_count": 42
    }
    def fail(*args):
        raise RuntimeError("storage unavailable")
    monkeypatch.setattr(rbac_probe, "_count_accessible", fail)
    response = client.get("/rbac/probe?doc_type=10q", headers=_headers("admin"))
    assert response.status_code == 503
    assert "accessible_chunk_count" not in response.json()
    assert client.get("/rbac/probe?doc_type=invoice", headers=_headers("admin")).status_code == 422
