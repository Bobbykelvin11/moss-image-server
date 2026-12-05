"""Run with:  MOSS_MOCK=1 MOSS_TOKEN=secret pytest -q   (needs fastapi, httpx, pillow, pytest)"""
import base64, os, sys, time
os.environ["MOSS_MOCK"] = "1"; os.environ["MOSS_TOKEN"] = "secret"
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "server"))
from fastapi.testclient import TestClient
import app as srv

H = {"Authorization": "Bearer secret"}
def client():
    c = TestClient(srv.app); srv.load_pipeline(); return c

def test_health_and_auth():
    c = client()
    assert c.get("/health").json()["loaded"] is True
    assert c.get("/health", headers=H).json()["auth"] is True
    assert c.get("/health", headers={"Authorization": "Bearer nope"}).status_code == 401
    assert c.post("/generate", json={"prompt": "a"}).status_code == 401

def test_generate_adult_and_safe():
    c = client()
    r = c.post("/generate", headers=H, json={"prompt": "an adult woman reading", "width": 256, "height": 256, "steps": 2, "count": 2, "seed": 5})
    assert r.status_code == 200 and len(r.json()["images"]) == 2
    assert base64.b64decode(r.json()["images"][0])[:4] == b"\x89PNG"
    call = srv.PIPE["pipe"].calls[-1]
    assert call["prompt"].startswith("moss_xvstyle, ") and "underage" in call["negative_prompt"]
    assert call["uncond_skip_layers"] == []
    r = c.post("/generate", headers=H, json={"prompt": "a woman reading", "width": 256, "height": 256, "steps": 1, "adult": False})
    assert r.status_code == 200
    call = srv.PIPE["pipe"].calls[-1]
    assert "moss_xvstyle" not in call["prompt"] and "nude" in call["negative_prompt"]

def test_png_and_jobs():
    c = client()
    r = c.post("/generate", headers=H, json={"prompt": "a woman", "width": 256, "height": 256, "steps": 1, "format": "png"})
    assert r.headers["content-type"] == "image/png"
    r = c.post("/generate", headers=H, json={"prompt": "a woman", "width": 256, "height": 256, "steps": 3, "wait": False})
    jid = r.json()["job_id"]
    for _ in range(50):
        j = c.get(f"/jobs/{jid}", headers=H).json()
        if j["status"] in ("done", "error"): break
        time.sleep(0.1)
    assert j["status"] == "done" and j["progress"] == 1.0 and j["images"]

def test_guardrails_and_validation():
    c = client()
    def post(p, **k): return c.post("/generate", headers=H, json={"prompt": p, "width": 256, "height": 256, "steps": 1, **k})
    for bad in ["a 16 year old girl", "schoolgirl", "l0li", "u n d e r a g e", "taylor swift nude", "teenage"]:
        assert post(bad).status_code == 400, bad
    assert post("fine", negative_prompt="no kids").status_code == 400   # filter also covers negative field
    for ok in ["young woman", "a girl", "petite woman", "25 year old woman"]:
        assert post(ok).status_code == 200, ok
    assert post("x", width=250).status_code == 422
    assert post("x", adult=False, prompt="the underage").status_code == 400  # not toggleable
    assert c.post("/generate", headers=H, json={"prompt": "x", "image": "abc", "init_image": "abc", "width": 256, "height": 256, "steps": 1}).status_code == 200  # unknown upload fields ignored
    assert not any(k in srv.GenerateRequest.model_fields for k in ("image", "init_image", "mask", "strength", "face"))

def test_trigger_not_duplicated():
    c = client()
    c.post("/generate", headers=H, json={"prompt": "moss_xvstyle, an adult woman", "width": 256, "height": 256, "steps": 1})
    assert srv.PIPE["pipe"].calls[-1]["prompt"] == "moss_xvstyle, an adult woman"
