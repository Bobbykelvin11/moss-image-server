"""Moss Studio image server: FastAPI around MOSS-Image-SFT + the moss_xvstyle LoRA.

Run via start.py (also opens a free Cloudflare tunnel) or:
    MOSS_TOKEN=secret uvicorn app:app --host 0.0.0.0 --port 8000
Set MOSS_MOCK=1 to use a fake pipeline (for testing the code paths without a GPU).
"""
import base64
import hmac
import io
import json
import os
import random
import threading
import time
import uuid
from collections import OrderedDict
from typing import Optional

from fastapi import Depends, FastAPI, Header, HTTPException, Response
from pydantic import BaseModel, Field

from guardrails import ADULT_NEGATIVE, QUALITY_NEGATIVE, SAFE_NEGATIVE, check_prompt

BASE_MODEL = os.environ.get("MOSS_BASE", "OpenMOSS-Team/MOSS-Image-SFT")
LORA_REPO = os.environ.get("MOSS_LORA", "axiomofmind/Moss-image-nsfw-uncensored-lora")
TRIGGER = "moss_xvstyle"
TOKEN = os.environ.get("MOSS_TOKEN", "")
MOCK = os.environ.get("MOSS_MOCK") == "1"
MODE = os.environ.get("MOSS_MODE", "auto")  # auto | full | offload | lowvram
MAX_PIXELS = int(os.environ.get("MOSS_MAX_PIXELS", str(2048 * 2048)))

app = FastAPI(title="Moss Studio server", version="1.0.0")
STATE = {"loaded": False, "loading": True, "error": None, "mode": None, "gpu": None, "vram_gb": None}
PIPE = {"pipe": None, "lora_layers": [], "steps_done": 0}
GEN_LOCK = threading.Lock()
JOBS: "OrderedDict[str, dict]" = OrderedDict()
JOBS_LOCK = threading.Lock()


# --------------------------------------------------------------------- auth
def require_token(authorization: Optional[str] = Header(None), x_api_key: Optional[str] = Header(None)):
    if not TOKEN:
        raise HTTPException(500, "Server started without MOSS_TOKEN")
    given = x_api_key or ""
    if authorization and authorization.lower().startswith("bearer "):
        given = authorization[7:].strip()
    if not hmac.compare_digest(given.encode(), TOKEN.encode()):
        raise HTTPException(401, "Wrong or missing token")


# ------------------------------------------------------------------ request
class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=6000)
    negative_prompt: str = Field("", max_length=3000)
    steps: int = Field(30, ge=1, le=100)
    guidance: float = Field(3.0, ge=0.0, le=15.0)
    width: int = Field(1024, ge=256, le=2048)
    height: int = Field(1024, ge=256, le=2048)
    seed: Optional[int] = Field(None, ge=0, le=2**32 - 1)
    lora_scale: float = Field(0.8, ge=0.0, le=1.5)
    count: int = Field(1, ge=1, le=4)
    adult: bool = True          # False = safe mode: SFW negatives, LoRA scale 0
    wait: bool = True           # False = return a job id; poll GET /jobs/{id} (avoids tunnel timeouts)
    format: str = Field("base64", pattern="^(base64|png)$")


def build_job_params(req: GenerateRequest):
    """Validate + build the final prompt/negative/scale. Raises HTTPException 400/422."""
    ok, msg = check_prompt(req.prompt, req.negative_prompt)   # permanent, not toggleable
    if not ok:
        raise HTTPException(400, msg)
    if req.width % 16 or req.height % 16:
        raise HTTPException(422, "width and height must be multiples of 16")
    if req.width * req.height > MAX_PIXELS:
        raise HTTPException(422, f"image too large (max {MAX_PIXELS} pixels)")
    user_prompt = req.prompt.replace(TRIGGER, " ").strip(" ,\n\t") or req.prompt.strip()
    if req.adult:
        prompt = f"{TRIGGER}, {user_prompt}"
        negative = ", ".join(x for x in (ADULT_NEGATIVE, QUALITY_NEGATIVE, req.negative_prompt.strip()) if x)
        scale = req.lora_scale
    else:
        prompt = user_prompt
        negative = ", ".join(x for x in (SAFE_NEGATIVE, ADULT_NEGATIVE, QUALITY_NEGATIVE,
                                         req.negative_prompt.strip()) if x)
        scale = 0.0
    seed = req.seed if req.seed is not None else random.randint(0, 2**32 - 1)
    return dict(prompt=prompt, negative=negative, scale=scale, seed=seed, steps=req.steps,
                guidance=req.guidance, width=req.width, height=req.height, count=req.count,
                adult=req.adult)


# ---------------------------------------------------------------- the model
class _MockPipe:
    """Stand-in so every code path can be exercised without a 27 GB model."""
    class _Sched:
        def step(self, *a, **k):
            PIPE["steps_done"] += 1

    def __init__(self):
        self.scheduler = self._Sched()
        self.calls = []

    def __call__(self, prompt, **kw):
        from PIL import Image
        self.calls.append(dict(prompt=prompt, **kw))
        for _ in range(kw["num_inference_steps"] * kw.get("num_images_per_prompt", 1)):
            self.scheduler.step()
        img = Image.new("RGB", (kw["width"], kw["height"]), (30, 30, 60))
        n = kw.get("num_images_per_prompt", 1)

        class Out:
            images = [img.copy() for _ in range(n)]
        return Out()


def load_pipeline():
    try:
        if MOCK:
            PIPE["pipe"] = _MockPipe()
            STATE.update(loaded=True, mode="mock", gpu="mock", vram_gb=0)
            return
        import torch
        from diffusers import DiffusionPipeline
        from huggingface_hub import hf_hub_download
        from peft import LoraConfig, inject_adapter_in_model, set_peft_model_state_dict
        from peft.tuners.lora.layer import LoraLayer
        from safetensors.torch import load_file

        if not torch.cuda.is_available():
            raise RuntimeError("No CUDA GPU found. Pick a GPU runtime/instance.")
        props = torch.cuda.get_device_properties(0)
        vram = props.total_memory / 1024**3
        mode = MODE
        if mode == "auto":
            mode = "full" if vram >= 38 else "offload" if vram >= 20 else "lowvram"
        STATE.update(gpu=props.name, vram_gb=round(vram, 1), mode=mode)
        print(f"[moss] GPU {props.name} {vram:.1f} GB -> memory mode '{mode}'", flush=True)

        kwargs = dict(custom_pipeline="pipeline_moss_image", trust_remote_code=True,
                      torch_dtype={"default": torch.bfloat16, "vae": torch.float32})
        if mode == "lowvram":      # 4-bit text encoder (16.8 GB -> ~5 GB) for <=16 GB cards
            try:
                from diffusers import PipelineQuantizationConfig
                kwargs["quantization_config"] = PipelineQuantizationConfig(
                    quant_backend="bitsandbytes_4bit",
                    quant_kwargs={"load_in_4bit": True, "bnb_4bit_quant_type": "nf4",
                                  "bnb_4bit_compute_dtype": torch.bfloat16},
                    components_to_quantize=["text_encoder"])
            except Exception as exc:                       # noqa: BLE001
                print(f"[moss] 4-bit text encoder unavailable ({exc}); continuing without", flush=True)
        pipe = DiffusionPipeline.from_pretrained(BASE_MODEL, **kwargs)
        pipe.scheduler = type(pipe.scheduler).from_config(pipe.scheduler.config)

        # --- LoRA exactly as in the model card (PEFT inject) ---
        cfg = json.load(open(hf_hub_download(LORA_REPO, "adapter_config.json"), encoding="utf-8"))
        weights = hf_hub_download(LORA_REPO, "pytorch_lora_weights.safetensors")
        inject_adapter_in_model(LoraConfig(r=cfg["r"], lora_alpha=cfg["lora_alpha"],
                                           target_modules=cfg["target_modules"]), pipe.transformer)
        state = {k.removeprefix("transformer."): v for k, v in load_file(weights, device="cpu").items()}
        _, unexpected = set_peft_model_state_dict(pipe.transformer, state)
        if unexpected:
            raise RuntimeError(f"Unexpected LoRA tensors: {unexpected[:5]}")
        pipe.transformer.to(torch.bfloat16)
        PIPE["lora_layers"] = [m for m in pipe.transformer.modules() if isinstance(m, LoraLayer)]

        if mode == "full":
            pipe.to("cuda")
        else:
            try:
                pipe.enable_model_cpu_offload()
            except Exception as exc:                       # noqa: BLE001
                print(f"[moss] model offload failed ({exc}); using sequential offload", flush=True)
                pipe.enable_sequential_cpu_offload()
        # count denoising steps for progress reporting
        orig_step = pipe.scheduler.step

        def counting_step(*a, **k):
            PIPE["steps_done"] += 1
            return orig_step(*a, **k)
        pipe.scheduler.step = counting_step
        PIPE["pipe"] = pipe
        STATE["loaded"] = True
        print("[moss] model ready", flush=True)
    except Exception as exc:                               # noqa: BLE001
        STATE["error"] = f"{type(exc).__name__}: {exc}"
        print("[moss] LOAD FAILED:", STATE["error"], flush=True)
    finally:
        STATE["loading"] = False


@app.on_event("startup")
def _startup():
    threading.Thread(target=load_pipeline, daemon=True).start()


def run_generation(p: dict, job: Optional[dict] = None):
    pipe = PIPE["pipe"]
    if pipe is None:
        raise HTTPException(503, STATE["error"] or "Model is still loading, try again in a minute")
    torch = None if MOCK else __import__("torch")
    with GEN_LOCK:
        for layer in PIPE["lora_layers"]:
            layer.set_scale("default", p["scale"])
        PIPE["steps_done"] = 0
        total = p["steps"] * p["count"]
        if job is not None:
            job["_total"] = total
        gen = None if MOCK else torch.Generator("cpu")
        kw = dict(height=p["height"], width=p["width"], num_inference_steps=p["steps"],
                  guidance_scale=p["guidance"], negative_prompt=p["negative"],
                  num_images_per_prompt=p["count"],
                  uncond_skip_layers=[])   # skip-layer guidance would ignore the negative prompt
        if gen is not None:
            kw["generator"] = gen.manual_seed(p["seed"])
        t0 = time.time()
        out = pipe(p["prompt"], **kw)
        images = []
        for img in out.images:
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            images.append(buf.getvalue())
        if not MOCK:
            torch.cuda.empty_cache()
        return images, round(time.time() - t0, 1)


def _worker(job_id: str, params: dict):
    job = JOBS[job_id]
    job["status"] = "running"
    try:
        images, secs = run_generation(params, job)
        job.update(status="done", images=[base64.b64encode(i).decode() for i in images],
                   seed=params["seed"], seconds=secs)
    except HTTPException as exc:
        job.update(status="error", error=str(exc.detail))
    except Exception as exc:                               # noqa: BLE001
        job.update(status="error", error=f"{type(exc).__name__}: {exc}")


# ---------------------------------------------------------------- endpoints
@app.get("/health")
def health(authorization: Optional[str] = Header(None), x_api_key: Optional[str] = Header(None)):
    """Public: basic status. If a token is sent it is verified (401 when wrong)."""
    body = {"ok": True, "loaded": STATE["loaded"], "loading": STATE["loading"],
            "error": STATE["error"], "mode": STATE["mode"], "gpu": STATE["gpu"],
            "vram_gb": STATE["vram_gb"], "version": "1.0.0"}
    if authorization or x_api_key:
        require_token(authorization, x_api_key)
        body["auth"] = True
    return body


@app.post("/generate", dependencies=[Depends(require_token)])
def generate(req: GenerateRequest):
    params = build_job_params(req)
    if not req.wait:
        job_id = uuid.uuid4().hex[:16]
        with JOBS_LOCK:
            JOBS[job_id] = {"status": "queued", "created": time.time(), "_total": params["steps"] * params["count"]}
            while len(JOBS) > 40:
                JOBS.popitem(last=False)
        threading.Thread(target=_worker, args=(job_id, params), daemon=True).start()
        return {"job_id": job_id, "status": "queued"}
    images, secs = run_generation(params)
    if req.format == "png":
        return Response(content=images[0], media_type="image/png",
                        headers={"X-Seed": str(params["seed"]), "X-Seconds": str(secs)})
    return {"images": [base64.b64encode(i).decode() for i in images], "seed": params["seed"], "seconds": secs}


@app.get("/jobs/{job_id}", dependencies=[Depends(require_token)])
def job_status(job_id: str):
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(404, "Unknown job (the server may have restarted)")
    total = max(1, job.get("_total", 1))
    out = {k: v for k, v in job.items() if not k.startswith("_")}
    out["progress"] = 1.0 if job["status"] == "done" else min(0.99, PIPE["steps_done"] / total) if job["status"] == "running" else 0.0
    return out
