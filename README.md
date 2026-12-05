# Moss Image Server

A small server that runs **OpenMOSS-Team/MOSS-Image-SFT** with the **axiomofmind/Moss-image-nsfw-uncensored-lora** adapter (Apache-2.0, trigger word `moss_xvstyle`) on a GPU you rent or borrow, and lets the **Moss Studio** iPhone app use it. For adults (18+) only.

The model is 5.08B parameters (≈27 GB of files: transformer 10 GB + text encoder 17 GB). It **cannot run on an iPhone**, so the phone app talks to this server.

## What GPU do I need? (honest answers)

| GPU | Works? | Notes |
|---|---|---|
| 24 GB (RTX 3090 / 4090, L4) | Yes - **recommended** | Uses CPU offload: text encoder and image model take turns on the GPU. Needs ≥ 32 GB system RAM and 60 GB disk. |
| 32 GB+ (RTX 5090, A100, A6000) | Yes, fastest | Everything stays on the GPU (≥ 38 GB) or offload (32 GB). |
| 16 GB (T4, P100) | Barely | Low-memory mode (4-bit text encoder + offload). T4 has no fast bf16 so it is **slow (many minutes per image)**; use 768×768. Not tested. |
| Free Colab T4 | Probably not | Only 12 GB system RAM; loading 27 GB will crash. |

**Real generation has not been tested by the author** (no GPU was available). The server logic is tested with a fake model.

## Easiest free try: Kaggle (about 30 free GPU hours/week)
1. On your phone open Kaggle, make an account, verify your phone number (needed for Internet + GPU).
2. Upload `MossImage_Kaggle.ipynb` (Create > New Notebook > File > Import Notebook).
3. Session options: **Accelerator = GPU T4 x2**, **Internet = ON**.
4. Run all. Wait 10-20 min for the first download. A box appears with **Server URL** and **Token**.
5. In Moss Studio > Server tab paste the URL and token (or paste the "one-tap code" `URL|TOKEN` into the URL box) > **Test connection**.
6. **When done: Stop session** (top-right menu). Time only counts while it runs.

## Best value: rent a 3090 / 4090 on Vast.ai (≈ $0.15-0.50 per hour)
1. On vast.ai add a few dollars of credit (cards work; $5 is plenty to start).
2. Search GPUs: **RTX 3090 or 4090**, **disk ≥ 80 GB**, **RAM ≥ 32 GB**, template **PyTorch (CUDA 12)**. Pick a cheap, reliable (>97%) host with fast internet.
3. Rent it, open **Jupyter terminal** (or SSH) and paste one line:
   ```
   curl -sL https://raw.githubusercontent.com/Bobbykelvin11/moss-image-server/main/run_vast.sh | bash
   ```
4. Wait for the box with **Server URL** and **Token** (first download of 27 GB takes ~5-15 min).
5. Paste both in Moss Studio and press **Test connection**.
6. **STOP BILLING:** in Vast.ai > Instances press **Stop** (small storage fee continues) or **Destroy** (billing fully stops; the model must be re-downloaded next time). Closing the browser does *not* stop it.

RunPod works the same: pick a 24 GB pod with the PyTorch template, open the web terminal, paste the line above, **Stop/Terminate the pod when done**.

## Google Colab
Open `MossImage_Colab.ipynb`, set Runtime = GPU, run the cells. Needs Colab Pro hardware (see table).

## Settings
Environment variables (optional): `MOSS_TOKEN` (your own password; otherwise random each start), `MOSS_MODE` (`auto`, `full`, `offload`, `lowvram`), `HF_TOKEN`, `MOSS_MAX_PIXELS`.

Quick tunnels from Cloudflare are free, need no account, and get a **new URL every start**. They time out requests after ~100 s, so the app uses the job API (`wait:false` + polling).

## API
All endpoints except a bare `/health` need `Authorization: Bearer <token>`.

- `GET /health` → `{ok, loaded, loading, error, mode, gpu, vram_gb}` (`auth:true` when a valid token is sent, 401 if wrong).
- `POST /generate` JSON: `prompt`, `negative_prompt`, `steps` (default 30), `guidance` (3.0), `width`, `height` (multiples of 16), `seed`, `lora_scale` (0.8), `count` (1-4), `adult` (default true), `wait` (true), `format` (`base64` | `png`).
  - `wait:true` returns `{images:[base64 PNG], seed, seconds}` (or a PNG for `format:"png"`).
  - `wait:false` returns `{job_id}`; poll `GET /jobs/{id}` → `{status: queued|running|done|error, progress, images, error}`.

**Adult content switch (`adult`)**: `true` = fully explicit, trigger word added, LoRA at your strength, no extra filtering and no safety checker. `false` = safe mode: SFW negatives are added and the LoRA scale is forced to 0.

## Permanent guardrails (cannot be turned off)
Kept deliberately narrow so normal adult prompts work:
- Prompts (and negative prompts) that mention a minor or an age under 18 are rejected: e.g. child, kid, teen, schoolgirl, loli, underage, "16 year old", "age 15", "young-looking", "little girl". Handles spacing, leetspeak and repeated letters. "young woman", "girl" alone, "petite" are allowed.
- An adults-only negative prompt is always added.
- No image upload, img2img, inpainting or face features exist in the API.
- Prompts naming a real public figure from a basic list (or asking for a "celebrity"/"deepfake") are rejected.
Using the model to depict minors or real people is not allowed.

## Tests
`pip install fastapi httpx pillow pytest` then `pytest -q tests` (uses a mock pipeline, no GPU).
