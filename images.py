"""FLUX.2 [klein] 4B image pipeline (diffusers, ZeroGPU).

One model, one `image=` parameter does both jobs:
  - initial generation: image=[user_photo]  (a LIST -> multi-reference; puts the user in the scene)
  - edit (next pass):    image=base_image    (a single image -> instruction-guided edit)

Shared art_style + a fixed per-adventure seed give every quest a cohesive look. Always EDIT
the initial image for success/failure states (consistency) - never text-to-image from scratch.

Loading happens at MODULE LEVEL (startup), incl. `.to("cuda")`. Outside @spaces.GPU, ZeroGPU
runs a CUDA-emulation mode, so the placement is recorded now and realized on the real GPU when
it attaches per call. This keeps the ~13GB load OFF the metered GPU clock (the @spaces.GPU call
only pays for inference) and is the pattern HF recommends — lazy-loading inside the call is
"significantly less efficient" (and made every generation slow).
"""
from __future__ import annotations

import base64
import io
import os

import spaces
import torch
from diffusers import Flux2KleinPipeline
from PIL import Image

MODEL_ID = "black-forest-labs/FLUX.2-klein-4B"  # verified: ungated, Apache 2.0
# Quality config:
#   - precision: bf16 on GPUs that support it (ZeroGPU/Blackwell = klein's NATIVE dtype, best
#     quality). On a Turing GPU like T4 (no bf16) we fall back to fp16 — see _get_pipe.
#   - steps: 4 is the model card's recommended value because klein is DISTILLED; raising it
#     does not improve a distilled model (and can hurt).
#   - there is no "context length" for a diffusion model.
#   - resolution is the only real speed/quality knob; 768 keeps generation fast.
STEPS = 4
GUIDANCE = 4.0
# Generated-scene resolution — the one real speed knob (time scales ~with pixel count).
# 384 is ~25% the work of 768 (≈4x faster) and matches the UI's ~380px display, so nothing
# visible is lost. Must stay a multiple of 16 (FLUX requirement) — that's why 384, not 380.
MAX_SIDE = 384
LOW_VRAM_GB = 24  # at/below this (e.g. T4 16GB) use fp16 + CPU offload so ~13GB of weights fit

# Best-effort: pre-fetch the weights at startup so the first @spaces.GPU call doesn't pay the
# multi-GB download out of its (metered, on ZeroGPU) duration. No-op offline / on fresh checkout.
try:
    from huggingface_hub import snapshot_download
    snapshot_download(MODEL_ID)
except Exception:
    pass

_pipe = None
_offloaded = False  # True when we used CPU offload (small GPU) instead of a full .to("cuda")


def _get_pipe():
    """Construct the pipeline lazily INSIDE the GPU call so we can read the REAL device's caps
    and adapt — this is what lets ONE codebase run on both ZeroGPU (Blackwell, 48GB, native
    bf16) and a small standard GPU like T4 (Turing, 16GB, fp16 + CPU offload). Just flip the
    hardware in the Space settings; no code change needed."""
    global _pipe, _offloaded
    if _pipe is None:
        bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        dtype = torch.bfloat16 if bf16 else torch.float16  # T4 (Turing) has no bf16
        _pipe = Flux2KleinPipeline.from_pretrained(MODEL_ID, torch_dtype=dtype)
        vram_gb = (torch.cuda.get_device_properties(0).total_memory / 1e9
                   if torch.cuda.is_available() else 0)
        if 0 < vram_gb < LOW_VRAM_GB:
            # Small GPU: stream modules GPU<-CPU per step so the weights fit in ~16GB VRAM.
            _pipe.enable_model_cpu_offload()
            _offloaded = True
    return _pipe


def _gpu_duration(*args, **kwargs) -> int:
    """Dynamic ZeroGPU reservation: the warm path (pipeline already loaded) only needs ~30s, but
    the FIRST call also loads ~13GB of weights into memory, so give it more headroom to avoid a
    cold-start timeout. ZeroGPU calls this with the decorated function's args (ignored here)."""
    return 30 if _pipe is not None else 90


def _gen(prompt: str, image, seed: int) -> Image.Image:
    pipe = _get_pipe()
    if not _offloaded:
        pipe.to("cuda")  # full-residency path (big GPU); offload manages its own device moves
    generator = torch.Generator("cuda").manual_seed(int(seed))
    result = pipe(
        prompt=prompt,
        image=image,
        generator=generator,
        num_inference_steps=STEPS,
        guidance_scale=GUIDANCE,
        height=MAX_SIDE,
        width=MAX_SIDE,
    )
    return result.images[0]


@spaces.GPU(duration=_gpu_duration)
def initial_image(user_photo: Image.Image, art_style: str, scene_prompt: str, seed: int) -> Image.Image:
    """Generate the quest's initial scene with the user as the hero (photo as reference)."""
    prompt = (
        f"{art_style}. {scene_prompt}. "
        "The hero is the person shown in the reference image, in this style and scene."
    )
    return _gen(prompt, image=[user_photo], seed=seed)


@spaces.GPU(duration=_gpu_duration)
def edit_image(base_image: Image.Image, edit_instruction: str, art_style: str, seed: int) -> Image.Image:
    """NEXT PASS (priority 5): edit the existing image into a success/failure state."""
    prompt = f"{art_style}. {edit_instruction}"
    return _gen(prompt, image=base_image, seed=seed)


# --- base64 <-> PIL helpers (photo arrives transiently as a data URL; nothing is persisted) ---

def b64_to_pil(data_url_or_b64: str) -> Image.Image:
    s = data_url_or_b64
    if "," in s and s.strip().startswith("data:"):
        s = s.split(",", 1)[1]
    raw = base64.b64decode(s)
    return Image.open(io.BytesIO(raw)).convert("RGB")


def pil_to_data_url(img: Image.Image, fmt: str = "JPEG", quality: int = 82) -> str:
    """Encode a PIL image as a data URL. Defaults to JPEG (~80-200KB for a 768px scene) so the
    quest-image cache fits in localStorage; pass fmt="PNG" for lossless when size doesn't matter.
    """
    fmt = (fmt or "JPEG").upper()
    if fmt in ("JPG", "JPEG"):
        fmt = "JPEG"
        img = img.convert("RGB")  # JPEG has no alpha channel
        save_kwargs = {"quality": quality}
        mime = "jpeg"
    else:
        save_kwargs = {}
        mime = fmt.lower()
    buf = io.BytesIO()
    img.save(buf, format=fmt, **save_kwargs)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/{mime};base64,{b64}"
