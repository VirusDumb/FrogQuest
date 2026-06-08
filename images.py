"""FLUX.2 [klein] 4B image pipeline (diffusers, ZeroGPU).

One model, one `image=` parameter does both jobs:
  - initial generation: image=[user_photo]  (a LIST -> multi-reference; puts the user in the scene)
  - edit (next pass):    image=base_image    (a single image -> instruction-guided edit)

Shared art_style + a fixed per-adventure seed give every quest a cohesive look. Always EDIT
the initial image for success/failure states (consistency) - never text-to-image from scratch.

Pipeline loaded at module level; CUDA emulation makes that safe outside @spaces.GPU. The
actual .to("cuda") + inference happen inside the GPU-decorated functions.
"""
from __future__ import annotations

import base64
import io

import spaces
import torch
from diffusers import Flux2KleinPipeline
from PIL import Image

MODEL_ID = "black-forest-labs/FLUX.2-klein-4B"
# TODO(verify at build): klein's recommended fast step count. Default schema is 50; klein is
# distilled for low latency, so this is intentionally lower. Tune against the model card.
STEPS = 8
GUIDANCE = 4.0
MAX_SIDE = 768  # cap generated resolution for ZeroGPU speed

_pipe = None


def _get_pipe():
    global _pipe
    if _pipe is None:
        _pipe = Flux2KleinPipeline.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16)
    return _pipe


def _gen(prompt: str, image, seed: int) -> Image.Image:
    pipe = _get_pipe()
    pipe.to("cuda")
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


@spaces.GPU(duration=120)
def initial_image(user_photo: Image.Image, art_style: str, scene_prompt: str, seed: int) -> Image.Image:
    """Generate the quest's initial scene with the user as the hero (photo as reference)."""
    prompt = (
        f"{art_style}. {scene_prompt}. "
        "The hero is the person shown in the reference image, in this style and scene."
    )
    return _gen(prompt, image=[user_photo], seed=seed)


@spaces.GPU(duration=120)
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


def pil_to_data_url(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"
