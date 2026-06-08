"""Nemotron Nano 4B (text-only) -> raw quest JSON, run via llama.cpp on ZeroGPU.

Recipe (CLAUDE.md + ZeroGPU/llama.cpp reference): set HF_HUB_ENABLE_HF_TRANSFER before
importing huggingface_hub, download the GGUF at module level, but construct the Llama
object INSIDE the @spaces.GPU function (first call ~60-90s, then disk-cached & fast).

The LLM's job is ONLY to write JSON to the contract in schema.py. Output is constrained
with a JSON-schema response_format and then validated/clamped by the caller.
"""
from __future__ import annotations

import json
import os

os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")  # MUST precede huggingface_hub import

import spaces  # noqa: E402
from huggingface_hub import hf_hub_download  # noqa: E402

from schema import RESPONSE_SCHEMA  # noqa: E402

# TODO(verify at build): confirm exact GGUF repo/filename on HF. Llama-3.1-Nemotron is
# Llama-architecture -> keeps Llama Champion eligibility. Q4_K_M is the recommended quant.
GGUF_REPO = "unsloth/Llama-3.1-Nemotron-Nano-4B-v1.1-GGUF"
GGUF_FILE = "Llama-3.1-Nemotron-Nano-4B-v1.1-Q4_K_M.gguf"

N_CTX = 8192

SYSTEM_PROMPT = """You are FrogQuest's quest designer. Convert the user's real to-do list into a themed text-adventure quest log and OUTPUT JSON ONLY - no prose, no markdown, no code.

Apply the "Eat That Frog" method:
- The FROG = the single most important/hardest task. Mark exactly ONE quest is_frog:true and order it FIRST.
- Break each big/multi-step goal into an ordered chain of smaller quests sharing one goal_group label; keep simple to-dos as standalone quests.
- Add 1-3 bonus self-care quests (type:"bonus") such as meditate 5 min, exercise 20 min, digital detox 1 hr. They are OPTIONAL and ENCOURAGING - never guilt-inducing.

For EVERY quest write vivid {theme}-themed, 8-bit pixel-art image instructions where the USER is the hero:
- initial_image_prompt: the hero facing the challenge (scene only - the renderer adds the user's face from a photo; do NOT describe their face).
- success_edit: a SHORT edit instruction turning the initial scene victorious (same hero, same scene).
- failure_edit: a SHORT, FORGIVING edit instruction - the hero retreats to fight another day. Never shaming.

Set adventure.art_style to one shared "8-bit / 16-bit pixel-art, {theme} palette" string applied to every image, and adventure.seed to a single integer for the whole adventure. xp 10-100 by effort. All status:"active", image_state:"initial". Echo the user's real wording in each quest.task.
/no_think"""

_llm = None


def _get_llm():
    """Lazily construct the Llama model on the GPU (must run inside @spaces.GPU)."""
    global _llm
    if _llm is None:
        from llama_cpp import Llama

        model_path = hf_hub_download(repo_id=GGUF_REPO, filename=GGUF_FILE)
        _llm = Llama(
            model_path=model_path,
            n_gpu_layers=-1,   # offload all layers to GPU
            n_ctx=N_CTX,
            verbose=False,
        )
    return _llm


@spaces.GPU(duration=120)
def generate_quests_raw(todos: str, theme: str) -> dict:
    """Return the model's raw JSON object (UNVALIDATED - caller must validate_and_clamp)."""
    llm = _get_llm()
    system = SYSTEM_PROMPT.replace("{theme}", theme)
    user = f"Theme: {theme}\nMy to-do list / goals:\n{todos.strip()}"

    out = llm.create_chat_completion(
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        response_format={"type": "json_object", "schema": RESPONSE_SCHEMA},
        temperature=0.0,
        max_tokens=4096,
    )
    content = out["choices"][0]["message"]["content"]
    return _extract_json(content)


def _extract_json(text: str) -> dict:
    """Parse JSON from the model output, tolerating stray prose or code fences."""
    text = (text or "").strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    # Fallback: grab the outermost { ... } span.
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            return json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            pass
    return {}
