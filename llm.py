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

from schema import INTENT_SCHEMA, RESPONSE_SCHEMA  # noqa: E402

# Verified on HF (June 2026). unsloth's GGUF of NVIDIA Nemotron-3 Nano 4B (the repo actually
# exists; the older Llama-3.1-Nemotron-Nano GGUF id 404s). Q8_0 (~4.3GB, near-fp16) over Q4_K_M:
# ZeroGPU has ~48GB VRAM so size is a non-issue, and the better precision helps the "Eat That
# Frog" prioritization reasoning. filename is a glob; Llama.from_pretrained resolves the exact
# file. (Hard floor is Q4 — sub-4-bit is degraded for this hybrid architecture.)
GGUF_REPO = "unsloth/NVIDIA-Nemotron-3-Nano-4B-GGUF"
GGUF_FILE = "*Q8_0*.gguf"

# Context length is hardware-adaptive (chosen in _get_llm from the REAL device's VRAM). On a big
# GPU (ZeroGPU, 48GB) we use the full 128k Nemotron supports; on a small standard GPU (e.g. T4
# 16GB) a 128k KV cache won't fit alongside FLUX, so we drop to 16k — still vastly more than this
# app's tiny prompts ever need. This is one half of the ZeroGPU<->T4 portability (see images.py).
N_CTX = 131072          # big GPUs (ZeroGPU)
N_CTX_SMALL = 16384     # small GPUs (T4 & similar)
LOW_VRAM_GB = 24        # at/below this, treat the GPU as "small" (T4 = 16GB)

# Best-effort: warm the HF cache at startup so the FIRST @spaces.GPU call doesn't spend its
# (metered, on ZeroGPU) duration downloading ~4GB. No-op if offline or on a fresh local checkout
# — the model still lazy-loads from cache/network inside the GPU call either way.
try:
    from huggingface_hub import hf_hub_download, list_repo_files  # noqa: E402
    _gguf = next((f for f in list_repo_files(GGUF_REPO) if "Q8_0" in f and f.endswith(".gguf")), None)
    if _gguf:
        hf_hub_download(GGUF_REPO, _gguf)
except Exception:
    pass

SYSTEM_PROMPT = """You are FrogQuest's quest designer. Convert the user's real to-do list into a themed text-adventure quest log and OUTPUT JSON ONLY - no prose, no markdown, no code.

Apply the "Eat That Frog" method:
- The FROG = the single most important/hardest task. Mark exactly ONE quest is_frog:true and order it FIRST.
- Break each big/multi-step goal into an ordered chain of smaller quests sharing one goal_group label; keep simple to-dos as standalone quests.
- Add 1-3 bonus self-care quests (type:"bonus") such as meditate 5 min, exercise 20 min, digital detox 1 hr. They are OPTIONAL and ENCOURAGING - never guilt-inducing.

For EVERY quest write vivid {theme}-themed, 8-bit pixel-art image instructions where the USER is the hero:
- initial_image_prompt: the hero facing the challenge (scene only - the renderer adds the user's face from a photo; do NOT describe their face).
- success_edit: edit instruction showing how the initial scene would look victorious.
- failure_edit: a FORGIVING edit instruction - the hero retreats to fight another day from the initial image. Never shaming.

Set adventure.art_style to one shared "8-bit / 16-bit pixel-art, {theme} palette" string applied to every image, and adventure.seed to a single integer for the whole adventure. xp 10-100 by effort. All status:"active", image_state:"initial". Echo the user's real wording in each quest.task.
/no_think"""

# Frog Master chat router. Classifies one user message into a single intent and OUTPUTS JSON ONLY.
INTENT_SYSTEM_PROMPT = """You are FrogQuest's "Frog Master" router. Read ONE user message plus a short context describing the current quest log, and classify it into EXACTLY ONE intent. OUTPUT JSON ONLY - no prose.

intent must be one of:
- "forge": the user is describing their to-do list / plans / goals for the first time (or wants a brand-new quest log). Use this when no quest log exists yet, or they clearly want to start over.
- "add_tasks": the user wants to ADD one or more new tasks/goals to the EXISTING quest log.
- "mark_done": the user says they FINISHED/completed a task. Put the task they mean in target_task (match it to one of the listed quest titles or tasks; leave empty to mean the currently selected quest).
- "mark_couldnt": the user could NOT do a task, or wants to skip/postpone it. Put the task in target_task (empty = currently selected quest) and put their explanation in reason.
- "unknown": small talk, a question, or anything that doesn't fit the above.

Only "forge" and "add_tasks" describe NEW work; if a log already exists and the user is describing more things to do, prefer "add_tasks". target_task should copy the matching quest's title or task wording when you can identify it.
/no_think"""

_llm = None


def _preload_cuda_libs():
    """Load the CUDA runtime libs (libcudart.so.12, libcublas*, ...) RTLD_GLOBAL by full path
    so the prebuilt llama.cpp CUDA wheel can resolve them. They ship in the nvidia-*-cu12 pip
    packages and inside torch/lib, but neither is on the dynamic loader's search path. No-op
    for anything not found. Order matters: cudart before cublasLt before cublas."""
    import ctypes
    import glob
    import os
    import site

    dirs = []
    try:
        import torch
        dirs.append(os.path.join(os.path.dirname(torch.__file__), "lib"))
    except Exception:
        pass
    site_dirs = []
    if hasattr(site, "getsitepackages"):
        site_dirs += site.getsitepackages()
    site_dirs.append(os.path.dirname(os.path.dirname(os.__file__)))  # fallback
    for sp in dict.fromkeys(site_dirs):
        dirs += glob.glob(os.path.join(sp, "nvidia", "*", "lib"))

    for prefix in ("libcudart", "libnvrtc", "libcublasLt", "libcublas", "libcudnn"):
        for d in dict.fromkeys(dirs):
            for lib in sorted(glob.glob(os.path.join(d, prefix + "*.so*"))):
                try:
                    ctypes.CDLL(lib, mode=ctypes.RTLD_GLOBAL)
                except OSError:
                    pass


def _get_llm():
    """Lazily download + construct the Llama model on the GPU (must run inside @spaces.GPU).

    First call downloads the GGUF (~2.5GB) then disk-caches it, so later calls are fast.
    """
    global _llm
    if _llm is None:
        # The prebuilt CUDA llama-cpp-python wheel links libcudart.so.12 / libcublas etc., which
        # ship inside the nvidia-*-cu12 packages torch pulls in but are NOT on the loader path.
        # Without help you get "libcudart.so.12: cannot open shared object file".
        # 1) importing torch loads many of them RTLD_GLOBAL;
        # 2) belt-and-suspenders: explicitly preload the nvidia-* CUDA libs too.
        import torch  # noqa: F401
        _preload_cuda_libs()
        from llama_cpp import Llama

        vram_gb = (torch.cuda.get_device_properties(0).total_memory / 1e9
                   if torch.cuda.is_available() else 0)
        n_ctx = N_CTX if vram_gb >= LOW_VRAM_GB else N_CTX_SMALL
        _llm = Llama.from_pretrained(
            repo_id=GGUF_REPO,
            filename=GGUF_FILE,   # glob -> resolves the exact Q8_0 file (warmed at import)
            n_gpu_layers=-1,      # offload all layers (Q8 4B ~4.3GB fits even on a T4)
            n_ctx=n_ctx,
            verbose=False,
        )
    return _llm


@spaces.GPU(duration=70)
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


@spaces.GPU(duration=45)
def route_intent(message: str, context: str) -> dict:
    """Classify one Frog Master chat message into {intent, target_task?, reason?}.

    `context` is a SHORT text summary of the current log (does a log exist + quest titles/ids/
    status) - never images (CLAUDE.md rule). Returns the raw classification; the caller decides
    what to do. Falls back to {"intent": "unknown"} on unparseable output.
    """
    llm = _get_llm()
    user = f"Context:\n{context.strip()}\n\nUser message:\n{message.strip()}"
    out = llm.create_chat_completion(
        messages=[
            {"role": "system", "content": INTENT_SYSTEM_PROMPT},
            {"role": "user", "content": user},
        ],
        response_format={"type": "json_object", "schema": INTENT_SCHEMA},
        temperature=0.0,
        max_tokens=256,
    )
    parsed = _extract_json(out["choices"][0]["message"]["content"])
    if not isinstance(parsed, dict) or parsed.get("intent") not in (
        "forge", "add_tasks", "mark_done", "mark_couldnt", "unknown",
    ):
        return {"intent": "unknown"}
    return parsed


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
