"""Phase 0 capability probe (THROWAWAY — not part of the app, safe to delete).

Question it answers: how capable is Nemotron Nano 4B at the *narrow* language jobs the
"thin LLM, fat code" plan leaves to it? We do NOT test scheduling/structure here — that's
deterministic Python. We test only:

  1. intent  — classify a user message into the router enum (reuses the app's real prompt/schema)
  2. ask     — turn a long-term goal into 1-3 clarifying questions
  3. plan    — turn a goal + web-research snippets into an ordered milestone list
  4. quest   — turn one milestone into themed quest title + narrative

For each task we report: did it return VALID JSON to the schema, and a light quality heuristic.
Eyeball the printed outputs — the pass-rate is a guardrail, the text quality is the real signal.

Run:
    python probe_nemotron.py            # auto: GPU if available, else CPU (slow, ~4.3GB download)
    FROGQUEST_PROBE_GPU_LAYERS=-1 python probe_nemotron.py   # force all layers on GPU
    FROGQUEST_PROBE_GPU_LAYERS=0  python probe_nemotron.py   # force CPU

Reuses gpu_shared (model id/config, extract_json, CUDA preloader) and schema (INTENT_SCHEMA)
so the probe exercises the same path the app will.
"""
from __future__ import annotations

import importlib.util
import os
import time

# Faster downloads only if hf_transfer is actually installed — setting the flag without the
# package makes huggingface_hub raise on download (common on a fresh local CPU box).
if os.environ.get("HF_HUB_ENABLE_HF_TRANSFER") is None and importlib.util.find_spec("hf_transfer"):
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"

from gpu_shared import (  # noqa: E402
    GGUF_FILE,
    GGUF_REPO,
    INTENT_SYSTEM_PROMPT,
    extract_json,
    preload_cuda_libs,
)
from schema import INTENT_SCHEMA  # noqa: E402


# ----------------------------- model -----------------------------

def _gpu_layers() -> int:
    """All layers on GPU when one is available, else CPU. Override with FROGQUEST_PROBE_GPU_LAYERS."""
    override = os.environ.get("FROGQUEST_PROBE_GPU_LAYERS")
    if override is not None:
        return int(override)
    try:
        import torch
        return -1 if torch.cuda.is_available() else 0
    except Exception:
        return 0


def load_llm():
    layers = _gpu_layers()
    print(f"[probe] loading {GGUF_REPO} ({GGUF_FILE}) with n_gpu_layers={layers} ...")
    try:
        preload_cuda_libs()  # no-op without the CUDA libs (e.g. pure-CPU local run)
    except Exception:
        pass
    from llama_cpp import Llama
    t0 = time.time()
    llm = Llama.from_pretrained(
        repo_id=GGUF_REPO, filename=GGUF_FILE,
        n_gpu_layers=layers, n_ctx=4096, verbose=False,
    )
    print(f"[probe] model ready in {time.time() - t0:.1f}s\n")
    return llm


def ask(llm, system: str, user: str, schema: dict, max_tokens: int = 512):
    """One constrained call. Returns (raw_text, parsed_or_None, seconds)."""
    t0 = time.time()
    try:
        out = llm.create_chat_completion(
            messages=[{"role": "system", "content": system},
                      {"role": "user", "content": user}],
            response_format={"type": "json_object", "schema": schema},
            temperature=0.0, max_tokens=max_tokens,
        )
        raw = out["choices"][0]["message"]["content"]
    except Exception as e:  # generation itself blew up
        return f"<<ERROR: {e}>>", None, time.time() - t0
    parsed = extract_json(raw)
    return raw, (parsed if isinstance(parsed, dict) and parsed else None), time.time() - t0


# ----------------------------- throwaway prompts/schemas for the NEW tasks -----------------------------

ASK_SYS = (
    "You help plan a user's long-term goal. Given the goal, output the 1-3 most important "
    "clarifying questions you must ask before you could plan it (deadline, current level, time "
    "available, constraints). OUTPUT JSON ONLY: {\"questions\": [\"...\"]}. No prose.\n/no_think"
)
ASK_SCHEMA = {
    "type": "object",
    "properties": {"questions": {"type": "array", "items": {"type": "string"}}},
    "required": ["questions"],
}

PLAN_SYS = (
    "You turn a long-term goal plus web-research snippets into an ordered plan. OUTPUT JSON ONLY: "
    "{\"milestones\": [{\"title\": \"\", \"summary\": \"\"}]} with 3-6 milestones in the order "
    "they should be done. Ground them in the snippets. No prose.\n/no_think"
)
PLAN_SCHEMA = {
    "type": "object",
    "properties": {
        "milestones": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"title": {"type": "string"}, "summary": {"type": "string"}},
                "required": ["title", "summary"],
            },
        }
    },
    "required": ["milestones"],
}

QUEST_SYS = (
    "You are a quest writer. Given one real task/milestone and a theme, write a short themed quest "
    "title and a 1-2 sentence narrative where the user is the hero. OUTPUT JSON ONLY: "
    "{\"quest_title\": \"\", \"narrative\": \"\"}. No prose.\n/no_think"
)
QUEST_SCHEMA = {
    "type": "object",
    "properties": {"quest_title": {"type": "string"}, "narrative": {"type": "string"}},
    "required": ["quest_title", "narrative"],
}


# ----------------------------- test batteries -----------------------------
# Each case: (user_input, checker(parsed)->bool, label). The checker is a LIGHT quality heuristic
# on top of "valid JSON"; the printed text is the real signal.

INTENT_CASES = [
    ("Finish the tax report, reply to emails, book the dentist", "forge"),
    ("I finished the tax report", "mark_done"),
    ("Couldn't make it to the gym, too tired", "mark_couldnt"),
    ("Also add: call mom and water the plants", "add_tasks"),
    ("what's the weather like today?", "unknown"),
    ("start over, here are my plans for the week", "forge"),
]

ASK_CASES = [
    "I want to score in the 95th percentile on the GRE",
    "Help me win this hackathon",
    "I want to learn to play guitar",
    "Get fit",
    "Launch my SaaS side project",
]

PLAN_CASES = [
    ("Run a 10k race", [
        "Couch-to-10k programs build from run/walk intervals over 8-10 weeks.",
        "Most plans run 3-4 days/week with one long run that grows weekly.",
        "Rest days and easy pace prevent injury; add a tempo run after week 4.",
    ]),
    ("Learn basic Spanish for travel", [
        "Start with the 500 most common words and survival phrases.",
        "Apps like Anki use spaced repetition for vocab retention.",
        "Practicing speaking early, even badly, accelerates fluency.",
    ]),
]

QUEST_CASES = [
    ("Write the introduction section of the thesis", "fantasy"),
    ("Do 20 minutes of cardio", "cyberpunk"),
    ("Refactor the auth module", "space"),
]


def run_intent(llm):
    print("=== TASK 1: intent classification (real app prompt + schema) ===")
    ok_json = ok_label = 0
    for msg, expected in INTENT_CASES:
        raw, parsed, secs = ask(llm, INTENT_SYSTEM_PROMPT, f"Context:\nNo quest log exists yet.\n\nUser message:\n{msg}",
                                INTENT_SCHEMA, max_tokens=128)
        got = (parsed or {}).get("intent")
        ok_json += parsed is not None
        match = got == expected
        ok_label += match
        print(f"  [{secs:4.1f}s] json={'Y' if parsed else 'N'} got={got!r:16} want={expected!r:14} {'OK' if match else 'MISS'} | {msg[:48]}")
    print(f"  -> valid-JSON {ok_json}/{len(INTENT_CASES)} | correct-intent {ok_label}/{len(INTENT_CASES)}\n")


def run_ask(llm):
    print("=== TASK 2: goal -> 1-3 clarifying questions ===")
    ok_json = ok_quality = 0
    for goal in ASK_CASES:
        raw, parsed, secs = ask(llm, ASK_SYS, f"Goal: {goal}", ASK_SCHEMA, max_tokens=256)
        qs = (parsed or {}).get("questions") if parsed else None
        good = isinstance(qs, list) and 1 <= len(qs) <= 3 and all(isinstance(q, str) and q.strip() for q in qs)
        ok_json += parsed is not None
        ok_quality += good
        preview = " / ".join(qs)[:90] if isinstance(qs, list) else "(none)"
        print(f"  [{secs:4.1f}s] json={'Y' if parsed else 'N'} 1-3q={'Y' if good else 'N'} | {goal[:30]:30} -> {preview}")
    print(f"  -> valid-JSON {ok_json}/{len(ASK_CASES)} | 1-3 good questions {ok_quality}/{len(ASK_CASES)}\n")


def run_plan(llm):
    print("=== TASK 3: goal + snippets -> ordered milestones ===")
    ok_json = ok_quality = 0
    for goal, snippets in PLAN_CASES:
        user = f"Goal: {goal}\n\nResearch snippets:\n" + "\n".join(f"- {s}" for s in snippets)
        raw, parsed, secs = ask(llm, PLAN_SYS, user, PLAN_SCHEMA, max_tokens=640)
        ms = (parsed or {}).get("milestones") if parsed else None
        good = isinstance(ms, list) and 3 <= len(ms) <= 6 and all(
            isinstance(m, dict) and m.get("title") for m in ms)
        ok_json += parsed is not None
        ok_quality += good
        print(f"  [{secs:4.1f}s] json={'Y' if parsed else 'N'} 3-6ms={'Y' if good else 'N'} | {goal}")
        if isinstance(ms, list):
            for m in ms[:6]:
                if isinstance(m, dict):
                    print(f"        - {str(m.get('title'))[:60]}")
    print(f"  -> valid-JSON {ok_json}/{len(PLAN_CASES)} | 3-6 milestones {ok_quality}/{len(PLAN_CASES)}\n")


def run_quest(llm):
    print("=== TASK 4: milestone -> themed quest title + narrative ===")
    ok_json = ok_quality = 0
    for task, theme in QUEST_CASES:
        raw, parsed, secs = ask(llm, QUEST_SYS, f"Theme: {theme}\nTask: {task}", QUEST_SCHEMA, max_tokens=256)
        good = bool(parsed) and bool((parsed or {}).get("quest_title")) and bool((parsed or {}).get("narrative"))
        ok_json += parsed is not None
        ok_quality += good
        title = (parsed or {}).get("quest_title", "")
        narr = (parsed or {}).get("narrative", "")
        print(f"  [{secs:4.1f}s] json={'Y' if parsed else 'N'} | ({theme}) {task[:34]:34} -> {title[:40]}")
        if narr:
            print(f"        {narr[:96]}")
    print(f"  -> valid-JSON {ok_json}/{len(QUEST_CASES)} | usable {ok_quality}/{len(QUEST_CASES)}\n")


def main():
    llm = load_llm()
    run_intent(llm)
    run_ask(llm)
    run_plan(llm)
    run_quest(llm)
    print("[probe] done. Read the outputs: valid-JSON rate is the floor; the text quality decides\n"
          "        which tasks need a heavier code fallback in the real build.")


if __name__ == "__main__":
    main()
