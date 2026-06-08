"""FrogQuest server: gr.Server custom frontend + queued API endpoints (Off-Brand badge).

The browser owns all state (localStorage, see static/storage.js). This server is stateless:
it serves the pixel-art frontend and exposes two GPU-backed endpoints. The user's photo is
sent transiently to generate_image and is never written to disk.

NOTE: the @spaces.GPU functions live in llm.py / images.py and are imported AT MODULE LEVEL
below. ZeroGPU scans for @spaces.GPU functions during startup by importing this file, so the
import must NOT be deferred into the endpoints (doing so triggers
"No @spaces.GPU function detected during startup" and the container stops).

Frontend calls endpoints via the Gradio JS Client:
    client.predict("/generate_quests", { todos, theme })
    client.predict("/generate_image",  { photo_b64, art_style, scene_prompt, seed })
"""
from __future__ import annotations

import json
import os

# Disable gradio SSR BEFORE importing gradio. We serve our own custom HTML at "/", so the
# Node SSR proxy is unwanted: it adds a second event loop (the "Invalid file descriptor: -1"
# teardown warning) and can intercept our routes. Must be set before `from gradio import ...`.
os.environ.setdefault("GRADIO_SSR_MODE", "false")

from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from gradio import Server

from schema import validate_and_clamp
# Top-level imports so ZeroGPU registers the @spaces.GPU functions at startup.
from llm import generate_quests_raw
from images import b64_to_pil, initial_image, pil_to_data_url

STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")

app = Server()
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/", response_class=HTMLResponse)
async def homepage():
    with open(os.path.join(STATIC_DIR, "index.html"), "r", encoding="utf-8") as f:
        return f.read()


@app.api(name="generate_quests")
def generate_quests(todos: str, theme: str) -> str:
    """Nemotron -> validated quest JSON (returned as a JSON string)."""
    raw = generate_quests_raw(todos, theme)
    adventure = validate_and_clamp(raw, theme)
    return json.dumps(adventure)


@app.api(name="generate_image")
def generate_image(photo_b64: str, art_style: str, scene_prompt: str, seed: int) -> str:
    """FLUX.2 klein initial image with the user as hero -> PNG data URL."""
    photo = b64_to_pil(photo_b64)
    img = initial_image(photo, art_style, scene_prompt, int(seed))
    return pil_to_data_url(img)


# Official gr.Server pattern: NO `demo` variable. Launch the Server instance directly under
# the __main__ guard; app.launch() blocks and keeps the process alive. Defining `demo = app`
# makes the HF runner try to host it as a Blocks too -> double launch -> the app reload-loops.
if __name__ == "__main__":
    app.launch(show_error=True, ssr_mode=False)
