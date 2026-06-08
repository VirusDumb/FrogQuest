"""FrogQuest server: gr.Server custom frontend + queued API endpoints (Off-Brand badge).

The browser owns all state (localStorage, see static/storage.js). This server is stateless:
it serves the pixel-art frontend and exposes two GPU-backed endpoints. The user's photo is
sent transiently to generate_image and is never written to disk.

Frontend calls endpoints via the Gradio JS Client:
    client.predict("/generate_quests", { todos, theme })
    client.predict("/generate_image",  { photo_b64, art_style, scene_prompt, seed })
"""
from __future__ import annotations

import json
import os

from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from gradio import Server

from schema import validate_and_clamp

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
    from llm import generate_quests_raw

    raw = generate_quests_raw(todos, theme)
    adventure = validate_and_clamp(raw, theme)
    return json.dumps(adventure)


@app.api(name="generate_image")
def generate_image(photo_b64: str, art_style: str, scene_prompt: str, seed: int) -> str:
    """FLUX.2 klein initial image with the user as hero -> PNG data URL."""
    from images import b64_to_pil, initial_image, pil_to_data_url

    photo = b64_to_pil(photo_b64)
    img = initial_image(photo, art_style, scene_prompt, int(seed))
    return pil_to_data_url(img)


if __name__ == "__main__":
    app.launch(show_error=True)
