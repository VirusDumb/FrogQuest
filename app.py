"""FrogQuest — plain Gradio (gr.Blocks) app.

Standard HF Spaces pattern: a module-level `demo` Blocks + `demo.launch()`. The LLM/image
modules are imported DEFENSIVELY so a bleeding-edge import error (e.g. a diffusers build
missing Flux2KleinPipeline) surfaces in the UI instead of hanging the Space on a loading
screen. A module-level @spaces.GPU `_warmup` guarantees ZeroGPU's startup detection even if
those imports fail.

State lives in gr.BrowserState (per-browser localStorage): the resized photo (base64), the
chosen theme, and the validated adventure/quests JSON. The photo goes to the GPU only
transiently during generation and is never persisted server-side.
"""
from __future__ import annotations

import base64
import html
import io
import os
import traceback

# Speed up all HF downloads (Nemotron GGUF + FLUX weights). Must precede any huggingface_hub
# import (diffusers/llama pull it in). hf-transfer is in requirements.txt.
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")

import gradio as gr
import spaces
from PIL import Image

from schema import validate_and_clamp


# ZeroGPU scans for a @spaces.GPU function at startup; this guarantees detection regardless
# of whether the heavy model modules import cleanly.
@spaces.GPU(duration=15)
def _warmup():
    return "ok"


# Defensive import: never let a model-import error hang the whole app.
MODEL_IMPORT_ERROR = None
try:
    from llm import generate_quests_raw
    from images import initial_image
except Exception:
    MODEL_IMPORT_ERROR = traceback.format_exc()


# ----------------------------- photo helpers (PIL only) -----------------------------

PHOTO_MAX_SIDE = 512


def _resize_dataurl(pil: Image.Image, max_side: int = PHOTO_MAX_SIDE) -> str:
    img = pil.convert("RGB")
    w, h = img.size
    scale = min(1.0, max_side / max(w, h))
    if scale < 1.0:
        img = img.resize((round(w * scale), round(h * scale)))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=80)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _dataurl_to_pil(data_url: str) -> Image.Image:
    s = data_url.split(",", 1)[1] if "," in data_url else data_url
    return Image.open(io.BytesIO(base64.b64decode(s))).convert("RGB")


def _import_error_message() -> str:
    last = (MODEL_IMPORT_ERROR or "").strip().splitlines()
    return "Model failed to load: " + (last[-1] if last else "unknown error")


# ----------------------------- quest-card HTML -----------------------------

def _card_body(q: dict) -> str:
    badges = []
    if q.get("is_frog"):
        badges.append('<span class="badge frog-badge">🐸 THE FROG</span>')
    if q.get("type") == "bonus":
        badges.append('<span class="badge bonus-badge">✦ BONUS · OPTIONAL</span>')
    if q.get("goal_group"):
        badges.append(f'<span class="badge group-badge">⛓ {html.escape(str(q["goal_group"]))}</span>')
    return (
        '<div class="quest-body">'
        f'<div class="quest-badges">{"".join(badges)}</div>'
        f'<h3 class="quest-title">{html.escape(q.get("quest_title", ""))}</h3>'
        f'<p class="quest-narrative">{html.escape(q.get("narrative", ""))}</p>'
        f'<p class="quest-task">{html.escape(q.get("task", ""))}</p>'
        f'<div class="quest-foot"><span class="xp">{int(q.get("xp", 0))} XP</span></div>'
        '</div>'
    )


def _title_html(adventure: dict | None) -> str:
    if not adventure:
        return ""
    return f'<div class="adventure-header"><h2>{html.escape(adventure.get("title", ""))}</h2></div>'


# ----------------------------- event handlers -----------------------------

def boot(state):
    state = state or {}
    profile = state.get("profile") or {}
    has_profile = bool(profile.get("photo") and profile.get("theme"))
    return (
        gr.update(visible=not has_profile),       # onboard_col
        gr.update(visible=has_profile),           # app_col
        profile.get("photo"),                     # photo_state
        profile.get("theme") or "",               # theme_box
        state.get("quests") or [],                # quests_state
        state.get("adventure"),                   # adventure_state
        _title_html(state.get("adventure")),      # adventure_title
    )


def begin(photo_pil, theme, state):
    if photo_pil is None:
        raise gr.Error("Upload a photo first.")
    if not theme:
        raise gr.Error("Pick a theme first.")
    photo_b64 = _resize_dataurl(photo_pil)
    state = dict(state or {})
    state["profile"] = {"photo": photo_b64, "theme": theme}
    return state, photo_b64, gr.update(visible=False), gr.update(visible=True)


def go_settings(photo_b64):
    preview = _dataurl_to_pil(photo_b64) if photo_b64 else None
    return gr.update(visible=True), gr.update(visible=False), preview


def forge(todos, theme, photo_b64, state):
    if MODEL_IMPORT_ERROR:
        raise gr.Error(_import_error_message())
    if not (todos or "").strip():
        raise gr.Error("Tell the oracle your plans first.")
    theme = theme or (state or {}).get("profile", {}).get("theme") or "cyberpunk"
    raw = generate_quests_raw(todos, theme)
    adventure = validate_and_clamp(raw, theme)
    state = dict(state or {})
    state["adventure"] = adventure["adventure"]
    state["quests"] = adventure["quests"]
    return adventure["quests"], adventure["adventure"], state, _title_html(adventure["adventure"])


def _make_scene_handler(quest_id: str, scene_prompt: str):
    def _gen(photo_b64, adventure):
        if MODEL_IMPORT_ERROR:
            raise gr.Error(_import_error_message())
        if not photo_b64:
            raise gr.Error("Add a photo in Settings first.")
        if not adventure:
            raise gr.Error("Forge a quest log first.")
        pil = _dataurl_to_pil(photo_b64)
        return initial_image(pil, adventure["art_style"], scene_prompt, int(adventure["seed"]))

    return _gen


# ----------------------------- UI -----------------------------

_DIR = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(_DIR, "theme.css"), "r", encoding="utf-8") as _f:
    THEME_CSS = _f.read()

HEAD = """
<script>
function fqSetTheme(t){
  if(!t){ return; }
  document.documentElement.setAttribute('data-theme', t);
  ['cyberpunk','fantasy','space'].forEach(function(n){
    var el = document.getElementById('theme-' + n);
    if(el){ el.classList.toggle('selected', n === t); }
  });
}
</script>
"""

with gr.Blocks(
    css=THEME_CSS,
    head=HEAD,
    title="FrogQuest",
    theme=gr.themes.Base(font=[gr.themes.GoogleFont("Press Start 2P"), "monospace"]),
) as demo:
    browser = gr.BrowserState(
        {"profile": {"photo": None, "theme": None}, "adventure": None, "quests": []},
        storage_key="frogquest",
    )
    photo_state = gr.State(None)        # resized photo as base64 data URL
    quests_state = gr.State([])         # drives the quest-log render
    adventure_state = gr.State(None)    # title / art_style / seed
    theme_box = gr.Textbox(visible=False)  # canonical theme; .change applies the palette

    gr.HTML('<div class="fq-topbar"><h1 class="fq-logo">FROG<b>QUEST</b></h1></div>')

    # ---------- onboarding ----------
    with gr.Column(visible=True) as onboard_col:
        with gr.Group(elem_classes=["panel"]):
            gr.HTML(
                '<h2 class="panel-title">NEW HERO</h2>'
                '<p class="hint">Upload a photo so you become the hero of every quest. '
                'It stays in your browser — sent to the GPU only to draw your scenes, never stored '
                'on a server.</p>'
            )
            photo_image = gr.Image(
                type="pil", sources=["upload"], show_label=False, height=240,
                elem_classes=["uploader"],
            )
            gr.HTML('<h3 class="panel-subtitle">CHOOSE YOUR WORLD</h3>')
            with gr.Row():
                cyber_btn = gr.Button("🌃\nCYBERPUNK", elem_id="theme-cyberpunk", elem_classes=["theme-card"])
                fantasy_btn = gr.Button("🏰\nFANTASY", elem_id="theme-fantasy", elem_classes=["theme-card"])
                space_btn = gr.Button("🚀\nSPACE", elem_id="theme-space", elem_classes=["theme-card"])
            begin_btn = gr.Button("BEGIN ADVENTURE ▶", elem_classes=["pix-btn", "primary"])

    # ---------- main app ----------
    with gr.Column(visible=False) as app_col:
        settings_btn = gr.Button("⚙ SETTINGS", elem_classes=["pix-btn", "small"])
        with gr.Group(elem_classes=["panel"]):
            gr.HTML('<h2 class="panel-title">TELL THE ORACLE YOUR PLANS</h2>')
            todos_box = gr.Textbox(
                lines=5, show_label=False, elem_classes=["compose"],
                placeholder=("e.g. Finish the quarterly report (due Friday), reply to 3 emails, "
                             "book dentist, start gym routine, learn one chord on guitar..."),
            )
            forge_btn = gr.Button("⚔ FORGE QUEST LOG", elem_classes=["pix-btn", "primary"])
        adventure_title = gr.HTML("")

        @gr.render(inputs=[quests_state])
        def render_quests(quests):
            for q in quests or []:
                classes = ["quest-card"]
                if q.get("is_frog"):
                    classes.append("is-frog")
                if q.get("type") == "bonus":
                    classes.append("is-bonus")
                with gr.Group(elem_classes=classes):
                    with gr.Row():
                        with gr.Column(scale=2, min_width=160):
                            scene_img = gr.Image(
                                show_label=False, interactive=False, height=200,
                                container=False, elem_classes=["quest-art"],
                            )
                            gen_btn = gr.Button("GENERATE SCENE", elem_classes=["pix-btn", "small"])
                        with gr.Column(scale=3):
                            gr.HTML(_card_body(q))
                    gen_btn.click(
                        _make_scene_handler(q.get("id", ""), q.get("initial_image_prompt", "")),
                        inputs=[photo_state, adventure_state],
                        outputs=[scene_img],
                    )

    # ---------- wiring ----------
    theme_box.change(None, theme_box, None, js="(t) => { fqSetTheme(t); }")
    cyber_btn.click(lambda: "cyberpunk", None, theme_box)
    fantasy_btn.click(lambda: "fantasy", None, theme_box)
    space_btn.click(lambda: "space", None, theme_box)

    begin_btn.click(begin, [photo_image, theme_box, browser], [browser, photo_state, onboard_col, app_col])
    settings_btn.click(go_settings, [photo_state], [onboard_col, app_col, photo_image])
    forge_btn.click(
        forge, [todos_box, theme_box, photo_state, browser],
        [quests_state, adventure_state, browser, adventure_title],
    )

    demo.load(
        boot, [browser],
        [onboard_col, app_col, photo_state, theme_box, quests_state, adventure_state, adventure_title],
    )


if __name__ == "__main__":
    demo.launch()
