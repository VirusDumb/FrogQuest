---
title: FrogQuest
emoji: 🐸
colorFrom: green
colorTo: yellow
sdk: gradio
sdk_version: 6.17.3
python_version: '3.12'
app_file: app.py
pinned: true
license: apache-2.0
short_description: A text-image based RPG built to help you fight procrastination
---

Check out the configuration reference at https://huggingface.co/docs/hub/spaces-config-reference

## FrogQuest

Turn your real to-do list into an 8-bit pixel-art text-adventure quest log where **you** are the
hero. Named for the "Eat That Frog" method: your hardest/most important task is the **frog** — the
boss quest you face first.

- **Nemotron Nano 4B** (text only, via llama.cpp on ZeroGPU) writes the quest JSON — Eat That Frog
  prioritization, linked sub-task chains, and optional self-care bonus quests.
- A fixed pixel-art frontend (`gr.Server` custom UI) renders that JSON as the quest log.
- **FLUX.2 [klein] 4B** (diffusers) generates each quest's image using your uploaded photo as a
  reference, then edits that same image into success / "retreat to fight another day" states.

Your photo and quest state live **only in your browser** (localStorage); the photo is sent to the
GPU transiently for generation and is never stored server-side.

**Set the Space hardware to ZeroGPU.** First quest generation cold-downloads the model GGUF
(~60-90s), then runs fast.

