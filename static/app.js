// FrogQuest frontend flow. The browser owns all state; the server is two stateless endpoints.
import { Client } from "https://cdn.jsdelivr.net/npm/@gradio/client/+esm";
import * as store from "/static/storage.js";

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => document.querySelectorAll(sel);

let state = store.load();
let pendingPhoto = state.profile.photo; // staged during onboarding
let pendingTheme = state.profile.theme;
let _client = null;

async function client() {
  if (!_client) _client = await Client.connect(window.location.origin);
  return _client;
}

function setTheme(theme) {
  document.documentElement.dataset.theme = theme || "cyberpunk";
}

function show(id) {
  ["screen-onboard", "screen-app"].forEach((s) => ($("#" + s).hidden = s !== id));
  $("#settings-btn").hidden = id !== "screen-app";
}

function overlay(msg) {
  $("#overlay-msg").textContent = msg;
  $("#overlay").hidden = false;
}
function hideOverlay() {
  $("#overlay").hidden = true;
}

// ---------------- onboarding ----------------

function refreshBeginEnabled() {
  $("#begin-btn").disabled = !(pendingPhoto && pendingTheme);
}

function initOnboarding() {
  setTheme(pendingTheme);

  if (pendingPhoto) {
    $("#photo-preview").src = pendingPhoto;
    $("#photo-preview").hidden = false;
    $("#photo-placeholder").hidden = true;
  }
  $$("#theme-grid .theme-card").forEach((c) =>
    c.classList.toggle("selected", c.dataset.theme === pendingTheme)
  );

  $("#photo-input").addEventListener("change", async (e) => {
    const file = e.target.files[0];
    if (!file) return;
    try {
      pendingPhoto = await store.resizePhoto(file);
      $("#photo-preview").src = pendingPhoto;
      $("#photo-preview").hidden = false;
      $("#photo-placeholder").hidden = true;
      refreshBeginEnabled();
    } catch {
      alert("Could not read that image — try another file.");
    }
  });

  $$("#theme-grid .theme-card").forEach((card) =>
    card.addEventListener("click", () => {
      pendingTheme = card.dataset.theme;
      setTheme(pendingTheme);
      $$("#theme-grid .theme-card").forEach((c) =>
        c.classList.toggle("selected", c === card)
      );
      refreshBeginEnabled();
    })
  );

  $("#begin-btn").addEventListener("click", () => {
    state = store.update({ profile: { photo: pendingPhoto, theme: pendingTheme } });
    enterApp();
  });

  refreshBeginEnabled();
  show("screen-onboard");
}

// ---------------- main app ----------------

function enterApp() {
  setTheme(state.profile.theme);
  show("screen-app");
  if (state.adventure && state.quests.length) {
    renderAdventure();
  }
}

async function onGenerate() {
  const todos = $("#todos-input").value.trim();
  if (!todos) {
    $("#todos-input").focus();
    return;
  }
  overlay("THE ORACLE IS WRITING YOUR QUEST LOG…");
  try {
    const c = await client();
    const res = await c.predict("/generate_quests", {
      todos,
      theme: state.profile.theme,
    });
    const adventure = JSON.parse(res.data[0]);
    state = store.update({
      adventure: adventure.adventure,
      quests: adventure.quests,
      images: {}, // new adventure -> drop old image cache
    });
    renderAdventure();
  } catch (err) {
    console.error(err);
    alert("The oracle stumbled. Please try again.\n\n" + (err?.message || err));
  } finally {
    hideOverlay();
  }
}

function renderAdventure() {
  const { adventure, quests, images } = state;
  $("#adventure-header").hidden = false;
  $("#adventure-title").textContent = adventure.title || "Your Quest Log";

  const log = $("#quest-log");
  log.innerHTML = "";
  const tpl = $("#quest-card-tpl");

  quests.forEach((q) => {
    const node = tpl.content.firstElementChild.cloneNode(true);
    node.dataset.questId = q.id;
    if (q.is_frog) node.classList.add("is-frog");
    if (q.type === "bonus") node.classList.add("is-bonus");

    node.querySelector(".frog-badge").hidden = !q.is_frog;
    node.querySelector(".bonus-badge").hidden = q.type !== "bonus";
    const group = node.querySelector(".group-badge");
    if (q.goal_group) {
      group.hidden = false;
      group.textContent = "⛓ " + q.goal_group;
    }

    node.querySelector(".quest-title").textContent = q.quest_title;
    node.querySelector(".quest-narrative").textContent = q.narrative;
    node.querySelector(".quest-task").textContent = q.task;
    node.querySelector(".xp").textContent = q.xp + " XP";

    const img = node.querySelector(".quest-img");
    const empty = node.querySelector(".quest-art-empty");
    const cached = images[q.id]?.initial;
    if (cached) {
      img.src = cached;
      img.hidden = false;
      empty.hidden = true;
    } else {
      node
        .querySelector(".gen-img-btn")
        .addEventListener("click", () => generateScene(q, node));
    }

    log.appendChild(node);
  });
}

async function generateScene(quest, node) {
  if (!state.profile.photo) {
    alert("Add a photo in Settings first so you can star in the scene.");
    return;
  }
  const btn = node.querySelector(".gen-img-btn");
  btn.disabled = true;
  btn.textContent = "DRAWING…";
  try {
    const c = await client();
    const res = await c.predict("/generate_image", {
      photo_b64: state.profile.photo,
      art_style: state.adventure.art_style,
      scene_prompt: quest.initial_image_prompt,
      seed: state.adventure.seed,
    });
    const dataUrl = res.data[0];
    state = store.cacheImage(quest.id, "initial", dataUrl);
    const img = node.querySelector(".quest-img");
    img.src = dataUrl;
    img.hidden = false;
    node.querySelector(".quest-art-empty").hidden = true;
  } catch (err) {
    console.error(err);
    btn.disabled = false;
    btn.textContent = "RETRY SCENE";
    alert("The artist's pixels jammed. Try again.\n\n" + (err?.message || err));
  }
}

// ---------------- settings ----------------

function initSettings() {
  $("#settings-btn").addEventListener("click", () => {
    pendingPhoto = state.profile.photo;
    pendingTheme = state.profile.theme;
    // re-seed onboarding UI with current values
    $("#photo-preview").src = pendingPhoto || "";
    $("#photo-preview").hidden = !pendingPhoto;
    $("#photo-placeholder").hidden = !!pendingPhoto;
    $$("#theme-grid .theme-card").forEach((c) =>
      c.classList.toggle("selected", c.dataset.theme === pendingTheme)
    );
    refreshBeginEnabled();
    show("screen-onboard");
  });
}

// ---------------- boot ----------------

function boot() {
  $("#generate-btn").addEventListener("click", onGenerate);
  initSettings();
  initOnboarding();

  if (state.profile.photo && state.profile.theme) {
    enterApp();
  } else {
    show("screen-onboard");
  }
}

boot();
