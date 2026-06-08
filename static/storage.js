// FrogQuest browser-only persistence. Everything lives in localStorage under one key.
// The photo is resized client-side BEFORE storing so it fits the ~5MB localStorage cap.

const KEY = "frogquest:v1";
const PHOTO_MAX_SIDE = 512;
const PHOTO_QUALITY = 0.8;

const EMPTY = {
  version: 1,
  profile: { photo: null, theme: null },
  adventure: null,
  quests: [],
  images: {}, // questId -> { initial, success, failure } (data URLs; best-effort cache)
};

export function load() {
  try {
    const raw = localStorage.getItem(KEY);
    if (!raw) return structuredClone(EMPTY);
    const parsed = JSON.parse(raw);
    return { ...structuredClone(EMPTY), ...parsed };
  } catch {
    return structuredClone(EMPTY);
  }
}

export function save(state) {
  // Try to persist everything; if the image cache blows the quota, drop it and keep the
  // reproducible core (seed + prompts regenerate the images on demand).
  try {
    localStorage.setItem(KEY, JSON.stringify(state));
  } catch (e) {
    if (e && e.name === "QuotaExceededError") {
      const lean = { ...state, images: {} };
      try {
        localStorage.setItem(KEY, JSON.stringify(lean));
      } catch {
        /* give up on persistence; in-memory state still works this session */
      }
    }
  }
  return state;
}

export function update(patch) {
  return save({ ...load(), ...patch });
}

export function cacheImage(questId, slot, dataUrl) {
  const state = load();
  state.images[questId] = { ...(state.images[questId] || {}), [slot]: dataUrl };
  return save(state);
}

export function clear() {
  localStorage.removeItem(KEY);
}

// Read an uploaded File, downscale so the longest side <= PHOTO_MAX_SIDE, return a JPEG data URL.
export function resizePhoto(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onerror = () => reject(new Error("Could not read file"));
    reader.onload = () => {
      const img = new Image();
      img.onerror = () => reject(new Error("Could not decode image"));
      img.onload = () => {
        let { width, height } = img;
        const scale = Math.min(1, PHOTO_MAX_SIDE / Math.max(width, height));
        width = Math.round(width * scale);
        height = Math.round(height * scale);
        const canvas = document.createElement("canvas");
        canvas.width = width;
        canvas.height = height;
        canvas.getContext("2d").drawImage(img, 0, 0, width, height);
        resolve(canvas.toDataURL("image/jpeg", PHOTO_QUALITY));
      };
      img.src = reader.result;
    };
    reader.readAsDataURL(file);
  });
}
