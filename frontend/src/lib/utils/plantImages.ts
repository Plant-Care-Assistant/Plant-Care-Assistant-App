import { downscaleDataUrl } from "./dataUrl";

const STORAGE_KEY = "plant_images";

function getImageMap(): Record<string, string> {
  try {
    return JSON.parse(localStorage.getItem(STORAGE_KEY) || "{}");
  } catch {
    return {};
  }
}

/**
 * Store a small thumbnail of the plant image as an optimistic local cache.
 *
 * Only a downscaled thumbnail is kept — the full image lives in the backend
 * gallery. Never throws: on a localStorage quota error it drops older entries,
 * and if it still can't fit, it gives up silently (the gallery is the source
 * of truth, so a missing thumbnail just means the card falls back).
 */
export async function savePlantImage(plantId: number, dataUrl: string) {
  let thumb = dataUrl;
  try {
    thumb = await downscaleDataUrl(dataUrl);
  } catch {
    // Canvas failed — fall back to the original; the quota guard below still
    // protects us from crashing.
  }

  const map = getImageMap();
  map[String(plantId)] = thumb;
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(map));
  } catch {
    // Quota exceeded: evict everything but this entry and retry once.
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify({ [String(plantId)]: thumb }));
    } catch {
      // Still too big — skip the optimistic cache entirely.
    }
  }
}

export function getPlantImage(plantId: number): string | undefined {
  return getImageMap()[String(plantId)];
}

export function removePlantImage(plantId: number) {
  const map = getImageMap();
  delete map[String(plantId)];
  localStorage.setItem(STORAGE_KEY, JSON.stringify(map));
}
