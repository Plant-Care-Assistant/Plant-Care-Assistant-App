/**
 * Downscale an image data URL to a small JPEG thumbnail.
 *
 * Full-resolution camera shots are several MB as base64 — far too large for
 * localStorage. This shrinks the longest side to `maxDim` and re-encodes as
 * JPEG so thumbnails land at ~10-30 KB. Browser-only (uses canvas).
 */
export function downscaleDataUrl(
  dataUrl: string,
  maxDim = 400,
  quality = 0.7,
): Promise<string> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => {
      const scale = Math.min(1, maxDim / Math.max(img.width, img.height));
      const w = Math.max(1, Math.round(img.width * scale));
      const h = Math.max(1, Math.round(img.height * scale));
      const canvas = document.createElement("canvas");
      canvas.width = w;
      canvas.height = h;
      const ctx = canvas.getContext("2d");
      if (!ctx) {
        reject(new Error("Canvas 2D context unavailable"));
        return;
      }
      ctx.drawImage(img, 0, 0, w, h);
      resolve(canvas.toDataURL("image/jpeg", quality));
    };
    img.onerror = () => reject(new Error("Failed to load image for downscaling"));
    img.src = dataUrl;
  });
}

export function dataUrlToFile(dataUrl: string, filename: string): File {
  const [header, data] = dataUrl.split(",");
  const mimeType = header.match(/:(.*?);/)?.[1] || "image/jpeg";
  let bytes: Uint8Array;
  try {
    bytes = new Uint8Array(Array.from(atob(data), (c) => c.charCodeAt(0)));
  } catch {
    throw new Error("Invalid image data: base64 decoding failed");
  }
  return new File([bytes.buffer as ArrayBuffer], filename, { type: mimeType });
}
