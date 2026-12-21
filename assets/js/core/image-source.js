// Decoding only: callers own the image until close(), then keep a canvas copy.
export function loadCorsImage(url, signal) {
  return new Promise((resolve, reject) => {
    const image = new Image();
    image.crossOrigin = "anonymous";
    image.referrerPolicy = "no-referrer";
    const detach = () => {
      image.onload = image.onerror = null;
      signal?.removeEventListener("abort", abort);
    };
    const abort = () => {
      detach();
      image.src = "";
      reject(new DOMException("Image loading cancelled.", "AbortError"));
    };
    if (signal?.aborted) return abort();
    signal?.addEventListener("abort", abort, { once: true });
    image.onload = () => {
      detach();
      if (!image.naturalWidth || !image.naturalHeight) {
        image.src = "";
        reject(new Error("The image has empty dimensions."));
      } else resolve(image);
    };
    image.onerror = () => {
      detach();
      image.src = "";
      reject(new Error("Could not load this image with CORS."));
    };
    image.src = url;
  });
}

export async function decodeLocalImage(file, { signal } = {}) {
  if (!["image/png", "image/jpeg", "image/webp"].includes(file?.type))
    throw new Error("Choose a PNG, JPG, or WebP image.");
  if (file.size > 20 * 1024 * 1024)
    throw new Error("Choose an image smaller than 20 MB.");
  signal?.throwIfAborted();
  let image, url;
  try {
    if (typeof createImageBitmap === "function")
      image = await createImageBitmap(file);
    else {
      url = URL.createObjectURL(file);
      image = await loadCorsImage(url, signal);
    }
    signal?.throwIfAborted();
    const width = image.naturalWidth || image.width;
    const height = image.naturalHeight || image.height;
    if (!(width > 0 && height > 0) || width * height > 40_000_000)
      throw new Error("Choose an image with at most 40 megapixels.");
    let closed = false;
    return {
      image,
      close() {
        if (closed) return;
        closed = true;
        image.close?.();
        if (url) URL.revokeObjectURL(url);
      },
    };
  } catch (error) {
    image?.close?.();
    if (url) URL.revokeObjectURL(url);
    throw error;
  }
}
