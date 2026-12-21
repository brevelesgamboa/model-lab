import { clamp } from "../core/utils.js";

/**
 * Calculates containment rectangle metrics (matching drawContain).
 */
export function getContainRect(containerW, containerH, contentW, contentH) {
  const sw = Math.max(1, contentW);
  const sh = Math.max(1, contentH);
  const scale = Math.min(containerW / sw, containerH / sh);
  const dw = sw * scale;
  const dh = sh * scale;
  const dx = (containerW - dw) / 2;
  const dy = (containerH - dh) / 2;
  return { scale, dw, dh, dx, dy };
}

/**
 * Advanced Edge-Aware & Aperture-Bounded Flood Fill for Magic Wand object selection.
 * Features:
 * 1. Reach Radius limit: prevents selection from escaping beyond a local search radius.
 * 2. Perceptual color tolerance distance threshold: prevents color drift across gradients.
 * 3. Step barrier stopping at high-contrast edges: stops fill from crossing sharp borders.
 * 4. Morphological bridge cutting: erodes narrow 1-2px leaks and prunes disconnected puddles.
 * 5. Pinhole removal: fills 1px isolated holes inside object.
 */
export function floodFillSelect(
  sourceImageData,
  seedX,
  seedY,
  tolerance = 35,
  reachRadius = 150,
) {
  const { width, height, data } = sourceImageData;
  const mask = new Uint8Array(width * height);
  if (seedX < 0 || seedX >= width || seedY < 0 || seedY >= height) {
    return mask;
  }

  const seedIdx = (seedY * width + seedX) * 4;
  const sR = data[seedIdx];
  const sG = data[seedIdx + 1];
  const sB = data[seedIdx + 2];

  // Perceptual color tolerance distance threshold
  const tol = clamp(Number(tolerance) || 35, 5, 100);
  const tolSq = tol * tol;

  // Reach radius threshold (0 or Infinity means unbounded)
  const maxR = Number(reachRadius) > 0 ? Number(reachRadius) : 0;
  const maxRSq = maxR > 0 ? maxR * maxR : Infinity;

  // Queue-based BFS flood fill with flat typed arrays
  const queueX = new Int32Array(width * height);
  const queueY = new Int32Array(width * height);
  let head = 0;
  let tail = 0;

  queueX[tail] = seedX;
  queueY[tail] = seedY;
  tail += 1;
  mask[seedY * width + seedX] = 255;

  while (head < tail) {
    const x = queueX[head];
    const y = queueY[head];
    head += 1;

    const currIdx = (y * width + x) * 4;
    const cR = data[currIdx];
    const cG = data[currIdx + 1];
    const cB = data[currIdx + 2];
    const cLum = 0.299 * cR + 0.587 * cG + 0.114 * cB;

    const neighbors = [
      [x + 1, y],
      [x - 1, y],
      [x, y + 1],
      [x, y - 1],
    ];

    for (let i = 0; i < 4; i += 1) {
      const [nx, ny] = neighbors[i];
      if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
        const nPos = ny * width + nx;
        if (mask[nPos] === 0) {
          // 1. Reach Radius check
          if (maxRSq < Infinity) {
            const rx = nx - seedX;
            const ry = ny - seedY;
            if (rx * rx + ry * ry > maxRSq) {
              continue;
            }
          }

          const pIdx = nPos * 4;
          const nR = data[pIdx];
          const nG = data[pIdx + 1];
          const nB = data[pIdx + 2];
          const nLum = 0.299 * nR + 0.587 * nG + 0.114 * nB;

          // 2. Perceptual distance to seed color
          const drSeed = nR - sR;
          const dgSeed = nG - sG;
          const dbSeed = nB - sB;
          const seedDistSq =
            0.299 * drSeed * drSeed +
            0.587 * dgSeed * dgSeed +
            0.114 * dbSeed * dbSeed;

          // 3. Step edge-barrier: stops at sharp contrast boundaries
          const lumDiff = Math.abs(nLum - cLum);
          const rgbStep =
            Math.abs(nR - cR) + Math.abs(nG - cG) + Math.abs(nB - cB);

          // Must be within tolerance to seed and not jump high-contrast edge barrier
          if (seedDistSq <= tolSq && lumDiff < 40 && rgbStep < 95) {
            mask[nPos] = 255;
            queueX[tail] = nx;
            queueY[tail] = ny;
            tail += 1;
          }
        }
      }
    }
  }

  // Morphological bridge cutting (opening to prune narrow 1-2px leaks into background)
  if (tail > 16) {
    const eroded = new Uint8Array(width * height);
    for (let y = 1; y < height - 1; y += 1) {
      for (let x = 1; x < width - 1; x += 1) {
        const idx = y * width + x;
        if (
          mask[idx] === 255 &&
          mask[idx - 1] === 255 &&
          mask[idx + 1] === 255 &&
          mask[idx - width] === 255 &&
          mask[idx + width] === 255
        ) {
          eroded[idx] = 255;
        }
      }
    }

    const seedPos = seedY * width + seedX;
    if (eroded[seedPos] === 255) {
      const connected = new Uint8Array(width * height);
      const cQueueX = new Int32Array(width * height);
      const cQueueY = new Int32Array(width * height);
      let cHead = 0;
      let cTail = 0;

      cQueueX[cTail] = seedX;
      cQueueY[cTail] = seedY;
      cTail += 1;
      connected[seedPos] = 255;

      while (cHead < cTail) {
        const cx = cQueueX[cHead];
        const cy = cQueueY[cHead];
        cHead += 1;

        const cNeighbors = [
          [cx + 1, cy],
          [cx - 1, cy],
          [cx, cy + 1],
          [cx, cy - 1],
        ];

        for (let i = 0; i < 4; i += 1) {
          const [nx, ny] = cNeighbors[i];
          if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
            const nPos = ny * width + nx;
            if (eroded[nPos] === 255 && connected[nPos] === 0) {
              connected[nPos] = 255;
              cQueueX[cTail] = nx;
              cQueueY[cTail] = ny;
              cTail += 1;
            }
          }
        }
      }

      // Dilate connected component back by 1 pixel, masked by original flood fill
      for (let y = 1; y < height - 1; y += 1) {
        for (let x = 1; x < width - 1; x += 1) {
          const idx = y * width + x;
          if (
            connected[idx] === 255 ||
            connected[idx - 1] === 255 ||
            connected[idx + 1] === 255 ||
            connected[idx - width] === 255 ||
            connected[idx + width] === 255
          ) {
            if (mask[idx] === 255) {
              mask[idx] = 255;
            }
          } else {
            mask[idx] = 0; // Cut off leaked islands
          }
        }
      }
    }
  }

  // Pinhole removal: fill single unselected pixels surrounded by 4 selected pixels
  for (let y = 1; y < height - 1; y += 1) {
    for (let x = 1; x < width - 1; x += 1) {
      const idx = y * width + x;
      if (mask[idx] === 0) {
        if (
          mask[idx - 1] === 255 &&
          mask[idx + 1] === 255 &&
          mask[idx - width] === 255 &&
          mask[idx + width] === 255
        ) {
          mask[idx] = 255;
        }
      }
    }
  }

  return mask;
}
