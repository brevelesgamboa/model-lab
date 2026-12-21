import test from "node:test";
import assert from "node:assert/strict";
import {
  floodFillSelect,
  getContainRect,
} from "../../assets/js/app/spatial-mask-controller.js";

test("getContainRect correctly computes scale and letterbox offsets", () => {
  // 500x500 container, 400x200 content (2:1 landscape)
  const landscape = getContainRect(500, 500, 400, 200);
  assert.equal(landscape.scale, 1.25);
  assert.equal(landscape.dw, 500);
  assert.equal(landscape.dh, 250);
  assert.equal(landscape.dx, 0);
  assert.equal(landscape.dy, 125);

  // 500x500 container, 200x400 content (1:2 portrait)
  const portrait = getContainRect(500, 500, 200, 400);
  assert.equal(portrait.scale, 1.25);
  assert.equal(portrait.dw, 250);
  assert.equal(portrait.dh, 500);
  assert.equal(portrait.dx, 125);
  assert.equal(portrait.dy, 0);
});

test("floodFillSelect isolates contiguous region matching color tolerance", () => {
  // Create an 8x8 image with a 4x4 red square in the center on a black background
  const width = 8;
  const height = 8;
  const data = new Uint8ClampedArray(width * height * 4);

  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const idx = (y * width + x) * 4;
      if (x >= 2 && x <= 5 && y >= 2 && y <= 5) {
        data[idx] = 220; // R
        data[idx + 1] = 20; // G
        data[idx + 2] = 20; // B
      } else {
        data[idx] = 10;
        data[idx + 1] = 10;
        data[idx + 2] = 10;
      }
      data[idx + 3] = 255;
    }
  }

  // Click on seed (3, 3) inside red square
  const mask = floodFillSelect({ width, height, data }, 3, 3, 30);
  assert.equal(mask.length, width * height);

  // Center pixel must be selected (255)
  assert.equal(mask[3 * width + 3], 255);
  assert.equal(mask[2 * width + 2], 255);

  // Reach radius bounds selection
  const boundedMask = floodFillSelect({ width, height, data }, 3, 3, 30, 1.1);
  assert.equal(boundedMask[3 * width + 3], 255);
  // (5, 5) is distance sqrt((5-3)^2 + (5-3)^2) = sqrt(8) ~ 2.82 > 1.1
  assert.equal(boundedMask[5 * width + 5], 0);

  // Out of bounds seed returns empty mask
  const oobMask = floodFillSelect({ width, height, data }, -1, 10, 30);
  assert.equal(
    oobMask.every((v) => v === 0),
    true,
  );
});
