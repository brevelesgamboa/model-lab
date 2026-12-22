import test from "node:test";
import assert from "node:assert/strict";
import {
  applyRescueBlend,
  applyToneAnchor,
  boxBlurRgb3Pass,
  computeFrequencyRadius,
} from "../../assets/js/models/neural-resynthesis/rescue-blend.js";
import {
  RESYNTHESIS_DEFAULTS,
  normalizeResynthesisParameters,
} from "../../assets/js/models/neural-resynthesis/parameters.js";
import { NeuralVaeEngine } from "../../assets/js/models/neural-resynthesis/neural-engine.js";

function makeRgba(width, height, fillPixel) {
  const data = new Uint8ClampedArray(width * height * 4);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const i = (y * width + x) * 4;
      const [r, g, b, a = 255] = fillPixel(x, y);
      data[i] = r;
      data[i + 1] = g;
      data[i + 2] = b;
      data[i + 3] = a;
    }
  }
  return data;
}

function channelStats(rgba, x0, y0, x1, y1, width, channel) {
  let sum = 0;
  let sumSq = 0;
  let count = 0;
  for (let y = y0; y < y1; y++) {
    for (let x = x0; x < x1; x++) {
      const v = rgba[(y * width + x) * 4 + channel];
      sum += v;
      sumSq += v * v;
      count++;
    }
  }
  const mean = sum / count;
  return {
    mean,
    std: Math.sqrt(Math.max(0, sumSq / count - mean * mean)),
  };
}

function highFreqVariance(rgba, width, height, channel) {
  const diffs = [];
  for (let y = 1; y < height - 1; y++) {
    for (let x = 1; x < width - 1; x++) {
      const i = (y * width + x) * 4 + channel;
      const lap =
        4 * rgba[i] -
        rgba[i - 4] -
        rgba[i + 4] -
        rgba[i - width * 4] -
        rgba[i + width * 4];
      diffs.push(lap);
    }
  }
  const mean = diffs.reduce((a, b) => a + b, 0) / diffs.length;
  return (
    diffs.reduce((acc, value) => acc + (value - mean) ** 2, 0) / diffs.length
  );
}

test("parameters default to linear rescue and toneAnchor false and normalize cleanly", () => {
  assert.equal(RESYNTHESIS_DEFAULTS.rescueMode, "linear");
  assert.equal(RESYNTHESIS_DEFAULTS.toneAnchor, false);
  assert.equal(
    normalizeResynthesisParameters({ rescueMode: "frequency", toneAnchor: true })
      .rescueMode,
    "frequency",
  );
  assert.equal(
    normalizeResynthesisParameters({ rescueMode: "frequency", toneAnchor: true })
      .toneAnchor,
    true,
  );
  assert.equal(
    normalizeResynthesisParameters({ rescueMode: "bogus", toneAnchor: "yes" })
      .rescueMode,
    "linear",
  );
  assert.equal(
    normalizeResynthesisParameters({ rescueMode: "bogus", toneAnchor: "yes" })
      .toneAnchor,
    false,
  );
});

test("rescueBlend fast path at originalRescue 0 without toneAnchor is bit-for-bit identical", () => {
  const width = 32;
  const height = 24;
  const generated = makeRgba(width, height, (x, y) => [
    (x * 7 + y * 3) % 256,
    (x * 11 + y * 5) % 256,
    (x * 13 + y * 17) % 256,
    200,
  ]);
  const snapshot = generated.slice();
  const original = makeRgba(width, height, () => [10, 240, 128, 255]);
  for (const rescueMode of ["linear", "frequency"]) {
    const out = applyRescueBlend(generated, original, width, height, {
      originalRescue: 0,
      rescueMode,
      toneAnchor: false,
    });
    assert.equal(out, generated);
    assert.deepEqual(out, snapshot);
  }
});

test("linear rescueMode matches legacy pixel blend formula and preserves alpha", () => {
  const width = 16;
  const height = 12;
  const generated = makeRgba(width, height, (x, y) => [
    (x * 19) % 256,
    (y * 23) % 256,
    ((x + y) * 17) % 256,
    180,
  ]);
  const original = makeRgba(width, height, (x, y) => [
    (255 - x * 13) & 255,
    (y * 17) % 256,
    100,
    255,
  ]);
  for (const rescue of [0, 25, 50, 100]) {
    const w = rescue / 100;
    const expected = new Uint8ClampedArray(generated.length);
    for (let i = 0; i < generated.length; i += 4) {
      expected[i] = generated[i] * (1 - w) + original[i] * w;
      expected[i + 1] = generated[i + 1] * (1 - w) + original[i + 1] * w;
      expected[i + 2] = generated[i + 2] * (1 - w) + original[i + 2] * w;
      expected[i + 3] = generated[i + 3];
    }
    const actual = applyRescueBlend(generated, original, width, height, {
      originalRescue: rescue,
      rescueMode: "linear",
      toneAnchor: false,
    });
    assert.deepEqual(actual, expected, `mismatch at rescue=${rescue}`);
  }
});

test("frequency rescueMode at 100 preserves original low-frequency regions, generated texture variance, and clean borders", () => {
  assert.equal(computeFrequencyRadius(512, 384), 6);
  assert.equal(computeFrequencyRadius(512, 512), 8);
  assert.equal(computeFrequencyRadius(64, 64), 4);

  const width = 64;
  const height = 64;
  // Original: dark left half (40), bright right half (210), uniform vertically.
  const original = makeRgba(width, height, (x) => {
    const v = x < width / 2 ? 40 : 210;
    return [v, v, v, 255];
  });
  // Generated: shifted brightness (130) + crisp +/-20 checkerboard micro-detail.
  const generated = makeRgba(width, height, (x, y) => {
    const checker = (x + y) % 2 === 0 ? 20 : -20;
    const v = 130 + checker;
    return [v, v, v, 222];
  });

  const out = applyRescueBlend(generated, original, width, height, {
    originalRescue: 100,
    rescueMode: "frequency",
    toneAnchor: false,
  });

  const leftMean = channelStats(out, 0, 0, 20, height, width, 0).mean;
  const rightMean = channelStats(out, 44, 0, width, height, width, 0).mean;
  assert.ok(Math.abs(leftMean - 40) < 1.5, `left mean drifted: ${leftMean}`);
  assert.ok(Math.abs(rightMean - 210) < 1.5, `right mean drifted: ${rightMean}`);

  // No flat blur halo at left/right/top/bottom edges due to edge clamping.
  const leftBorderMean = channelStats(out, 0, 0, 2, height, width, 0).mean;
  const rightBorderMean = channelStats(
    out,
    width - 2,
    0,
    width,
    height,
    width,
    0,
  ).mean;
  assert.ok(
    Math.abs(leftBorderMean - 40) < 2,
    `left border halo: ${leftBorderMean}`,
  );
  assert.ok(
    Math.abs(rightBorderMean - 210) < 2,
    `right border halo: ${rightBorderMean}`,
  );

  // High-frequency texture variance from G survives (compare against linear=0 variance).
  const genVar = highFreqVariance(generated, width, height, 0);
  const outVar = highFreqVariance(out, width, height, 0);
  assert.ok(
    outVar > genVar * 0.75,
    `expected retained texture variance: outVar=${outVar}, genVar=${genVar}`,
  );
  // Alpha preserved from generated input.
  assert.equal(out[3], 222);

  // Constant image blurred with edge clamping stays constant everywhere.
  const flatRgb = new Float32Array(32 * 32 * 3).fill(173);
  const blurred = boxBlurRgb3Pass(flatRgb, 32, 32, 6);
  for (let i = 0; i < blurred.length; i++)
    assert.ok(Math.abs(blurred[i] - 173) < 1e-4);
});

test("toneAnchor shifts mean/std toward original with clamped scale and safely handles flat channels", () => {
  const width = 32;
  const height = 16;
  const pixelCount = width * height;

  // Normal transfer: G has mean 90 std ~10; O has mean 160 std ~15 (ratio ~1.5 within [0.5, 2.0]).
  const orig = makeRgba(width, height, (x) => [
    160 + (x % 2 === 0 ? 15 : -15),
    100 + (x % 2 === 0 ? 50 : -50), // huge stdO -> scale clamps to 2.0
    120, // flat O (stdO = 0) -> scale clamps to 0.5
    255,
  ]);
  const gen = makeRgba(width, height, (x) => [
    90 + (x % 2 === 0 ? 10 : -10),
    80 + (x % 2 === 0 ? 10 : -10),
    180 + (x % 2 === 0 ? 20 : -20),
    199,
  ]);

  const anchored = applyRescueBlend(gen, orig, width, height, {
    originalRescue: 0,
    rescueMode: "linear",
    toneAnchor: true,
  });
  const r = channelStats(anchored, 0, 0, width, height, width, 0);
  const g = channelStats(anchored, 0, 0, width, height, width, 1);
  const b = channelStats(anchored, 0, 0, width, height, width, 2);
  assert.ok(Math.abs(r.mean - 160) < 0.5);
  assert.ok(Math.abs(r.std - 15) < 0.5);
  assert.ok(Math.abs(g.mean - 100) < 0.5);
  assert.ok(Math.abs(g.std - 20) < 0.5, `expected clamped 2.0× std, got ${g.std}`);
  assert.ok(Math.abs(b.mean - 120) < 0.5);
  assert.ok(Math.abs(b.std - 10) < 0.5, `expected clamped 0.5× std, got ${b.std}`);
  assert.equal(anchored[3], 199);

  // Flat generated channel (stdG === 0) must not produce NaN or amplify noise.
  const flatGen = new Float32Array(pixelCount * 3).fill(50);
  const texturedOrig = new Float32Array(pixelCount * 3);
  for (let i = 0; i < pixelCount; i++) {
    const v = i % 2 === 0 ? 120 : 180;
    texturedOrig[i * 3] = v;
    texturedOrig[i * 3 + 1] = 240;
    texturedOrig[i * 3 + 2] = 0;
  }
  const flatOut = applyToneAnchor(flatGen, texturedOrig, pixelCount);
  for (let i = 0; i < flatOut.length; i++) {
    assert.ok(Number.isFinite(flatOut[i]));
    assert.ok(flatOut[i] >= 0 && flatOut[i] <= 255);
  }
  assert.equal(flatOut[0], 150);
  assert.equal(flatOut[3], 150);
  assert.equal(flatOut[1], 240);
  assert.equal(flatOut[2], 0);

  // Invalid inputs reject cleanly.
  assert.throws(
    () => applyRescueBlend(gen, orig, 0, height),
    RangeError,
  );
  assert.throws(
    () => applyRescueBlend(gen.subarray(0, 4), orig, width, height),
    RangeError,
  );
});

test("NeuralVaeEngine records rescueMode and toneAnchor in pass diagnostics metadata", async () => {
  function memCanvas(width, height) {
    const pixels = new Uint8ClampedArray(width * height * 4);
    const canvas = { width, height, pixels };
    canvas.getContext = () => ({
      drawImage(src) {
        if (src?.pixels) pixels.set(src.pixels.subarray(0, pixels.length));
      },
      clearRect() {
        pixels.fill(0);
      },
      getImageData: () => ({ data: pixels.slice(), width, height }),
      createImageData: (w, h) => ({
        data: new Uint8ClampedArray(w * h * 4),
        width: w,
        height: h,
      }),
      putImageData(img) {
        pixels.set(img.data);
      },
    });
    return canvas;
  }
  const source = memCanvas(16, 16);
  for (let i = 0; i < source.pixels.length; i += 4) {
    source.pixels[i] = 40;
    source.pixels[i + 1] = 80;
    source.pixels[i + 2] = 120;
    source.pixels[i + 3] = 255;
  }
  const engine = new NeuralVaeEngine({
    packId: "pair",
    canvasFactory: memCanvas,
    createBitmap: async (c) => ({ pixels: c.pixels.slice(), close() {} }),
    clientFactory: () => ({
      async initialize() {
        return { adapter: { description: "mock" } };
      },
      async roundTrip() {
        const pixels = new Uint8ClampedArray(16 * 16 * 4);
        for (let i = 0; i < pixels.length; i += 4) {
          const d = ((i / 4) % 16 + Math.floor(i / 64)) % 2 === 0 ? 15 : -15;
          pixels[i] = 100 + d;
          pixels[i + 1] = 140 + d;
          pixels[i + 2] = 180 + d;
          pixels[i + 3] = 255;
        }
        return { frame: { pixels, close() {} } };
      },
      cancel() {},
      async dispose() {},
    }),
  });
  await engine.initialize(source, {
    width: 16,
    height: 16,
    region: { x: 0, y: 0, width: 16, height: 16 },
  });
  await engine.renderPass(
    {
      passes: 1,
      originalRescue: 100,
      rescueMode: "frequency",
      toneAnchor: true,
    },
    1,
  );
  const metric = engine.getDiagnostics().metrics.passes[0];
  assert.equal(metric.originalRescue, 100);
  assert.equal(metric.rescueMode, "frequency");
  assert.equal(metric.toneAnchor, true);
  assert.ok(metric.mse > 0);
  await engine.dispose();
});
