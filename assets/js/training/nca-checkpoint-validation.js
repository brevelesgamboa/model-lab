import { validateCheckpoint } from "../models/neural-growth/reference.js";
import { TextureNcaRuntime } from "../models/neural-growth/runtime.js";

/** Spatial contrast in display RGB units, independent of channel means. */
export function rgbContrast(tf, rgb) {
  return rgb
    .sub(rgb.mean([1, 2], true))
    .square()
    .mean()
    .sqrt()
    .div(2);
}

/** Evaluate actual RGBA8 inference, with the same fresh seed and ages every time. */
export async function evaluateQuantizedCheckpoint(
  tf,
  checkpoint,
  {
    extractor,
    ages = [48, 96],
    size = 128,
    runtimeFactory = (options) => new TextureNcaRuntime(options),
  } = {},
) {
  const model = validateCheckpoint(checkpoint);
  const runtime = runtimeFactory({ model, size, seed: model.startup.seed });
  const samples = [];
  let previousAge = 0;
  try {
    for (const age of ages) {
      if (!Number.isInteger(age) || age <= previousAge)
        throw new Error(
          "Validation ages must be positive and strictly increasing.",
        );
      runtime.step(age - previousAge);
      previousAge = age;
      const bytes = runtime.readState();
      const pixels = Float32Array.from({ length: size * size * 3 }, (_, i) =>
        Math.max(
          -1,
          Math.min(
            1,
            ((bytes[Math.floor(i / 3) * 12 + (i % 3)] - 127) * 4) / 255,
          ),
        ),
      );
      const metrics = tf.tidy(() => {
        const rgb = tf.tensor4d(pixels, [1, size, size, 3]);
        return tf.stack([
          extractor.loss(rgb, { projectionIndex: 0 }),
          rgbContrast(tf, rgb),
          rgbContrast(tf, tf.avgPool(rgb, 4, 4, "valid")),
        ]);
      });
      try {
        const [loss, contrast, coarseContrast] = await metrics.data();
        samples.push({ age, loss, contrast, coarseContrast });
      } finally {
        metrics.dispose();
      }
    }
    return { size, seed: model.startup.seed, samples };
  } finally {
    runtime.dispose();
  }
}

/** Holds only checkpoint bytes and scores, never live variables or optimizer slots. */
export function createValidatedCheckpointSelector({
  evaluate,
  minContrast,
  minCoarseContrast,
  initial = null,
}) {
  let best = initial;
  return {
    async consider(candidate, { kind, iteration }) {
      const evaluation = await evaluate(candidate.checkpoint);
      const samples = evaluation.samples;
      if (
        samples.length < 2 ||
        samples.some(
          (s) =>
            !Number.isFinite(s.loss) ||
            !Number.isFinite(s.contrast) ||
            !Number.isFinite(s.coarseContrast),
        )
      )
        throw new Error("Checkpoint validation produced invalid metrics.");
      const loss =
        samples.reduce((sum, sample) => sum + sample.loss, 0) / samples.length;
      const collapsed = samples.some(
        (sample) =>
          sample.contrast < minContrast ||
          sample.coarseContrast < minCoarseContrast,
      );
      const validation = { ...evaluation, kind, iteration, loss, collapsed };
      if (
        !best ||
        (best.validation.collapsed && !collapsed) ||
        (best.validation.collapsed === collapsed && loss < best.validation.loss)
      ) {
        best = { ...candidate, validation };
      }
      return best;
    },
    getBest: () => best,
    dispose() {
      best = null;
    },
  };
}
