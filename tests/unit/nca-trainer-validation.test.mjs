import test from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import * as tf from "@tensorflow/tfjs";
import {
  createRandom,
  createInitialState,
  createSparseLayout,
  referenceStep,
  validateCheckpoint,
} from "../../assets/js/models/neural-growth/reference.js";
import {
  boundPerSampleGradients,
  createNcaTrainer,
  quantizeTensor,
} from "../../assets/js/training/nca-trainer.js";
import { createTargetProjectionBank } from "../../assets/js/training/nca-feature-extractors.js";
import {
  createValidatedCheckpointSelector,
  evaluateQuantizedCheckpoint,
} from "../../assets/js/training/nca-checkpoint-validation.js";

const patch = {
  width: 16,
  height: 16,
  pixels: Float32Array.from({ length: 16 * 16 * 3 }, (_, i) =>
    Math.floor(i / 12) % 2 ? 0.2 : 0.8,
  ),
};
const shipped = async () =>
  JSON.parse(
    await readFile(
      new URL(
        "../../models/neural-growth/organic-structures/membrane-field.json",
        import.meta.url,
      ),
      "utf8",
    ),
  );

test("quant preserves exact uint8 forward output and passes only inward saturated gradients", async () => {
  await tf.setBackend("cpu");
  const baseline = tf.memory().numTensors;
  tf.tidy(() => {
    for (const [range, center] of [
      [4, 127],
      [2, 127],
      [2, 0],
    ]) {
      const input = tf.tensor1d([-2.5, -2, -0.5, 0, 0.5, 2, 2.5]);
      const forward = input
        .div(range)
        .mul(255)
        .add(center)
        .clipByValue(0, 255)
        .add(0.5)
        .floor()
        .sub(center)
        .div(255)
        .mul(range);
      assert.deepEqual(
        quantizeTensor(tf, input, range, center).dataSync(),
        forward.dataSync(),
      );
      for (const direction of [-1, 1]) {
        const gradient = tf.grad((x) =>
          quantizeTensor(tf, x, range, center).sum().mul(direction),
        )(input);
        const expected = Array.from(input.dataSync(), (value) => {
          const inward =
            value < (-center * range) / 255
              ? direction < 0
              : value > ((255 - center) * range) / 255
                ? direction > 0
                : true;
          return inward ? direction : 0;
        });
        assert.deepEqual(
          Array.from(gradient.dataSync(), (v) => v || 0),
          expected,
        );
      }
    }
  });
  assert.equal(tf.memory().numTensors, baseline);
});

test("BPTT guard is a forward identity and clips samples independently without amplifying tiny gradients", async () => {
  await tf.setBackend("cpu");
  const baseline = tf.memory().numTensors;
  tf.tidy(() => {
    const state = tf.tensor2d([
      [1, 2],
      [3, 4],
    ]);
    const incoming = tf.tensor2d([
      [3, 4],
      [1e-12, -2e-12],
    ]);
    assert.deepEqual(
      boundPerSampleGradients(tf, state, 2).dataSync(),
      state.dataSync(),
    );
    const gradient = tf.grad((x) =>
      boundPerSampleGradients(tf, x, 2).mul(incoming).sum(),
    )(state);
    const actual = gradient.arraySync();
    assert.ok(Math.abs(actual[0][0] - 1.2) < 1e-6);
    assert.ok(Math.abs(actual[0][1] - 1.6) < 1e-6);
    assert.deepEqual(actual[1], incoming.arraySync()[1]);
    const alone = tf.grad((x) =>
      boundPerSampleGradients(tf, x, 2)
        .mul(incoming.slice([1, 0], [1, 2]))
        .sum(),
    )(state.slice([1, 0], [1, 2]));
    assert.deepEqual(alone.arraySync()[0], actual[1]);
    assert.deepEqual(
      Array.from(
        tf
          .grad((x) => boundPerSampleGradients(tf, x).mul(0).sum())(state)
          .dataSync(),
      ),
      [0, 0, 0, 0],
    );
  });
  assert.equal(tf.memory().numTensors, baseline);
});

test("hoisted unroll weight preparation keeps zero max byte difference against referenceStep", async () => {
  await tf.setBackend("cpu");
  const baseline = tf.memory().numTensors;
  const trainer = await createNcaTrainer(tf, patch, {
    size: 16,
    poolSize: 2,
    engine: "fast-random-gram",
    initialCheckpoint: await shipped(),
  });
  try {
    const model = validateCheckpoint((await trainer.checkpoint()).checkpoint);
    const random = createRandom(123);
    let oracle = createInitialState(16, 123);
    tf.tidy(() => {
      const prepared = trainer.prepareWeights();
      let state = tf.zeros([1, 16, 16, 12]);
      for (let i = 0; i < 4; i++) {
        const mask = Uint8Array.from({ length: 256 }, () =>
          random() < 0.5 ? 0 : 1,
        );
        state = trainer.step(
          state,
          tf.tensor4d(mask, [1, 16, 16, 1]),
          prepared,
        );
        oracle = referenceStep(oracle, model, 16, mask);
        const bytes = Array.from(state.dataSync(), (v) =>
          Math.max(0, Math.min(255, Math.round((v * 255) / 4 + 127))),
        );
        assert.equal(
          Math.max(...bytes.map((v, index) => Math.abs(v - oracle[index]))),
          0,
        );
      }
    });
  } finally {
    trainer.dispose();
  }
  assert.equal(tf.memory().numTensors, baseline);
});

test("cached target sorts match uncached quantiles, rotate deterministically, and dispose without leaks", async () => {
  await tf.setBackend("cpu");
  const baseline = tf.memory().numTensors;
  let topkCalls = 0;
  const instrumented = {
    ...tf,
    topk(...args) {
      topkCalls++;
      return tf.topk(...args);
    },
  };
  const target = tf.randomNormal([1, 8, 8, 2], 0, 0.4, "float32", 3);
  const bank = createTargetProjectionBank(instrumented, target, {
    sets: 8,
    projections: 3,
    maxSamples: 64,
  });
  assert.equal(topkCalls, 8);
  const frozen = bank.entries.map((entry) =>
    Array.from(entry.sorted.dataSync()),
  );
  const steady = tf.memory().numTensors;
  try {
    for (let index = 0; index < 16; index++) {
      tf.tidy(() => {
        const prediction = target.mul(0.7);
        const entry = bank.entries[index % 8];
        const sort = (rgb) => {
          const projected = tf
            .conv2d(rgb, entry.kernel, 1, "valid")
            .reshape([1, 64, 3])
            .transpose([0, 2, 1])
            .reshape([3, 64]);
          return tf.topk(projected, 64, true).values;
        };
        const uncached = sort(prediction)
          .sub(sort(target))
          .square()
          .mean()
          .dataSync()[0];
        assert.ok(
          Math.abs(bank.loss(prediction, index).dataSync()[0] - uncached) <
            1e-7,
        );
        const before = topkCalls;
        const gradient = tf.grad((rgb) => bank.loss(rgb, index))(prediction);
        assert.equal(
          topkCalls - before,
          2,
          "prediction forward and inverse sort only; no target TopK",
        );
        assert.ok(gradient.dataSync().every(Number.isFinite));
      });
      assert.equal(tf.memory().numTensors, steady);
    }
    assert.deepEqual(
      bank.entries.map((entry) => Array.from(entry.sorted.dataSync())),
      frozen,
    );
  } finally {
    bank.dispose();
    bank.dispose();
    target.dispose();
  }
  assert.equal(tf.memory().numTensors, baseline);
});

function referenceRuntime({ model, size, seed }) {
  let state = createInitialState(size, seed, model.startup);
  const layout = createSparseLayout(size, seed);
  return {
    step(count) {
      for (let i = 0; i < count; i++) {
        const dx = Math.floor(layout.random() * size),
          dy = Math.floor(layout.random() * size);
        const mask = Uint8Array.from({ length: size * size }, (_, cell) =>
          layout.inverse[
            (((Math.floor(cell / size) - dy + size) % size) * size +
              (((cell % size) - dx + size) % size)) *
              4 +
              2
          ]
            ? 1
            : 0,
        );
        state = referenceStep(state, model, size, mask);
      }
    },
    readState: () => state,
    dispose() {},
  };
}

test("fresh-start quantized evaluation repeats both ages without leaking or advancing extractor randomness", async () => {
  await tf.setBackend("cpu");
  const baseline = tf.memory().numTensors;
  const checkpoint = await shipped();
  const calls = [];
  const evaluate = () =>
    evaluateQuantizedCheckpoint(tf, checkpoint, {
      size: 8,
      ages: [4, 8],
      runtimeFactory: referenceRuntime,
      extractor: {
        loss(rgb, options) {
          calls.push(options);
          return rgb.square().mean();
        },
      },
    });
  const first = await evaluate(),
    second = await evaluate();
  assert.deepEqual(first, second);
  assert.deepEqual(
    first.samples.map((s) => s.age),
    [4, 8],
  );
  assert.ok(
    first.samples.every((s) => Number.isFinite(s.loss) && s.contrast > 0),
  );
  assert.ok(calls.every((options) => options.projectionIndex === 0));
  assert.equal(tf.memory().numTensors, baseline);
});

test("validated best/EMA selection leaves live weights, pool, and Adam moments untouched across Continue", async () => {
  await tf.setBackend("cpu");
  const baseline = tf.memory().numTensors;
  let evaluations = 0;
  const trainer = await createNcaTrainer(tf, patch, {
    size: 16,
    poolSize: 2,
    engine: "fast-random-gram",
    minUnroll: 1,
    maxUnroll: 1,
    emaWarmup: 1,
    emaDecay: 0.5,
    evaluateCheckpoint: async (checkpoint) => {
      validateCheckpoint(checkpoint);
      // Deliberately rank the first EMA highest, then make later live weights worse.
      const loss = [0.4, 0.2, 0.5, 0.3][evaluations++];
      return {
        size: 128,
        seed: 7,
        samples: [48, 96].map((age) => ({
          age,
          loss,
          contrast: 0.1,
          coarseContrast: 0.05,
        })),
      };
    },
  });
  try {
    await trainer.trainIteration();
    const before = await trainer.exportResumeState();
    const slots = await trainer.optimizer.getWeights();
    const adamBefore = await Promise.all(
      slots.map(async ({ tensor }) => Array.from(await tensor.data())),
    );
    slots[0].tensor.dispose();
    const selected = await trainer.validatedCheckpoint();
    assert.equal(selected.validation.kind, "ema");
    assert.equal(selected.validation.loss, 0.2);
    assert.equal(selected.checkpoint.source.validation.iteration, 1);
    const after = await trainer.exportResumeState();
    assert.deepEqual(after.weights, before.weights);
    assert.deepEqual(after.pool, before.pool);
    assert.deepEqual(after.emaWeights, before.emaWeights);
    assert.equal(after.iteration, before.iteration);
    const afterSlots = await trainer.optimizer.getWeights();
    assert.deepEqual(
      await Promise.all(
        afterSlots.map(async ({ tensor }) => Array.from(await tensor.data())),
      ),
      adamBefore,
    );
    afterSlots[0].tensor.dispose();
    for (let i = 1; i < slots.length; i++)
      assert.equal(afterSlots[i].tensor, slots[i].tensor);
    await trainer.validatedCheckpoint();
    assert.equal(
      evaluations,
      2,
      "same checkpoint is not redundantly evaluated at completion",
    );
    await trainer.trainIteration();
    const continued = await trainer.validatedCheckpoint();
    assert.equal(trainer.optimizer.iterations, 2);
    assert.equal(continued.training.iteration, 2);
    assert.equal(continued.validation.iteration, 1);
    assert.deepEqual(continued.checkpoint.layers, selected.checkpoint.layers);
    assert.notDeepEqual(
      (await trainer.exportResumeState()).weights,
      before.weights,
    );
  } finally {
    trainer.dispose();
  }
  assert.equal(tf.memory().numTensors, baseline);
});

test("selector rejects collapsed low loss at either age in favor of coherent fresh starts", async () => {
  const selector = createValidatedCheckpointSelector({
    minContrast: 0.015,
    minCoarseContrast: 0.01,
    evaluate: async (checkpoint) => ({ samples: checkpoint.samples }),
  });
  const consider = (loss, contrast, coarseContrast, iteration) =>
    selector.consider(
      {
        checkpoint: {
          samples: [48, 96].map((age) => ({
            age,
            loss,
            contrast,
            coarseContrast: age === 96 ? coarseContrast : 0.05,
          })),
        },
      },
      { kind: "live", iteration },
    );
  await consider(0.01, 0.001, 0.001, 1);
  await consider(0.02, 0.2, 0, 2); // Fine grain without macro contrast is also collapsed.
  const best = await consider(0.3, 0.1, 0.05, 3);
  assert.equal(best.validation.iteration, 3);
  assert.equal(best.validation.collapsed, false);
  selector.dispose();
  assert.equal(selector.getBest(), null);
});
