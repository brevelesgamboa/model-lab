import test from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import * as tf from "@tensorflow/tfjs";
import { validateCheckpoint } from "../../assets/js/models/neural-growth/reference.js";
import {
  createFeatureExtractor,
  createMacroStructureLoss,
} from "../../assets/js/training/nca-feature-extractors.js";
import {
  computeCosineLearningRate,
  createNcaTrainer,
  normalizeParameterGradients,
  resolveTvWeight,
  runNcaTrainingSession,
  straightThroughRgbClamp,
} from "../../assets/js/training/nca-trainer.js";

function spottedRgb(size) {
  return tf.tensor4d(
    Float32Array.from({ length: size * size * 3 }, (_, i) => {
      const x = Math.floor(i / 3) % size;
      const y = Math.floor(i / (size * 3));
      const spot = Math.hypot((x % 16) - 7.5, (y % 16) - 7.5) < 4.5;
      return spot ? -0.8 : [0.7, 0.3, -0.3][i % 3];
    }),
    [1, size, size, 3],
  );
}

function patch() {
  return tf.tidy(() => ({
    width: 16,
    height: 16,
    pixels: Float32Array.from(spottedRgb(16).add(1).div(2).dataSync()),
  }));
}

async function shipped(name = "organic-structures/membrane-field") {
  return JSON.parse(
    await readFile(
      new URL(`../../models/neural-growth/${name}.json`, import.meta.url),
      "utf8",
    ),
  );
}

test("straight-through RGB clamp keeps forward colors bounded and supplies corrective saturated gradients", async () => {
  await tf.setBackend("cpu");
  const baseline = tf.memory().numTensors;
  tf.tidy(() => {
    const rgb = tf.tensor1d([-1.6, 0.2, 1.6]);
    const target = tf.tensor1d([-0.5, 0.2, 0.5]);
    assert.deepEqual(Array.from(straightThroughRgbClamp(tf, rgb).dataSync()), [
      -1,
      Math.fround(0.2),
      1,
    ]);
    const gradient = tf
      .grad((input) =>
        straightThroughRgbClamp(tf, input).sub(target).square().mean(),
      )(rgb)
      .dataSync();
    assert.ok(gradient[0] < -0.1, "gradient descent must raise RGB below -1");
    assert.equal(gradient[1], 0);
    assert.ok(gradient[2] > 0.1, "gradient descent must lower RGB above 1");
  });
  assert.equal(tf.memory().numTensors, baseline);
});

test("per-parameter gradient normalization balances unequal norms and handles zero gradients", async () => {
  await tf.setBackend("cpu");
  const baseline = tf.memory().numTensors;
  tf.tidy(() => {
    const normalized = normalizeParameterGradients(tf, {
      first: tf.tensor1d([3, 4]),
      second: tf.tensor1d([300, 400]),
      zero: tf.zeros([2]),
    });
    for (const key of ["first", "second"]) {
      assert.ok(Math.abs(normalized[key].norm().dataSync()[0] - 1) < 1e-6);
      assert.ok(Math.abs(normalized[key].dataSync()[0] - 0.6) < 1e-6);
    }
    assert.deepEqual(Array.from(normalized.zero.dataSync()), [0, 0]);
  });
  assert.equal(tf.memory().numTensors, baseline);
});

test("learning rate holds for half the budget and TV defaults distinguish null from explicit zero", () => {
  for (const step of [0, 100, 200])
    assert.equal(computeCosineLearningRate(step, 400), 0.001);
  assert.ok(Math.abs(computeCosineLearningRate(300, 400) - 0.000575) < 1e-10);
  assert.equal(computeCosineLearningRate(400, 400), 0.00015);
  assert.equal(resolveTvWeight(null, "mobilenet"), 0.002);
  assert.equal(resolveTvWeight(undefined, "pyramid-patch-ot"), 0.0005);
  assert.equal(resolveTvWeight(0, "mobilenet"), 0);
  assert.equal(resolveTvWeight(0.01, "mobilenet"), 0.01);
});

test("macro statistics reject fine sand against a larger spotted reference and restore coarse contrast", async () => {
  await tf.setBackend("cpu");
  const baseline = tf.memory().numTensors;
  const target = spottedRgb(128);
  const macro = createMacroStructureLoss(tf, target);
  try {
    tf.tidy(() => {
      const coherent = spottedRgb(32);
      const mean = target.mean([1, 2], true);
      const sand = tf
        .randomNormal(coherent.shape, 0, 0.035, "float32", 83)
        .add(mean);
      const coherentLoss = macro.loss(coherent).dataSync()[0];
      const sandLoss = macro.loss(sand).dataSync()[0];
      assert.ok(
        coherentLoss < 1e-6,
        `same wavelength should match across sizes: ${coherentLoss}`,
      );
      assert.ok(
        sandLoss > coherentLoss + 0.2,
        `sand must lose coarse contrast: ${sandLoss}`,
      );
      const gradient = tf.grad((input) => macro.loss(input))(coherent.mul(0.7));
      assert.ok(gradient.mul(coherent.sub(mean)).sum().dataSync()[0] < -0.01);
      assert.ok(
        tf.avgPool(gradient, 4, 4, "valid").abs().max().dataSync()[0] > 1e-5,
      );
    });
  } finally {
    macro.dispose();
    target.dispose();
  }
  assert.equal(tf.memory().numTensors, baseline);
});

for (const engine of ["pyramid-patch-ot", "mobilenet", "fast-random-gram"]) {
  test(`${engine} differentiates a small batched prediction against a full 128x128 target`, async () => {
    await tf.setBackend("cpu");
    const baseline = tf.memory().numTensors;
    const target = spottedRgb(128);
    const extractor = await createFeatureExtractor(tf, target, {
      engine,
      sampleSize: 16,
      cacheUrl: "",
      loadLayersModel: async () => {
        const input = tf.input({ shape: [null, null, 3] });
        const first = tf.layers
          .conv2d({
            filters: 3,
            kernelSize: 1,
            activation: "relu",
            name: "conv1_relu",
          })
          .apply(input);
        const last = tf.layers
          .conv2d({
            filters: 4,
            kernelSize: 1,
            strides: 2,
            activation: "relu",
            name: "conv_pw_1_relu",
          })
          .apply(first);
        return tf.model({ inputs: input, outputs: last });
      },
    });
    try {
      tf.tidy(() => {
        const input = tf.concat([spottedRgb(16), spottedRgb(16)], 0).mul(0.8);
        const loss = extractor.loss(input).dataSync()[0];
        const gradient = tf
          .grad((rgb) => extractor.loss(rgb))(input)
          .dataSync();
        assert.ok(Number.isFinite(loss) && loss > 0);
        assert.ok(gradient.every(Number.isFinite));
        assert.ok(gradient.some((value) => Math.abs(value) > 1e-6));
      });
    } finally {
      extractor.dispose();
      target.dispose();
    }
    assert.equal(tf.memory().numTensors, baseline);
  });
}

test("warm starts preserve checkpoint bytes and learned scales, and remain valid after training", async () => {
  await tf.setBackend("cpu");
  const baseline = tf.memory().numTensors;
  for (const name of [
    "organic-structures/membrane-field",
    "custom/bumpy-contours",
  ]) {
    const base = await shipped(name);
    const trainer = await createNcaTrainer(tf, patch(), {
      size: 16,
      engine: "fast-random-gram",
      initialCheckpoint: base,
      poolSize: 2,
      minUnroll: 1,
      maxUnroll: 1,
    });
    try {
      const before = await trainer.checkpoint();
      assert.deepEqual(before.checkpoint.layers, base.layers);
      assert.equal(before.checkpoint.source.initial_checkpoint_id, base.id);
      assert.equal(before.checkpoint.source.initialization, "pretrained-NCA");
      const metrics = await trainer.trainIteration();
      assert.ok(Number.isFinite(metrics.loss));
      const after = await trainer.checkpoint();
      assert.ok(validateCheckpoint(after.checkpoint));
      assert.deepEqual(
        after.checkpoint.layers.map((layer) => layer.scale),
        base.layers.map((layer) => layer.scale),
      );
      const resume = await trainer.exportResumeState();
      assert.equal(resume.baseCheckpointId, base.id);
      assert.deepEqual(
        resume.weightScales,
        base.layers.map((layer) => layer.scale),
      );
      assert.ok(resume.weights.every((layer) => layer.every(Number.isFinite)));
    } finally {
      trainer.dispose();
    }
  }
  await assert.rejects(
    createNcaTrainer(tf, patch(), { size: 16, initialCheckpoint: {} }),
    /Unsupported Texture NCA/,
  );
  assert.equal(tf.memory().numTensors, baseline);
});

test("Continue retains the same Adam instance and moment slots, weights, pool, and cumulative steps", async () => {
  await tf.setBackend("cpu");
  const baseline = tf.memory().numTensors;
  let created = 0;
  const first = await runNcaTrainingSession({
    tf,
    patch: patch(),
    gridSize: 16,
    engine: "fast-random-gram",
    maxIterations: 1,
    initialCheckpoint: await shipped(),
    retainTrainer: true,
    createTrainerImpl: (t, p, options) => {
      created++;
      return createNcaTrainer(t, p, {
        ...options,
        evaluateCheckpoint: async () => ({ samples: [48, 96].map((age) => ({
          age, loss: 1, contrast: 0.2, coarseContrast: 0.1,
        })) }),
        poolSize: 2,
        minUnroll: 1,
        maxUnroll: 1,
      });
    },
  });
  const state = first.trainingState;
  const optimizer = state.trainer.optimizer;
  const slotsBefore = await optimizer.getWeights();
  slotsBefore[0].tensor.dispose(); // getWeights creates only the iteration scalar.
  const momentValues = Array.from(await slotsBefore[1].tensor.data());
  assert.ok(momentValues.some((value) => value !== 0));
  try {
    const continued = await runNcaTrainingSession({
      tf,
      patch: patch(),
      resumeState: first.resumeState,
      trainingState: state,
      extraSteps: 1,
      retainTrainer: true,
      selectBackend: () => assert.fail("Continue must reuse its backend"),
      createTrainerImpl: () => assert.fail("Continue must reuse its trainer"),
    });
    assert.equal(created, 1);
    assert.equal(continued.trainingState, state);
    assert.equal(state.trainer.optimizer, optimizer);
    assert.equal(optimizer.iterations, 2);
    assert.equal(continued.step, 2);
    assert.equal(continued.checkpoint.id, first.checkpoint.id);
    assert.notDeepEqual(
      continued.resumeState.weights,
      first.resumeState.weights,
    );
    assert.notDeepEqual(continued.resumeState.pool, first.resumeState.pool);
    const slotsAfter = await optimizer.getWeights();
    slotsAfter[0].tensor.dispose();
    for (let i = 1; i < slotsBefore.length; i++)
      assert.equal(slotsAfter[i].tensor, slotsBefore[i].tensor);
    assert.notDeepEqual(
      Array.from(await slotsAfter[1].tensor.data()),
      momentValues,
    );
  } finally {
    state.dispose();
    state.dispose();
  }
  assert.equal(tf.memory().numTensors, baseline);
});
