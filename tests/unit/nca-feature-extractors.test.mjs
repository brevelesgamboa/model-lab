import test from "node:test";
import assert from "node:assert/strict";
import * as tf from "@tensorflow/tfjs";
import { createRandom } from "../../assets/js/models/neural-growth/reference.js";
import {
  createFeatureExtractor,
  prepareMobileNetInput,
  cropFeatureMapBorder,
} from "../../assets/js/training/nca-feature-extractors.js";

for (const engine of ["pyramid-patch-ot", "fast-random-gram"]) {
  test(`${engine} rejects shuffled pixel confetti and retains coarse structure gradients`, async () => {
    await tf.setBackend("cpu");
    const baseline = tf.memory().numTensors;
    const size = 32;
    const pixels = Float32Array.from({ length: size * size * 3 }, (_, i) => {
      const x = Math.floor(i / 3) % size;
      const y = Math.floor(i / (3 * size));
      return 0.6 * Math.sin((2 * Math.PI * (i % 3 === 1 ? y : x)) / size);
    });
    const confetti = pixels.slice();
    const random = createRandom(83);
    for (let i = size * size - 1; i > 0; i -= 1) {
      const j = Math.floor(random() * (i + 1));
      for (let c = 0; c < 3; c += 1) {
        [confetti[i * 3 + c], confetti[j * 3 + c]] = [
          confetti[j * 3 + c],
          confetti[i * 3 + c],
        ];
      }
    }
    const target = tf.tensor4d(pixels, [1, size, size, 3]);
    const extractor = await createFeatureExtractor(tf, target, {
      engine,
      seed: 42,
    });
    try {
      const { coherentLoss, confettiLoss, coarseGradient, direction } = tf.tidy(
        () => {
          const coherent = target.mul(0.9);
          const shuffled = tf.tensor4d(confetti, target.shape);
          const gradient = tf.grad((input) => extractor.loss(input))(
            target.mul(0.7),
          );
          return {
            coherentLoss: extractor.loss(coherent).dataSync()[0],
            confettiLoss: extractor.loss(shuffled).dataSync()[0],
            coarseGradient: tf
              .avgPool(gradient, 4, 4, "valid")
              .abs()
              .max()
              .dataSync()[0],
            direction: gradient.mul(target).sum().dataSync()[0],
          };
        },
      );
      assert.ok(
        confettiLoss > coherentLoss * 2 + 0.05,
        `confetti ${confettiLoss} should materially exceed coherent ${coherentLoss}`,
      );
      assert.ok(
        Number.isFinite(coarseGradient) && coarseGradient > 1e-5,
        `coarse gradient ${coarseGradient} should remain nonzero`,
      );
      assert.ok(
        direction < -1e-3,
        `gradient ${direction} should restore coarse contrast`,
      );
    } finally {
      extractor.dispose();
      target.dispose();
    }
    assert.equal(tf.memory().numTensors, baseline);
  });
}

test("MobileNet input rolls circularly, pads periodically, and crops zero-padded feature borders", async () => {
  await tf.setBackend("cpu");
  const baseline = tf.memory().numTensors;
  tf.tidy(() => {
    const input = tf.tensor4d(
      Array.from({ length: 16 }, (_, i) => i + 1),
      [1, 4, 4, 1],
    );
    const prepared = prepareMobileNetInput(tf, input, {
      pad: 1,
      shiftY: 1,
      shiftX: -1,
    });
    assert.deepEqual(prepared.shape, [1, 6, 6, 1]);
    const values = prepared.dataSync();
    for (let y = 0; y < 6; y += 1) {
      for (let x = 0; x < 6; x += 1) {
        const sourceY = (y - 1 - 1 + 8) % 4;
        const sourceX = (x - 1 + 1 + 8) % 4;
        assert.equal(values[y * 6 + x], sourceY * 4 + sourceX + 1);
      }
    }
    const kernel = tf.ones([3, 3, 1, 1]);
    const features = tf.conv2d(prepared, kernel, 1, "same");
    const cropped = cropFeatureMapBorder(tf, features, {
      pad: 1,
      inputHeight: 4,
      inputWidth: 4,
    });
    assert.deepEqual(cropped.shape, [1, 4, 4, 1]);
    assert.deepEqual(
      Array.from(cropped.dataSync()),
      Array.from(tf.conv2d(prepared, kernel, 1, "valid").dataSync()),
    );

    const upsampled = prepareMobileNetInput(tf, tf.ones([1, 8, 12, 1]), {
      pad: 4,
      upsample: 2,
    });
    const strided = tf.conv2d(upsampled, kernel, 2, "same");
    assert.ok(
      strided.min().dataSync()[0] < 9,
      "CNN feature borders include zero padding",
    );
    const interior = cropFeatureMapBorder(tf, strided, {
      pad: 4,
      inputHeight: 8,
      inputWidth: 12,
      upsample: 2,
    });
    assert.deepEqual(interior.shape, [1, 8, 12, 1]);
    assert.ok(Array.from(interior.dataSync()).every((value) => value === 9));
  });
  assert.equal(tf.memory().numTensors, baseline);
});
