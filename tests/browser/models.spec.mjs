import { test, expect } from "@playwright/test";

test.beforeEach(async ({ page }) => {
  await page.route(/fonts\.(googleapis|gstatic)\.com/, (route) =>
    route.abort(),
  );
  await page.goto("/#experiments");
});

test("DigiFace executes the bundled decoder with WASM fallback", async ({
  page,
  request,
}) => {
  test.setTimeout(120_000);
  for (const [asset, expected] of [
    ["/LICENSE", "MIT License"],
    ["/licenses/digiface-decoder-research.txt", "non-commercial research only"],
    ["/models/digiface/NOTICE.txt", "DIGIFACE MODEL NOTICE"],
  ]) {
    const response = await request.get(asset);
    expect(response).toBeOK();
    expect(response.headers()["content-type"]).toContain("text/plain");
    expect(await response.text()).toContain(expected);
  }
  const result = await page.evaluate(async () => {
    const { DigiFaceVaeModel } =
      await import("/assets/js/models/digiface-vae.js");
    const { defaultParameters } =
      await import("/assets/js/core/model-contract.js");
    const model = new DigiFaceVaeModel();
    const canvas = document.createElement("canvas");
    canvas.width = canvas.height = 128;
    const checked = await model.selfCheck();
    const frame = await model.render(canvas, defaultParameters(model));
    await model.dispose();
    return { checked, state: frame.modelMetrics.modelState };
  });
  expect(result.checked.outputShape).toEqual([1, 3, 112, 112]);
  expect(result.state).toBe("READY");
});

test("custom NCA checkpoint persists in IndexedDB and runs in WebGL2 Neural Growth", async ({
  page,
}) => {
  test.setTimeout(60_000);
  const result = await page.evaluate(async () => {
    const {
      saveCheckpoint,
      getCheckpoint,
      deleteCheckpoint,
      exportCheckpointJson,
      importCheckpointJson,
    } = await import("/assets/js/core/nca-trainer-store.js");
    const { NeuralGrowthModel } =
      await import("/assets/js/models/neural-growth.js");
    const { defaultParameters } =
      await import("/assets/js/core/model-contract.js");
    const raw = {
      format: "latent-field-texture-nca-v1",
      id: "browser-custom-nca",
      name: "Browser Custom NCA",
      startup: {
        seedState: "noise",
        noiseStd: 0.05,
        seed: 9,
        gridSize: 64,
        previewSteps: 96,
      },
      layers: [
        {
          shape: [49, 96],
          scale: 1.5,
          weights: Array.from({ length: 49 * 96 }, (_, i) => (i * 7 + 80) % 256),
        },
        {
          shape: [97, 12],
          scale: 2.0,
          weights: Array.from({ length: 97 * 12 }, (_, i) => (i * 5 + 95) % 256),
        },
      ],
    };
    const roundTripped = importCheckpointJson(exportCheckpointJson(raw));
    await saveCheckpoint({
      id: roundTripped.id,
      name: roundTripped.name,
      checkpoint: roundTripped,
      engine: "pyramid-patch-ot",
      gridSize: 64,
    });
    const stored = await getCheckpoint("browser-custom-nca");
    const growth = new NeuralGrowthModel();
    const patternId = growth.registerCustomCheckpoint(stored);
    const canvas = document.createElement("canvas");
    canvas.width = canvas.height = 128;
    const params = { ...defaultParameters(growth), pattern: patternId };
    const frame = await growth.render(canvas, params, 0);
    growth.step();
    const steps = growth.getStats()?.steps || 0;
    growth.dispose();
    await deleteCheckpoint("browser-custom-nca");
    return {
      status: frame?.status,
      pattern: frame?.modelMetrics?.pattern,
      steps,
    };
  });
  expect(result.status).toBe("ready");
  expect(result.pattern).toBe("custom:browser-custom-nca");
  expect(result.steps).toBe(1);
});

test("Inception graph gradients, ascent, and checkpoint resume remain connected", async ({
  page,
}) => {
  test.setTimeout(240_000);
  const result = await page.evaluate(async () => {
    const { InceptionDreamModel } =
      await import("/assets/js/models/inception-dream.js");
    const { defaultParameters } =
      await import("/assets/js/core/model-contract.js");
    const model = new InceptionDreamModel();
    await model.ensureModel();
    const layers = model.resolveTargetNodes();
    const tf = globalThis.tf;
    model.workingWidth = model.workingHeight = 128;
    model.sourceTensor = tf.randomUniform(
      [1, 128, 128, 3],
      0,
      1,
      "float32",
      42,
    );
    model.sourceLoaded = true;
    model.parameters = {
      ...defaultParameters(model),
      pipelineMode: "multi_octave_preview",
      octaveCount: 3,
      stepsPerOctave: 10,
    };
    model.synchronizeDreamConfiguration(model.parameters);
    model.mode = "dream";
    model.clockEnabled = true;
    const tensorsBefore = tf.memory().numTensors;
    const originalNextFrame = tf.nextFrame;
    // Stop after one real gradient step; no graph or gradient math is mocked.
    tf.nextFrame = async () => {
      model.stop();
    };
    model.start();
    await model.waitForIdle();
    tf.nextFrame = originalNextFrame;
    const checkpoint = model.octaveCheckpoint;
    const firstStep = model.stepCount;
    const retained = Boolean(checkpoint) && checkpoint.nextStep === 2;
    tf.nextFrame = async () => {
      model.stop();
    };
    model.start();
    await model.waitForIdle();
    tf.nextFrame = originalNextFrame;
    const resumedStep = model.stepCount;
    const extraTensors = tf.memory().numTensors - tensorsBefore;
    await model.dispose();
    return { layers, firstStep, retained, resumedStep, extraTensors };
  });
  expect(result.layers).toHaveLength(2);
  expect(result.layers.every((node) => node.endsWith("/concat"))).toBe(true);
  expect(result.firstStep).toBe(1);
  expect(result.retained).toBe(true);
  expect(result.resumedStep).toBe(2);
  expect(result.extraTensors).toBeLessThanOrEqual(2);
});
