import { test, expect } from "@playwright/test";

test.beforeEach(async ({ page }) => {
  await page.route(/fonts\.(googleapis|gstatic)\.com/, (route) =>
    route.abort(),
  );
  await page.goto("/#experiments");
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
          weights: Array.from(
            { length: 49 * 96 },
            (_, i) => (i * 7 + 80) % 256,
          ),
        },
        {
          shape: [97, 12],
          scale: 2.0,
          weights: Array.from(
            { length: 97 * 12 },
            (_, i) => (i * 5 + 95) % 256,
          ),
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
