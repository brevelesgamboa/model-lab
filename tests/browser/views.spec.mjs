import { test, expect } from "@playwright/test";

async function textureImageFile(page) {
  const url = await page.evaluate(() => {
    const canvas = document.createElement("canvas");
    canvas.width = 256;
    canvas.height = 128;
    const context = canvas.getContext("2d");
    context.fillStyle = "#e87060";
    context.fillRect(0, 0, 128, 128);
    context.fillStyle = "#47a8d8";
    context.fillRect(128, 0, 128, 128);
    context.fillStyle = "#ffffff";
    context.fillRect(32, 32, 32, 64);
    context.fillStyle = "#111111";
    context.fillRect(176, 32, 32, 64);
    return canvas.toDataURL("image/png");
  });
  return {
    name: "texture-source.png",
    mimeType: "image/png",
    buffer: Buffer.from(url.split(",")[1], "base64"),
  };
}

function sampleCheckpointFile(id = "imported-texture-01", name = "Imported Mosaic") {
  const payload = {
    format: "latent-field-texture-nca-v1",
    id,
    name,
    startup: {
      seedState: "zeros",
      noiseStd: 0,
      seed: 11,
      gridSize: 64,
      previewSteps: 96,
    },
    layers: [
      {
        shape: [49, 96],
        scale: 1.5,
        weights: Array.from({ length: 49 * 96 }, (_, i) => (i * 5 + 90) % 256),
      },
      {
        shape: [97, 12],
        scale: 2.0,
        weights: Array.from({ length: 97 * 12 }, (_, i) => (i * 3 + 110) % 256),
      },
    ],
  };
  return {
    name: `${id}.json`,
    mimeType: "application/json",
    buffer: Buffer.from(JSON.stringify(payload), "utf8"),
  };
}

test.beforeEach(async ({ page }) => {
  await page.route(/fonts\.(googleapis|gstatic)\.com/, (route) =>
    route.abort(),
  );
  await page.goto("/");
  await expect(page.locator("#render-state")).toHaveText("FRAME READY");
});

test("Saved Runs supports real previews, model filters, restore, export and deletion", async ({
  page,
}) => {
  await page.locator('[data-parameter="scale"] .fine-input').fill("2.4");
  await page.locator("#run-experiment").click();
  await expect(page.locator("#status-message")).toHaveText("Frame saved");
  await page.locator("#model-select").selectOption("chromatic-field");
  await expect(page.locator("#render-state")).toHaveText("FRAME READY");
  await page.locator("#run-experiment").click();
  await expect(page.locator("#archive-runs")).toHaveText("2");
  await page.locator('[data-view="saved"]').click();
  await expect(page.locator(".run-card")).toHaveCount(2);
  await expect(page.locator(".run-card").first()).toBeVisible();
  const preview = page.locator(".run-card__image").first();
  await expect(preview).toBeVisible();
  expect(
    await preview.evaluate(async (image) => {
      await image.decode();
      return image.naturalWidth;
    }),
  ).toBeGreaterThan(0);
  await page.locator("#archive-model-filter").selectOption("folded-fractal");
  await expect(page.locator(".run-card")).toHaveCount(1);
  await expect(page.locator(".run-card h3")).toHaveText("Folded Fractal");
  const download = page.waitForEvent("download");
  await page.locator("#export-csv").click();
  expect((await download).suggestedFilename()).toMatch(/\.csv$/);
  await page
    .locator(".run-card")
    .getByRole("button", { name: "Restore", exact: true })
    .click();
  await expect(page.locator("#view-lab")).toBeVisible();
  await expect(page.locator("#model-select")).toHaveValue("folded-fractal");
  await expect(
    page.locator('[data-parameter="scale"] .fine-input'),
  ).toHaveValue("2.4");
  await page.locator('[data-view="saved"]').click();
  await page.reload();
  await expect(page.locator(".run-card")).toHaveCount(2);
  await page
    .locator(".run-card")
    .first()
    .getByRole("button", { name: "Delete", exact: true })
    .click();
  await expect(page.locator(".run-card")).toHaveCount(1);
  page.once("dialog", (dialog) => dialog.accept());
  await page.locator("#clear-archive").click();
  await expect(page.locator(".archive-empty")).toContainText(
    "No saved runs yet",
  );
  await expect(page.locator("#export-csv")).toBeDisabled();
  await page
    .locator(".archive-empty")
    .getByRole("button", { name: "Open Lab" })
    .click();
  await expect(page.locator("#view-lab")).toBeVisible();
});

test("Texture Trainer uploads, crops with zoom/pan, and configures resolution and engine", async ({
  page,
}) => {
  await page.locator('[data-view="experiments"]').click();
  await expect(page.locator("#experiments-title")).toHaveText("Texture Trainer");
  await expect(page.locator("#trainer-start")).toBeVisible();
  await expect(page.locator("#trainer-stop")).toBeDisabled();
  await expect(page.locator("#trainer-crop-zoom")).toBeDisabled();

  await page.locator("#trainer-start").click();
  await expect(page.locator("#trainer-status")).toContainText(
    "Load a target image",
  );

  await page
    .locator("#trainer-image-upload")
    .setInputFiles(await textureImageFile(page));
  await expect(page.locator("#trainer-patch-meta")).toHaveText(
    "64 × 64 px patch ready",
  );
  await expect(page.locator("#trainer-crop-zoom")).toBeEnabled();
  await expect(page.locator("#trainer-crop-reset")).toBeEnabled();

  const beforePatch = await page
    .locator("#trainer-patch-preview")
    .evaluate((canvas) => canvas.toDataURL());

  const cropCanvas = page.locator("#trainer-crop-canvas");
  const bounds = await cropCanvas.boundingBox();
  await page.mouse.move(
    bounds.x + bounds.width * 0.5,
    bounds.y + bounds.height * 0.5,
  );
  await page.mouse.down();
  await page.mouse.move(
    bounds.x + bounds.width * 0.2,
    bounds.y + bounds.height * 0.5,
    { steps: 8 },
  );
  await page.mouse.up();
  await page.locator("#trainer-crop-zoom").fill("2.5");
  await expect(page.locator("#trainer-crop-zoom-output")).toHaveText("2.50×");
  const afterPatch = await page
    .locator("#trainer-patch-preview")
    .evaluate((canvas) => canvas.toDataURL());
  expect(afterPatch).not.toBe(beforePatch);

  await page.locator("#trainer-grid-size").selectOption("96");
  await expect(page.locator("#trainer-patch-meta")).toHaveText(
    "96 × 96 px patch ready",
  );
  await expect(page.locator("#trainer-stat-grid")).toHaveText("96 × 96");

  await page.locator("#trainer-loss-engine").selectOption("mobilenet");
  await expect(page.locator("#trainer-engine-note")).toContainText(
    "Google's public TF.js CDN",
  );
  await expect(page.locator("#trainer-stat-engine")).toHaveText(
    "Perceptual CNN (MobileNet)",
  );
  await page.locator("#trainer-loss-engine").selectOption("fast-random-gram");
  await expect(page.locator("#trainer-stat-engine")).toHaveText(
    "Fast Random Gram",
  );
  await page.locator("#trainer-loss-engine").selectOption("pyramid-patch-ot");

  await page.locator("#trainer-model-name").fill("Woven Cobalt");
  await page.locator("#trainer-start").click();
  await expect(page.locator("#trainer-status")).toContainText("Phase 2");
  await expect(page.locator("#trainer-stat-status")).toHaveText(
    "Patch ready (Phase 1)",
  );
});

test("Texture Trainer imports, persists in IndexedDB, exports, opens in Lab, and deletes checkpoints", async ({
  page,
}) => {
  await page.locator('[data-view="experiments"]').click();
  await expect(page.locator("#trainer-open-lab")).toBeDisabled();
  await expect(page.locator("#trainer-export-json")).toBeDisabled();

  await page.locator("#trainer-import-json").setInputFiles({
    name: "corrupt.json",
    mimeType: "application/json",
    buffer: Buffer.from("{bad json", "utf8"),
  });
  await expect(page.locator("#trainer-status")).toContainText("Import failed");
  await expect(page.locator("#trainer-checkpoints-count")).toHaveText(
    "0 saved",
  );

  await page
    .locator("#trainer-import-json")
    .setInputFiles(sampleCheckpointFile());
  await expect(page.locator("#trainer-checkpoints-count")).toHaveText(
    "1 saved",
  );
  await expect(page.locator(".trainer-checkpoint-card")).toHaveCount(1);
  await expect(page.locator(".trainer-checkpoint-card")).toContainText(
    "Imported Mosaic",
  );
  await expect(page.locator("#trainer-export-json")).toBeEnabled();
  await expect(page.locator("#trainer-open-lab")).toBeEnabled();

  const download = page.waitForEvent("download");
  await page.locator("#trainer-export-json").click();
  expect((await download).suggestedFilename()).toMatch(/\.json$/);

  await page.reload();
  await page.locator('[data-view="experiments"]').click();
  await expect(page.locator(".trainer-checkpoint-card")).toHaveCount(1);
  await expect(page.locator("#trainer-open-lab")).toBeEnabled();

  await page.locator("#trainer-open-lab").click();
  await expect(page.locator("#view-lab")).toBeVisible();
  await expect(page.locator("#model-select")).toHaveValue("neural-growth");
  await expect(page.getByLabel("PATTERN", { exact: true })).toHaveValue(
    "custom:imported-texture-01",
  );
  await expect(page.locator("#step-growth")).toBeEnabled();

  await page.locator('[data-view="experiments"]').click();
  await page
    .locator(".trainer-checkpoint-card")
    .getByRole("button", { name: "Delete", exact: true })
    .click();
  await expect(page.locator(".trainer-checkpoint-card")).toHaveCount(0);
  await expect(page.locator("#trainer-checkpoints-count")).toHaveText(
    "0 saved",
  );
  await expect(page.locator("#trainer-open-lab")).toBeDisabled();
});

test("Wikimedia Commons search loads open-license texture into Texture Trainer cropper", async ({
  page,
}) => {
  await page.locator('[data-view="experiments"]').click();
  await page.locator("#dataset-library > summary").click();
  await expect(page.locator("#dataset-library")).toHaveAttribute("open", "");
  await expect(page.locator("#commons-search-input")).toBeVisible();
  await page.route("https://commons.wikimedia.org/w/api.php?*", (route) =>
    route.fulfill({
      json: {
        query: {
          pages: [
            {
              pageid: 1,
              title: "File:Test texture",
              imageinfo: [
                {
                  mime: "image/png",
                  url: "https://example.test/texture.png",
                  thumburl: "https://example.test/texture.png",
                  descriptionurl: "https://example.test/source",
                  width: 256,
                  height: 128,
                  extmetadata: {
                    LicenseShortName: { value: "CC0" },
                    Artist: { value: "Test author" },
                  },
                },
              ],
            },
          ],
        },
      },
    }),
  );
  const file = await textureImageFile(page);
  await page.route("https://example.test/texture.png", (route) =>
    route.fulfill({ contentType: "image/png", body: file.buffer }),
  );
  await page.locator("#commons-search-button").click();
  await expect(page.locator(".commons-card")).toHaveCount(1);
  await expect(page.locator(".commons-card")).toContainText("CC0");
  await page
    .locator(".commons-card")
    .getByRole("button", { name: "Use image" })
    .click();
  await expect(page.locator("#trainer-patch-meta")).toHaveText(
    "64 × 64 px patch ready",
  );
  await expect(page.locator("#trainer-crop-zoom")).toBeEnabled();
});

test("About has useful model cards and working Lab links", async ({ page }) => {
  await page.locator('[data-view="about"]').click();
  await expect(page.locator(".about-card")).toHaveCount(8);
  await expect(
    page.locator(
      "#view-about code, #view-about .panel-code, #view-about .eyebrow",
    ),
  ).toHaveCount(0);
  for (const id of ["chromatic-field", "folded-fractal", "fractal-functions"]) {
    await page.locator(`[data-open-model="${id}"]`).click();
    await expect(page.locator("#view-lab")).toBeVisible();
    await expect(page.locator("#model-select")).toHaveValue(id);
    await page.locator('[data-view="about"]').click();
  }
  await page
    .locator(".about-card")
    .getByRole("link", { name: "Open Texture Trainer" })
    .click();
  await expect(page.locator("#view-experiments")).toBeVisible();
});

for (const width of [360, 900, 1440]) {
  test(`restored views fit and scroll at ${width}px`, async ({ page }) => {
    await page.setViewportSize({ width, height: 900 });
    for (const view of ["saved", "experiments", "about"]) {
      await page.locator(`[data-view="${view}"]`).click();
      const panel = page.locator(`#view-${view}`);
      await expect(panel).toBeVisible();
      const fits = await panel.evaluate(
        (element) => element.scrollWidth <= element.clientWidth + 1,
      );
      expect(fits).toBe(true);
      await expect(page.locator(`[data-view="${view}"]`)).toHaveAttribute(
        "aria-current",
        "page",
      );
    }
  });
}

test("tab links keep early clicks while the app is loading", async ({
  page,
}) => {
  let release;
  const gate = new Promise((resolve) => {
    release = resolve;
  });
  await page.route("**/assets/js/app.js", async (route) => {
    await gate;
    await route.continue();
  });
  await page.reload();
  await page.locator('[data-view="experiments"]').click();
  await expect(page).toHaveURL(/#experiments$/);
  release();
  await expect(page.locator("#view-experiments")).toBeVisible();
  await expect(page.locator("#trainer-start")).toBeVisible();
});
