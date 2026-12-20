import { once } from "node:events";
import { readFile } from "node:fs/promises";
import path from "node:path";
import { test, expect } from "@playwright/test";
import { createStaticServer } from "../../server.mjs";

async function textureImageFile(page, width = 256, height = 128) {
  const url = await page.evaluate(
    ([w, h]) => {
      const canvas = document.createElement("canvas");
      canvas.width = w;
      canvas.height = h;
      const context = canvas.getContext("2d");
      context.fillStyle = "#e87060";
      context.fillRect(0, 0, w / 2, h);
      context.fillStyle = "#47a8d8";
      context.fillRect(w / 2, 0, w / 2, h);
      context.fillStyle = "#ffffff";
      context.fillRect(w * 0.125, h * 0.25, w * 0.125, h * 0.5);
      context.fillStyle = "#111111";
      context.fillRect(w * 0.6875, h * 0.25, w * 0.125, h * 0.5);
      return canvas.toDataURL("image/png");
    },
    [width, height],
  );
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
  test.setTimeout(75_000);
  await expect(page.locator("#trainer-stop")).toBeDisabled();
  await expect(page.locator("#trainer-continue")).toBeDisabled();
  await expect(page.locator("#trainer-grid-size")).toHaveValue("32");
  await expect(page.locator("#trainer-grid-size option")).toHaveCount(2);
  await expect(page.locator("#trainer-step-budget")).toHaveValue("250");
  await expect(page.locator("#trainer-starting-weights")).toHaveValue("membrane-field");
  await expect(page.locator("#trainer-starting-weights option")).toHaveCount(4);
  await page.locator("#trainer-step-budget").selectOption("150");
  await expect(page.locator("#trainer-download-script")).toHaveAttribute(
    "download",
    "train_texture_nca.py",
  );
  await expect(page.locator("#trainer-download-script")).toHaveAttribute(
    "href",
    "./assets/downloads/train_texture_nca.py",
  );
  await expect(page.locator("#trainer-offline-cli")).toContainText(
    "pip install torch torchvision pillow numpy",
  );
  await expect(page.locator("#trainer-offline-cli")).toContainText(
    "python train_texture_nca.py --target texture.png --out custom.json",
  );
  await page.context().grantPermissions(["clipboard-read", "clipboard-write"]);
  await expect(page.locator(".trainer-offline-card")).toContainText("ROCm PyTorch wheels");
  await expect(page.locator(".trainer-offline-card")).toContainText("--amd-gfx-override 10.3.0");
  await page.locator("#trainer-copy-cli").click();
  await expect(page.locator("#trainer-copy-cli")).toHaveText("Copied!");
  const copiedText = await page.evaluate(() => navigator.clipboard.readText());
  expect(copiedText).toContain("python train_texture_nca.py --target texture.png --out custom.json");
  expect(copiedText).toContain("--device rocm");
  expect(copiedText).toContain("--amd-gfx-override 10.3.0");

  const distServer = await createStaticServer(path.resolve("dist"));
  distServer.listen(0, "127.0.0.1");
  await once(distServer, "listening");
  try {
    const scriptUrl = `http://127.0.0.1:${distServer.address().port}/assets/downloads/train_texture_nca.py`;
    const scriptResponse = await page.request.get(scriptUrl);
    expect(scriptResponse.status()).toBe(200);
    expect(await scriptResponse.text()).toContain("latent-field-texture-nca-v1");
  } finally {
    distServer.closeAllConnections();
    await new Promise((resolve) => distServer.close(resolve));
  }
  await expect(page.locator("#trainer-crop-zoom")).toBeDisabled();

  await page.locator("#trainer-start").click();
  await expect(page.locator("#trainer-status")).toContainText(
    "Load a target image",
  );

  await page
    .locator("#trainer-image-upload")
    .setInputFiles(await textureImageFile(page, 2400, 1200));
  await expect(page.locator("#trainer-source-meta")).toHaveText(
    "texture-source.png (2400 × 1200 px)",
  );
  await expect(page.locator("#trainer-patch-meta")).toHaveText(
    "128 × 128 px patch ready",
  );
  await expect(page.locator("#trainer-crop-zoom")).toBeEnabled();
  await expect(page.locator("#trainer-crop-reset")).toBeEnabled();

  const beforePatch = await page
    .locator("#trainer-patch-preview")
    .evaluate((canvas) => canvas.toDataURL());

  await page.locator("#trainer-crop-zoom").fill("2.5");
  await expect(page.locator("#trainer-crop-zoom-output")).toHaveText("2.50×");

  const cropCanvas = page.locator("#trainer-crop-canvas");
  const bounds = await cropCanvas.boundingBox();
  await page.mouse.move(
    bounds.x + bounds.width * 0.5,
    bounds.y + bounds.height * 0.5,
  );
  await page.mouse.down();
  // Pan aggressively down-right so crop moves to the top-left border (sx=0, sy=0).
  await page.mouse.move(
    bounds.x + bounds.width * 1.5,
    bounds.y + bounds.height * 1.5,
    { steps: 8 },
  );
  await page.mouse.up();

  // Verify zero black border strip appears along top or bottom rows inside the crop viewport.
  const edgeLuminance = await cropCanvas.evaluate((canvas) => {
    const ctx = canvas.getContext("2d");
    const top = ctx.getImageData(128, 3, 1, 1).data;
    const bottom = ctx.getImageData(128, 252, 1, 1).data;
    return {
      topMax: Math.max(top[0], top[1], top[2]),
      bottomMax: Math.max(bottom[0], bottom[1], bottom[2]),
    };
  });
  expect(edgeLuminance.topMax).toBeGreaterThan(80);
  expect(edgeLuminance.bottomMax).toBeGreaterThan(80);

  const afterPatch = await page
    .locator("#trainer-patch-preview")
    .evaluate((canvas) => canvas.toDataURL());
  expect(afterPatch).not.toBe(beforePatch);

  await page.locator("#trainer-grid-size").selectOption("48");
  await expect(page.locator("#trainer-patch-meta")).toHaveText(
    "128 × 128 px patch ready",
  );
  await expect(page.locator("#trainer-stat-grid")).toHaveText("48 × 48");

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
  await page.locator("#trainer-grid-size").selectOption("48");
  await expect(page.locator("#trainer-stat-grid")).toHaveText("48 × 48");
  await page.locator("#trainer-grid-size").selectOption("32");
  await expect(page.locator("#trainer-stat-grid")).toHaveText("32 × 32");
  await expect(page.locator("#trainer-pause")).toBeDisabled();

  await page.locator("#trainer-start").click();
  await expect(page.locator("#trainer-pause")).toBeEnabled();
  await expect(page.locator("#trainer-stop")).toBeEnabled();
  await expect(page.locator("#trainer-starting-weights")).toBeDisabled();

  await expect
    .poll(async () => Number(await page.locator("#trainer-stat-step").textContent()), {
      timeout: 30_000,
    })
    .toBeGreaterThanOrEqual(1);
  await expect(page.locator("#trainer-stat-backend")).not.toHaveText("Standby");
  await expect(page.locator("#trainer-stat-step-ms")).toContainText("ms");

  // Pause & Resume lifecycle
  await page.locator("#trainer-pause").click();
  await expect(page.locator("#trainer-pause")).toHaveText("Resume");
  await expect(page.locator("#trainer-stat-status")).toHaveText("Paused");
  await page.locator("#trainer-pause").click();
  await expect(page.locator("#trainer-pause")).toHaveText("Pause");

  // Stop saves checkpoint + updates live preview + enables Open in Lab
  await page.locator("#trainer-stop").click();
  await expect(page.locator("#trainer-stop")).toBeDisabled({ timeout: 20_000 });
  await expect(page.locator("#trainer-pause")).toBeDisabled();
  await expect(page.locator("#trainer-continue")).toBeEnabled({ timeout: 30_000 });
  await expect(page.locator(".trainer-checkpoint-card")).toHaveCount(1);
  await expect(page.locator(".trainer-checkpoint-card")).toContainText(
    "Woven Cobalt",
  );
  await expect(page.locator("#trainer-open-lab")).toBeEnabled();
  await expect(page.locator("#trainer-continue")).toBeEnabled();
  const previewUrl = await page.locator("#trainer-live-preview").evaluate((canvas) => canvas.toDataURL());
  await expect(page.locator(".trainer-checkpoint-thumb")).toHaveAttribute("src", previewUrl);
  await expect(page.locator(".trainer-checkpoint-reference")).toBeVisible();
  const firstStep = Number(await page.locator("#trainer-stat-step").textContent());
  await page.locator("#trainer-continue").click();
  await expect(page.locator("#trainer-continue")).toBeDisabled();
  await expect.poll(async () => Number(await page.locator("#trainer-stat-step").textContent()), {
    timeout: 30_000,
  }).toBeGreaterThan(firstStep);
  await page.locator("#trainer-stop").click();
  await expect(page.locator("#trainer-continue")).toBeEnabled({ timeout: 20_000 });
  await expect(page.locator(".trainer-checkpoint-card")).toHaveCount(1);

  // Open trained checkpoint directly in Lab -> Neural Growth
  await page.locator("#trainer-open-lab").click();
  await expect(page.locator("#view-lab")).toBeVisible();
  await expect(page.locator("#model-select")).toHaveValue("neural-growth");
  await expect(page.getByLabel("PATTERN", { exact: true })).toHaveValue(
    /^custom:woven-cobalt-/,
  );
  await expect(page.locator("#step-growth")).toBeEnabled();
});

test("Texture Trainer surfaces clean offline error for MobileNet feature extractor", async ({
  page,
}) => {
  await page.route("https://storage.googleapis.com/**", (route) =>
    route.abort("failed"),
  );
  await page.locator('[data-view="experiments"]').click();
  await page
    .locator("#trainer-image-upload")
    .setInputFiles(await textureImageFile(page, 256, 256));
  await page.locator("#trainer-grid-size").selectOption("48");
  await page.locator("#trainer-loss-engine").selectOption("mobilenet");
  await page.locator("#trainer-start").click();
  await expect(page.locator("#trainer-stat-status")).toHaveText("Error", {
    timeout: 15_000,
  });
  await expect(page.locator("#trainer-status")).toContainText(
    "Could not download MobileNetV1",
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
  await expect(page.locator(".trainer-checkpoint-thumb")).toHaveAttribute("alt", "Imported Mosaic Lab preview");
  expect(await page.locator(".trainer-checkpoint-thumb").evaluate(async (image) => {
    await image.decode();
    return image.naturalWidth;
  })).toBe(128);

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

test("Wikimedia Commons search upgrades selected texture to full resolution and falls back safely", async ({
  page,
}) => {
  await page.locator('[data-view="experiments"]').click();
  await page.locator("#dataset-library > summary").click();
  await expect(page.locator("#dataset-library")).toHaveAttribute("open", "");
  await expect(page.locator("#commons-search-input")).toBeVisible();

  const thumbFile = await textureImageFile(page, 420, 210);
  const fullFile = await textureImageFile(page, 1800, 900);
  const renditionFile = await textureImageFile(page, 1920, 960);

  await page.route("https://commons.wikimedia.org/w/api.php?*", (route) => {
    const url = new URL(route.request().url());
    if (url.searchParams.get("titles") === "File:Giant_scan.tif") {
      return route.fulfill({
        json: {
          query: {
            pages: [
              {
                pageid: 2,
                title: "File:Giant_scan.tif",
                imageinfo: [
                  {
                    thumburl: "https://example.test/rendition-1920.png",
                    url: "https://example.test/giant.tif",
                  },
                ],
              },
            ],
          },
        },
      });
    }
    return route.fulfill({
      json: {
        query: {
          pages: [
            {
              pageid: 1,
              title: "File:Direct_texture.png",
              imageinfo: [
                {
                  mime: "image/png",
                  url: "https://example.test/full-texture.png",
                  thumburl: "https://example.test/thumb-420.png",
                  descriptionurl: "https://example.test/source-1",
                  width: 1800,
                  height: 900,
                  size: 650000,
                  extmetadata: {
                    LicenseShortName: { value: "CC0" },
                    Artist: { value: "Test author" },
                  },
                },
              ],
            },
            {
              pageid: 2,
              title: "File:Giant_scan.tif",
              imageinfo: [
                {
                  mime: "image/tiff",
                  url: "https://example.test/giant.tif",
                  thumburl: "https://example.test/thumb-tiff.png",
                  descriptionurl: "https://example.test/source-2",
                  width: 6000,
                  height: 3000,
                  size: 18 * 1024 * 1024,
                  extmetadata: {
                    LicenseShortName: { value: "CC0" },
                    Artist: { value: "Archive author" },
                  },
                },
              ],
            },
            {
              pageid: 3,
              title: "File:Broken_highres.png",
              imageinfo: [
                {
                  mime: "image/png",
                  url: "https://example.test/broken-full.png",
                  thumburl: "https://example.test/broken-thumb.png",
                  descriptionurl: "https://example.test/source-3",
                  width: 1600,
                  height: 800,
                  size: 400000,
                  extmetadata: {
                    LicenseShortName: { value: "CC0" },
                    Artist: { value: "Fallback author" },
                  },
                },
              ],
            },
          ],
        },
      },
    });
  });

  const corsHeaders = { "access-control-allow-origin": "*" };
  await page.route("https://example.test/thumb-420.png", (route) =>
    route.fulfill({
      contentType: "image/png",
      headers: corsHeaders,
      body: thumbFile.buffer,
    }),
  );
  await page.route("https://example.test/thumb-tiff.png", (route) =>
    route.fulfill({
      contentType: "image/png",
      headers: corsHeaders,
      body: thumbFile.buffer,
    }),
  );
  await page.route("https://example.test/broken-thumb.png", (route) =>
    route.fulfill({
      contentType: "image/png",
      headers: corsHeaders,
      body: thumbFile.buffer,
    }),
  );
  await page.route("https://example.test/broken-full.png", (route) =>
    route.abort("failed"),
  );
  await page.route("https://example.test/full-texture.png", (route) =>
    route.fulfill({
      contentType: "image/png",
      headers: corsHeaders,
      body: fullFile.buffer,
    }),
  );
  await page.route("https://example.test/rendition-1920.png", (route) =>
    route.fulfill({
      contentType: "image/png",
      headers: corsHeaders,
      body: renditionFile.buffer,
    }),
  );

  await page.locator("#commons-search-button").click();
  await expect(page.locator(".commons-card")).toHaveCount(3);
  await expect(page.locator(".commons-card").first()).toContainText("CC0");

  // 1) Web-safe format loads full 1800x900 original directly.
  await page
    .locator(".commons-card")
    .nth(0)
    .getByRole("button", { name: "Use image" })
    .click();
  await expect(page.locator("#trainer-source-meta")).toHaveText(
    "Direct_texture.png (1800 × 900 px)",
  );
  await expect(page.locator("#trainer-patch-meta")).toHaveText(
    "128 × 128 px patch ready",
  );

  // 2) TIFF format queries 1920px rendition via Action API.
  await page
    .locator(".commons-card")
    .nth(1)
    .getByRole("button", { name: "Use image" })
    .click();
  await expect(page.locator("#trainer-source-meta")).toHaveText(
    "Giant_scan.tif (1920 × 960 px)",
  );

  // 3) If high-res load fails, controller falls back cleanly to search thumbnail.
  await page
    .locator(".commons-card")
    .nth(2)
    .getByRole("button", { name: "Use image" })
    .click();
  await expect(page.locator("#trainer-source-meta")).toHaveText(
    "Broken_highres.png (420 × 210 px · thumbnail fallback)",
  );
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

test("Texture Trainer local workbench crops, stops, exports, and imports into Lab", async ({ page }, testInfo) => {
  const url = process.env.OFFLINE_TRAINER_UI_URL;
  test.skip(!url, "Set OFFLINE_TRAINER_UI_URL to smoke-test the optional Python workbench");
  test.setTimeout(90_000);
  const errors = [];
  page.on("pageerror", (error) => errors.push(error.message));
  await page.goto(url);
  await expect(page.locator("#accelerator")).toContainText("CPU");
  await expect(page.locator("#training_mode")).toHaveValue("bounded-float");
  await page.locator("#targetFile").setInputFiles(await textureImageFile(page));
  await expect(page.locator("#cropMeta")).toContainText("256 × 128");
  await page.locator("#cropSize").evaluate((input) => {
    input.value = "0.6";
    input.dispatchEvent(new Event("input", { bubbles: true }));
  });
  await expect(page.locator("#cropMeta")).toContainText("size 0.600");
  const beforeDrag = await page.locator("#cropMeta").textContent();
  const box = await page.locator("#cropCanvas").boundingBox();
  await page.mouse.move(box.x + box.width * 0.5, box.y + box.height * 0.5);
  await page.mouse.down();
  await page.mouse.move(box.x + box.width * 0.6, box.y + box.height * 0.55);
  await page.mouse.up();
  await expect(page.locator("#cropMeta")).not.toHaveText(beforeDrag);
  await page.locator("#steps").fill("50");
  await page.locator("#size").fill("32");
  await page.locator("#unroll_min").fill("2");
  await page.locator("#unroll_max").fill("2");
  await page.locator("summary").click();
  await page.locator("#batch_size").fill("2");
  await page.locator("#pool_size").fill("4");
  await page.locator("#preview_interval").fill("1");
  await page.locator("#name").fill("Local UI Browser Smoke");
  await page.locator("#vgg_weights").selectOption("none");
  await page.locator("#vgg_layer_weights").fill("1,2,1,0,0");
  await page.locator("#vgg_padding").selectOption("reflect");
  await page.locator("#rgb_overflow_weight").fill("0.02");
  await page.locator("#rgb_mean_weight").fill("0.1");
  await expect(page.locator("#preview_target")).toHaveAttribute("src", /^data:image\/png;base64,/);
  await page.locator("#start").click();
  await expect(page.locator("#stop")).toBeEnabled();
  await expect(page.locator("#start")).toBeDisabled();
  await page.locator("#stop").click();
  await expect(page.locator("#runState")).toHaveText("Done", { timeout: 60_000 });
  await expect(page.locator("#notice")).toBeEmpty();
  for (const key of ["target", "pool", "rollout_float", "rollout_quant"]) {
    await expect(page.locator(`#preview_${key}`)).toHaveAttribute("src", /^data:image\/png;base64,/);
  }
  await expect(page.locator("#stats_layer2")).toContainText("range used");
  const [download] = await Promise.all([
    page.waitForEvent("download"),
    page.locator("#download").click(),
  ]);
  const checkpoint = JSON.parse(await readFile(await download.path(), "utf8"));
  expect(checkpoint.format).toBe("latent-field-texture-nca-v1");
  expect(checkpoint.name).toBe("Local UI Browser Smoke");
  expect(checkpoint.source.quantization).toBe("RGBA8-STE");
  expect(checkpoint.source.training_mode).toBe("bounded-float");
  expect(checkpoint.source.vgg_layer_weights).toEqual([1, 2, 1, 0, 0]);
  expect(checkpoint.source.vgg_padding).toBe("reflect");
  expect(checkpoint.source.rgb_overflow_weight).toBe(0.02);
  expect(checkpoint.source.rgb_mean_weight).toBe(0.1);
  expect(errors).toEqual([]);
  await page.screenshot({ path: testInfo.outputPath("offline-workbench.png"), fullPage: true });
  await page.goto("/");
  await expect(page.locator("#render-state")).toHaveText("FRAME READY");
  await page.locator('[data-view="experiments"]').click();
  await page.locator("#trainer-import-json").setInputFiles({
    name: "offline-workbench.json",
    mimeType: "application/json",
    buffer: Buffer.from(JSON.stringify(checkpoint), "utf8"),
  });
  await expect(page.locator(".trainer-checkpoint-card")).toContainText(checkpoint.name);
  expect(await page.locator(".trainer-checkpoint-thumb").evaluate(async (image) => {
    await image.decode();
    return image.naturalWidth;
  })).toBe(checkpoint.startup.gridSize);
  const exported = page.waitForEvent("download");
  await page.locator("#trainer-export-json").click();
  const roundtrip = JSON.parse(await readFile(await (await exported).path(), "utf8"));
  expect(roundtrip.layers).toEqual(checkpoint.layers);
  expect(roundtrip.startup).toEqual(checkpoint.startup);
  await page.locator("#trainer-open-lab").click();
  await expect(page.locator("#view-lab")).toBeVisible();
  await expect(page.locator("#model-select")).toHaveValue("neural-growth");
  await expect(page.getByLabel("PATTERN", { exact: true })).toHaveValue(`custom:${checkpoint.id}`);
  await expect(page.locator("#step-growth")).toBeEnabled();
  expect(errors).toEqual([]);
});
