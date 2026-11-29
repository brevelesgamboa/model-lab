import { test, expect } from "@playwright/test";

test.beforeEach(async ({ page }) => {
  // Make the suite independent of external font hosting.
  await page.route(/fonts\.(googleapis|gstatic)\.com/, (route) =>
    route.abort(),
  );
});

test("retained routes, model controls, and runtime loading are coherent", async ({
  page,
}) => {
  const errors = [];
  const runtimes = [];
  page.on("pageerror", (error) => errors.push(error.message));
  page.on("request", (request) => {
    if (request.url().includes("/vendor/")) runtimes.push(request.url());
  });
  await page.goto("/");
  await expect(page.locator("#render-state")).not.toHaveText("BOOTING");
  await expect(page.locator(".nav__item")).toHaveCount(4);
  await expect(page.locator("#status-message")).toContainText("ready");
  expect(runtimes).toEqual([]);
  const names = await page.locator("#model-select option").allTextContents();
  expect(names.join(" ")).not.toMatch(/dog|neural dream|about/i);
  await page.locator("#model-select").selectOption("inception-dream");
  await expect(
    page.getByText("INFERENCE PIPELINE", { exact: true }),
  ).toBeVisible();
  await expect(
    page.locator("#parameter-controls select").first(),
  ).toContainText("Reduced Compute");
  await expect(page.locator("#save-gif")).toBeDisabled();
  await expect(page.locator(".modulation-toggle:visible")).toHaveCount(0);
  for (const view of ["saved", "experiments", "about", "lab"]) {
    await page.locator('[data-view="' + view + '"]').click();
    await expect(
      page.locator('[data-view-panel="' + view + '"]'),
    ).toBeVisible();
  }
  expect(errors).toEqual([]);
});

test("legacy navigation maps into the consolidated views", async ({ page }) => {
  for (const [hash, view] of [
    ["studio", "experiments"],
    ["datasets", "experiments"],
    ["method", "about"],
  ]) {
    await page.goto("/#" + hash);
    await expect(
      page.locator('[data-view-panel="' + view + '"]'),
    ).toBeVisible();
  }
});

test("navigation pauses the clock, runs persist, and PNG capture works", async ({
  page,
}) => {
  await page.goto("/");
  await expect(page.locator("#render-state")).toHaveText("FRAME READY");
  await page.locator("#toggle-animation").click();
  await expect(page.locator("#render-state")).toHaveText("LIVE");
  await page.locator('[data-view="about"]').click();
  const pausedFrame = await page.locator("#frame-index").textContent();
  await page.waitForTimeout(250);
  expect(await page.locator("#frame-index").textContent()).toBe(pausedFrame);
  await page.locator('[data-view="lab"]').click();
  await expect
    .poll(() => page.locator("#frame-index").textContent())
    .not.toBe(pausedFrame);
  await page.locator("#run-experiment").click();
  await page.locator('[data-view="saved"]').click();
  await expect(page.locator(".run-card")).toHaveCount(1);
  await page.reload();
  await expect(page.locator(".run-card")).toHaveCount(1);
  await expect(page.locator("#view-saved .run-card")).toBeVisible();
  await page.locator('[data-view="lab"]').click();
  await expect(page.locator('[data-view-panel="lab"]')).toBeVisible();
  const download = page.waitForEvent("download");
  await page.locator("#save-image").click();
  await page.locator("#export-modal-confirm").click();
  expect((await download).suggestedFilename()).toMatch(/\.png$/);
});

for (const width of [360, 900, 1440]) {
  test("layout remains usable at width " + width, async ({ page }) => {
    await page.setViewportSize({ width, height: 900 });
    await page.goto("/");
    await expect(page.locator("#render-state")).toHaveText("FRAME READY");
    if (width <= 800) await page.locator("#toggle-input").click();
    await expect(page.locator("#model-select")).toBeVisible();
    await expect(page.locator("#output-canvas")).toBeVisible();
    expect(
      await page.evaluate(
        () => document.documentElement.scrollWidth <= innerWidth + 1,
      ),
    ).toBe(true);
    await page.locator('[data-view="experiments"]').click();
    await expect(page.locator("#view-experiments")).toContainText(
      "Texture Trainer",
    );
    await expect(page.locator("#trainer-start")).toBeVisible();
    expect(
      await page.evaluate(
        () => document.documentElement.scrollWidth <= innerWidth + 1,
      ),
    ).toBe(true);
  });
}

test("legacy links open working views and their controller targets", async ({
  page,
}) => {
  await page.goto("/#archive");
  await expect(page.locator("#view-saved")).toBeVisible();
  await expect(page.locator("#archive-grid")).toBeVisible();
  await expect(page.locator("#view-saved")).toContainText("No saved runs yet");
  await page.locator('[data-view="experiments"]').click();
  for (const id of [
    "trainer-start",
    "trainer-crop-canvas",
    "trainer-patch-preview",
  ]) {
    await expect(page.locator("#" + id)).toHaveCount(1);
    await expect(page.locator("#" + id)).toBeVisible();
  }
  await page.locator('[data-view="about"]').click();
  await expect(page.locator(".about-card")).toHaveCount(8);
});

test("retired model storage keys and saved runs degrade safely without errors", async ({
  page,
}) => {
  const errors = [];
  page.on("pageerror", (error) => errors.push(error.message));
  await page.goto("/");
  await page.evaluate(() => {
    localStorage.setItem("latent-field-custom-pca-v1", "{corrupt-legacy");
    localStorage.setItem(
      "latent-field-saved-runs-v1",
      JSON.stringify([
        {
          id: "RUN-000001",
          modelId: "custom-pca",
          modelName: "Legacy PCA",
          createdAt: "2026-01-01T00:00:00.000Z",
          parameters: {},
        },
        {
          id: "RUN-000002",
          modelId: "local-neural",
          modelName: "Legacy Autoencoder",
          createdAt: "2026-01-01T00:00:00.000Z",
          parameters: {},
        },
      ]),
    );
  });
  await page.reload();
  await expect(page.locator("#render-state")).toHaveText("FRAME READY");
  await page.locator('[data-view="saved"]').click();
  await expect(page.locator(".run-card")).toHaveCount(2);
  await page
    .locator(".run-card")
    .first()
    .getByRole("button", { name: "Restore", exact: true })
    .click();
  await expect(page.locator("#view-experiments")).toBeVisible();
  expect(errors).toEqual([]);
});
