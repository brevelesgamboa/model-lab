import { test, expect } from "@playwright/test";
import { mkdtemp, mkdir, writeFile, rm, readFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import { createHash } from "node:crypto";
const parameter = (page, key) => page.locator(`[data-parameter="${key}"]`);
async function reveal(page, key) {
  await parameter(page, key).evaluate((el) => {
    el.closest("details").open = true;
  });
}
async function choose(page, key, value) {
  await reveal(page, key);
  await parameter(page, key).locator("select").selectOption(value);
}
async function range(page, key, value) {
  await reveal(page, key);
  await parameter(page, key).locator("input.fine-input").fill(String(value));
}
async function openLab(page) {
  await page.goto("/");
  await expect(page.locator("#render-state")).toHaveText("FRAME READY");
  await page.locator("#model-select").selectOption("neural-resynthesis");
  await expect(page.locator("#resynthesis-status")).toContainText("4/4 passes");
}
async function pixels(page) {
  return page.locator("#output-canvas").evaluate((c) => c.toDataURL());
}
test.beforeEach(async ({ page }) => {
  await page.route(/fonts\.(googleapis|gstatic)\.com/, (r) => r.abort());
});

function commonsResponse(
  title = "Study",
  originalUrl = "/assets/studies/neural-resynthesis/geometry.svg",
) {
  return {
    query: {
      pages: ["CC0", "CC BY 4.0", "CC BY-SA 4.0", "UNKNOWN"].map(
        (license, i) => ({
          title: `File:${title}-${i}.png`,
          imageinfo: [
            {
              url: new URL(originalUrl, "http://127.0.0.1:8080").href,
              thumburl:
                "http://127.0.0.1:8080/assets/studies/neural-resynthesis/geometry.svg",
              descriptionurl: `https://commons.wikimedia.org/wiki/File:${title}-${i}.png`,
              width: 512,
              height: 384,
              size: 1000,
              mime: "image/png",
              extmetadata: {
                LicenseShortName: { value: license },
                Artist: { value: "<a>Fixture creator</a>" },
              },
            },
          ],
        }),
      ),
    },
  };
}

test("Commons rejects unsafe image/source URLs while valid Wikimedia HTTPS results remain usable", async ({
  page,
}) => {
  const response = commonsResponse("Safe");
  response.query.pages = response.query.pages.slice(0, 1);
  const info = response.query.pages[0].imageinfo[0];
  info.url = info.thumburl =
    "https://upload.wikimedia.org/wikipedia/commons/test-study.png";
  info.descriptionurl = "javascript:alert('unsafe source')";
  for (const [index, url] of [
    "javascript:alert(1)",
    "data:image/svg+xml,<svg/>",
    "blob:https://example.test/id",
    "https://",
  ].entries()) {
    response.query.pages.push({
      title: `File:Unsafe-${index}.png`,
      imageinfo: [
        {
          ...info,
          url,
          thumburl: url,
        },
      ],
    });
  }
  await page.route("https://commons.wikimedia.org/w/api.php?*", (route) =>
    route.fulfill({ json: response }),
  );
  await page.route("https://upload.wikimedia.org/**", (route) =>
    route.fulfill({
      contentType: "image/svg+xml",
      headers: { "access-control-allow-origin": "*" },
      body: '<svg xmlns="http://www.w3.org/2000/svg" width="32" height="24"><rect width="32" height="24" fill="teal"/></svg>',
    }),
  );
  await openLab(page);
  await page.locator(".resynthesis-commons summary").click();
  await page.locator("#resynthesis-commons-input").fill("safe URLs");
  await page.locator("#resynthesis-commons-input").press("Enter");
  const card = page.locator(".resynthesis-commons-card");
  await expect(card).toHaveCount(1);
  await expect(card.locator("img")).toHaveAttribute("src", info.thumburl);
  await expect(
    card.getByRole("link", { name: "Source", exact: true }),
  ).toHaveAttribute("href", /^https:\/\/commons\.wikimedia\.org\/wiki\//);
  await card.getByRole("button", { name: "Use", exact: true }).click();
  await expect(page.locator("#resynthesis-status")).toContainText(
    "Safe-0.png · 4/4 passes",
  );
  await expect(page.locator("#resynthesis-attribution a")).toHaveAttribute(
    "href",
    /^https:\/\/commons\.wikimedia\.org\/wiki\//,
  );
});

test("failed Commons image loading preserves the source and restores Run/Reset without erasing its error", async ({
  page,
}) => {
  const response = commonsResponse("Broken", "https://example.test/broken.png");
  for (const item of response.query.pages)
    item.imageinfo[0].thumburl = "https://example.test/broken-thumb.png";
  await page.route("https://commons.wikimedia.org/w/api.php?*", (route) =>
    route.fulfill({ json: response }),
  );
  await page.route("https://example.test/broken*.png", (route) =>
    route.abort(),
  );
  await openLab(page);
  const before = await pixels(page);
  await page.locator(".resynthesis-commons summary").click();
  await page.locator("#resynthesis-commons-input").fill("broken image");
  await page.locator("#resynthesis-commons-input").press("Enter");
  await page
    .locator(".resynthesis-commons-card")
    .first()
    .getByRole("button", { name: "Use", exact: true })
    .click();
  const status = page.locator("#resynthesis-status");
  await expect(status).toHaveText("Could not load this image with CORS.");
  await expect(page.locator("#resynthesis-run")).toBeEnabled();
  await expect(page.locator("#resynthesis-reset")).toBeEnabled();
  await expect(status).toHaveText("Could not load this image with CORS.");
  expect(await pixels(page)).toBe(before);
  await page.locator("#resynthesis-run").click();
  await expect(status).toContainText("Geometry study · 4/4 passes");
});

test("Commons browser shares free-text, Enter, license filters, quick searches and source attribution", async ({
  page,
}) => {
  const queries = [];
  await page.route("https://commons.wikimedia.org/w/api.php?*", (route) => {
    const query = new URL(route.request().url()).searchParams.get("gsrsearch");
    queries.push(query);
    if (query === "failure") return route.fulfill({ status: 503 });
    return route.fulfill({
      json: query === "empty" ? { query: { pages: [] } } : commonsResponse(),
    });
  });
  await openLab(page);
  const browser = page.locator(".resynthesis-commons");
  await browser.locator("summary").click();
  const input = browser.getByLabel("Search terms", { exact: true });
  const license = browser.getByRole("combobox", {
    name: "License filter",
    exact: true,
  });
  const cards = browser.locator(".resynthesis-commons-card");
  await expect(license).toHaveValue("reusable");
  await expect(license.locator("option")).toHaveText([
    "Reusable results",
    "Public domain / CC0",
    "CC BY",
    "CC BY-SA",
    "Show all metadata",
  ]);
  await input.fill("  small face portrait  ");
  await input.press("Enter");
  await expect(cards).toHaveCount(3);
  expect(queries).toEqual(["small face portrait"]);
  for (const [filter, label] of [
    ["public-domain", "CC0"],
    ["cc-by", "CC BY 4.0"],
    ["cc-by-sa", "CC BY-SA 4.0"],
  ]) {
    await license.selectOption(filter);
    await expect(cards).toHaveCount(1);
    await expect(cards).toContainText(label);
  }
  await license.selectOption("all");
  await expect(cards).toHaveCount(4);
  await license.selectOption("reusable");
  await expect(cards).toHaveCount(3);
  expect(queries).toHaveLength(1); // Filtering uses the cached response.
  for (const [label, query] of [
    ["Still Life", "still life public domain"],
    ["Architecture", "architecture public domain"],
    ["Landscape", "landscape public domain"],
    ["Portrait", "portrait"],
  ]) {
    await browser.getByRole("button", { name: label, exact: true }).click();
    await expect(input).toHaveValue(query);
    await expect(page.locator("#resynthesis-commons-form")).not.toHaveAttribute(
      "aria-busy",
      "true",
    );
    expect(queries.at(-1)).toBe(query);
  }
  await expect(
    cards.first().getByRole("link", { name: "Source", exact: true }),
  ).toHaveAttribute("rel", "noopener noreferrer");
  await cards.first().getByRole("button", { name: "Use", exact: true }).click();
  await expect(page.locator("#resynthesis-status")).toContainText(
    "Study-0.png · 4/4 passes",
  );
  await expect(page.locator("#resynthesis-attribution")).toContainText(
    "Fixture creator · CC0",
  );
  await expect(page.locator("#resynthesis-attribution a")).toHaveAttribute(
    "target",
    "_blank",
  );
  await input.fill("");
  await input.press("Enter");
  await expect(page.locator("#resynthesis-commons-status")).toHaveText(
    "Enter search terms.",
  );
  expect(queries).toHaveLength(5);
  for (const [query, message] of [
    ["empty", "No matching results. Try another query or license filter."],
    ["failure", "Search failed: Wikimedia Commons returned 503."],
  ]) {
    await input.fill(query);
    await browser.getByRole("button", { name: "Search", exact: true }).click();
    await expect(page.locator("#resynthesis-commons-status")).toHaveText(
      message,
    );
    await expect(cards).toHaveCount(0);
  }
});

test("Commons ignores out-of-order replies and late search/photo completions after switching modes", async ({
  page,
}) => {
  await openLab(page);
  // Ignore AbortSignal deliberately: sequence guards must also fence replies
  // already queued by an upstream source when a request is cancelled.
  await page.evaluate(() => {
    const nativeFetch = window.fetch;
    window.__heldCommons = [];
    window.fetch = (url, options) => {
      if (!String(url).startsWith("https://commons.wikimedia.org/w/api.php?"))
        return nativeFetch(url, options);
      return new Promise((resolve, reject) =>
        window.__heldCommons.push({
          resolve: (payload) => resolve(new Response(JSON.stringify(payload))),
          reject,
        }),
      );
    };
  });
  const browser = page.locator(".resynthesis-commons");
  await browser.locator("summary").click();
  const input = browser.getByLabel("Search terms", { exact: true });
  const cards = browser.locator(".resynthesis-commons-card");
  for (const query of ["older", "newer"]) {
    await input.fill(query);
    await input.press("Enter");
  }
  await expect
    .poll(() => page.evaluate(() => window.__heldCommons.length))
    .toBe(2);
  await page.evaluate(
    (response) => window.__heldCommons[1].resolve(response),
    commonsResponse("Current", "https://example.test/late-commons.svg"),
  );
  await expect(cards.first()).toContainText("Current-0.png");
  await page.evaluate(
    (response) => window.__heldCommons[0].resolve(response),
    commonsResponse("Obsolete"),
  );
  await expect(cards.first()).toContainText("Current-0.png");
  await input.fill("leaving mode");
  await input.press("Enter");
  await expect
    .poll(() => page.evaluate(() => window.__heldCommons.length))
    .toBe(3);
  await page.locator("#model-select").selectOption("folded-fractal");
  await page.locator("#model-select").selectOption("neural-resynthesis");
  await expect(page.locator("#resynthesis-status")).toContainText(
    "Geometry study · 4/4 passes",
  );
  await page.evaluate(
    (response) => window.__heldCommons[2].resolve(response),
    commonsResponse("After-switch"),
  );
  await expect(cards.first()).toContainText("Current-0.png");
  await expect(page.locator("#resynthesis-commons-form")).not.toHaveAttribute(
    "aria-busy",
    "true",
  );

  let heldPhoto;
  await page.route("https://example.test/late-commons.svg", (route) => {
    heldPhoto = route;
  });
  await cards.first().getByRole("button", { name: "Use", exact: true }).click();
  await expect.poll(() => Boolean(heldPhoto)).toBe(true);
  await expect(page.locator("#resynthesis-status")).toHaveText(
    "Loading image…",
  );
  await page.locator("#model-select").selectOption("folded-fractal");
  await heldPhoto
    .fulfill({
      contentType: "image/svg+xml",
      headers: { "access-control-allow-origin": "*" },
      body: '<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16"><rect width="16" height="16" fill="red"/></svg>',
    })
    .catch(() => {});
  await page.locator("#model-select").selectOption("neural-resynthesis");
  await expect(page.locator("#resynthesis-status")).toContainText(
    "Geometry study · 4/4 passes",
  );
  await expect(page.locator("#resynthesis-attribution")).not.toContainText(
    "Current",
  );
});

test("Shader Baseline runs progressively without loading an ML runtime and exposes all inspection views", async ({
  page,
}, testInfo) => {
  const runtimes = [],
    errors = [];
  page.on("request", (r) => {
    if (/\/vendor\/|\.onnx(?:_|$)|models\/inception\/.*\.bin/.test(r.url()))
      runtimes.push(r.url());
  });
  page.on("pageerror", (e) => errors.push(e.message));
  await openLab(page);
  await expect(page.locator("#model-select option")).toHaveCount(7);
  await expect(
    page.locator(
      '#model-select option[value="digiface-vae"], #model-select option[value="inception-dream"]',
    ),
  ).toHaveCount(0);
  await expect(
    page.locator(
      '#resynthesis-tools input[type="text"], #resynthesis-tools input[type="search"], #resynthesis-tools textarea',
    ),
  ).toHaveCount(1);
  await expect(page.locator("#resynthesis-filmstrip button")).toHaveCount(4);
  await expect(page.locator("#run-experiment")).toBeDisabled();
  await expect(page.locator("#save-gif")).toBeDisabled();
  const output = await pixels(page);
  const views = new Set([output]);
  for (const view of ["wipe", "filmstrip", "delta", "conditioning"]) {
    await choose(page, "inspectionView", view);
    await expect.poll(() => pixels(page)).not.toBe(output);
    views.add(await pixels(page));
  }
  expect(views.size).toBe(5);
  await choose(page, "inspectionView", "output");
  await choose(page, "hudOverlay", "post-pass");
  await expect.poll(() => pixels(page)).not.toBe(output);
  await page
    .locator('[data-resynthesis-study="geometry"]')
    .scrollIntoViewIfNeeded();
  await page.screenshot({
    path: testInfo.outputPath("resynthesis-desktop.png"),
    fullPage: true,
  });
  expect(runtimes).toEqual([]);
  expect(errors).toEqual([]);
});

test("focused crop, eight passes, history selection and native PNG capture remain independent of display size", async ({
  page,
}) => {
  await openLab(page);
  await range(page, "passes", 8);
  await range(page, "modelResolution", 100);
  await choose(page, "regionMode", "focused-crop");
  await page.locator("#resynthesis-run").click();
  await expect(page.locator("#resynthesis-status")).toContainText("8/8 passes");
  await expect(page.locator("#resynthesis-status")).toContainText("307 × 230");
  await expect(page.locator("#resynthesis-filmstrip button")).toHaveCount(8);
  await page
    .getByRole("button", { name: "Inspect pass 1", exact: true })
    .click();
  await expect(
    page.getByRole("button", { name: "Inspect pass 1", exact: true }),
  ).toHaveAttribute("aria-pressed", "true");
  const downloadPromise = page.waitForEvent("download");
  await page.locator("#save-image").click();
  await expect(page.locator("#export-option-2k input")).toBeDisabled();
  await page.locator("#export-modal-confirm").click();
  const download = await downloadPromise;
  const png = await readFile(await download.path());
  expect([png.readUInt32BE(16), png.readUInt32BE(20)]).toEqual([307, 230]);
  await expect(page.locator("#resynthesis-filmstrip button")).toHaveCount(8);
  await page.locator("#model-select").selectOption("folded-fractal");
  await page.locator("#model-select").selectOption("neural-resynthesis");
  await page.locator("#resynthesis-run").click();
  await expect(page.locator("#resynthesis-status")).toContainText("8/8 passes");
});

test("pre-pass HUD affects processing while post-pass HUD leaves processed pixels untouched", async ({
  page,
}) => {
  await page.goto("/");
  const result = await page.evaluate(async () => {
    const { NeuralResynthesisModel } =
      await import("/assets/js/models/neural-resynthesis.js");
    const source = document.createElement("canvas");
    source.width = 160;
    source.height = 120;
    const ctx = source.getContext("2d");
    ctx.fillStyle = "#ad7938";
    ctx.fillRect(0, 0, 160, 120);
    const model = new NeuralResynthesisModel();
    model.setSource(source);
    await model.start({ passes: 1, modelResolution: 100, hudOverlay: "off" });
    const plain = model.history[0].toDataURL();
    model.render(document.createElement("canvas"), { hudOverlay: "post-pass" });
    const post = model.history[0].toDataURL();
    await model.start({
      passes: 1,
      modelResolution: 100,
      hudOverlay: "pre-pass",
      originalRescue: 0,
    });
    const pre = model.history[0].toDataURL();
    await model.start({
      passes: 1,
      modelResolution: 100,
      hudOverlay: "off",
      originalRescue: 100,
    });
    const restored = model.history[0]
      .getContext("2d")
      .getImageData(80, 80, 1, 1).data;
    await model.dispose();
    return { plain, post, pre, restored: Array.from(restored) };
  });
  expect(result.post).toBe(result.plain);
  expect(result.pre).not.toBe(result.plain);
  expect(result.restored).toEqual([173, 121, 56, 255]);
});

test("retired saved runs preserve records and thumbnails and never replay incompatible settings", async ({
  page,
}) => {
  const old = ["digiface-vae", "inception-dream"];
  await page.goto("/");
  const records = await page.evaluate((ids) => {
    const canvas = document.createElement("canvas");
    canvas.width = 2;
    canvas.height = 2;
    const records = ids.map((id, i) => ({
      id: `RUN-00000${i + 1}`,
      modelId: id,
      modelName: id,
      createdAt: "2026-01-01T00:00:00.000Z",
      thumbnail: canvas.toDataURL(),
      parameters: { passes: 8, originalRescue: 99, priorPreset: "old-neuron" },
      modulation: { passes: { enabled: true } },
      audioModulation: { passes: { source: "kick", depth: 1 } },
    }));
    localStorage.setItem("latent-field-saved-runs-v1", JSON.stringify(records));
    return records;
  }, old);
  await page.reload();
  await page.locator("#model-select").selectOption("neural-resynthesis");
  await expect(page.locator("#resynthesis-status")).toContainText("4/4 passes");
  for (let i = 0; i < 2; i++) {
    await range(page, "passes", 7);
    await range(page, "originalRescue", 80);
    await choose(page, "priorPreset", "warm");
    await page.locator('[data-view="saved"]').click();
    await expect(page.locator(".run-card")).toHaveCount(2);
    await page
      .locator(".run-card")
      .nth(i)
      .getByRole("button", { name: "Restore", exact: true })
      .click();
    await expect(page.locator("#model-select")).toHaveValue(
      "neural-resynthesis",
    );
    await expect(
      parameter(page, "passes").locator("input.fine-input"),
    ).toHaveValue("4");
    await expect(
      parameter(page, "originalRescue").locator("input.fine-input"),
    ).toHaveValue("25");
    await expect(parameter(page, "priorPreset").locator("select")).toHaveValue(
      "balanced",
    );
    await expect(page.locator("#resynthesis-explanation")).toContainText(
      "record are preserved",
    );
    await expect(page.locator("#toggle-animation")).toContainText("OFF");
    await expect(page.locator(".modulation-toggle:visible")).toHaveCount(0);
  }
  expect(
    await page.evaluate(() =>
      JSON.parse(localStorage.getItem("latent-field-saved-runs-v1")),
    ),
  ).toEqual(records);
});

for (const storageBackend of ["opfs", "cache-api"])
  test(`local folder validation persists via ${storageBackend} without enabling neural execution`, async ({
    page,
  }) => {
    if (storageBackend === "cache-api")
      await page.addInitScript(() => {
        Object.defineProperty(navigator.storage, "getDirectory", {
          value: async () => {
            throw new DOMException("Unavailable", "SecurityError");
          },
        });
      });
    const directory = await mkdtemp(path.join(tmpdir(), "resynthesis-pack-"));
    try {
      const artifacts = [];
      for (const role of ["unet", "vae_encoder", "vae_decoder"]) {
        await mkdir(path.join(directory, role));
        const content = Buffer.from(role);
        await writeFile(path.join(directory, role, "model.onnx"), content);
        artifacts.push({
          role,
          path: `${role}/model.onnx`,
          bytes: content.length,
          sha256: createHash("sha256").update(content).digest("hex"),
          externalData: [],
        });
      }
      await writeFile(
        path.join(directory, "resynthesis-pack.json"),
        JSON.stringify({
          version: 1,
          engine: "sd15-lcm",
          id: "browser-fixture",
          revision: "fixture-1",
          artifacts,
        }),
      );
      await openLab(page);
      await page.locator("#resynthesis-weights summary").click();
      await page.locator("#resynthesis-folder-files").setInputFiles(directory);
      await expect(page.locator("#resynthesis-weight-badge")).toContainText(
        "Integrity checked",
      );
      await expect(page.locator("#resynthesis-weight-status")).toContainText(
        "disabled until revalidated as version 2",
      );
      await expect(page.locator("#resynthesis-weight-status")).toContainText(
        storageBackend,
      );
      await page.reload();
      await page.locator("#model-select").selectOption("neural-resynthesis");
      await page.locator("#resynthesis-weights summary").click();
      await expect(page.locator("#resynthesis-weight-badge")).toContainText(
        "Integrity checked",
      );
      await page.locator("#resynthesis-weight-clear").click();
      await expect(page.locator("#resynthesis-weight-badge")).toContainText(
        "Not loaded",
      );
      await writeFile(path.join(directory, "resynthesis-pack.json"), "{}");
      await page.locator("#resynthesis-folder-files").setInputFiles(directory);
      await expect(page.locator("#resynthesis-weight-status")).toContainText(
        "Expected pack version 1 or 2",
      );
    } finally {
      await rm(directory, { recursive: true, force: true });
    }
  });

test("study and image uploads fit mobile layouts, and Commons uses preset queries with attribution", async ({
  page,
}, testInfo) => {
  await openLab(page);
  await page.setViewportSize({ width: 390, height: 900 });
  await page.locator('[data-resynthesis-study="fine-lines"]').click();
  await expect(page.locator("#resynthesis-status")).toContainText(
    "Fine Lines study · 4/4 passes",
  );
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= innerWidth + 1,
    ),
  ).toBe(true);
  await page.screenshot({
    path: testInfo.outputPath("resynthesis-mobile-controls.png"),
    fullPage: true,
  });
  await page.locator("#toggle-input").click();
  await page.screenshot({
    path: testInfo.outputPath("resynthesis-mobile.png"),
    fullPage: true,
  });
  await page.locator("#toggle-input").click();
  await page.setViewportSize({ width: 1440, height: 1000 });
  const image = await page
    .locator("#output-canvas")
    .evaluate((c) => c.toDataURL("image/png").split(",")[1]);
  await page.locator("#resynthesis-image").setInputFiles({
    name: "local-study.png",
    mimeType: "image/png",
    buffer: Buffer.from(image, "base64"),
  });
  await expect(page.locator("#resynthesis-status")).toContainText(
    "local-study.png · 4/4 passes",
  );
  await page.route("https://commons.wikimedia.org/w/api.php?*", (route) =>
    route.fulfill({
      json: {
        query: {
          pages: [
            {
              title: "File:Study.png",
              imageinfo: [
                {
                  url: "http://127.0.0.1:8080/assets/studies/neural-resynthesis/geometry.svg",
                  thumburl:
                    "http://127.0.0.1:8080/assets/studies/neural-resynthesis/geometry.svg",
                  descriptionurl:
                    "https://commons.wikimedia.org/wiki/File:Study.png",
                  width: 512,
                  height: 384,
                  mime: "image/png",
                  size: 1000,
                  extmetadata: {
                    LicenseShortName: { value: "CC0" },
                    Artist: { value: "Fixture artist" },
                  },
                },
              ],
            },
          ],
        },
      },
    }),
  );
  await page.locator(".resynthesis-commons summary").click();
  await page.locator("[data-resynthesis-query]").first().click();
  await expect(page.locator(".resynthesis-commons-card")).toHaveCount(1);
  await page
    .locator(".resynthesis-commons-card")
    .getByRole("button", { name: "Use", exact: true })
    .click();
  await expect(page.locator("#resynthesis-attribution")).toContainText(
    "Fixture artist · CC0",
  );
});

test("all lab assets resolve under a static project subpath without isolation headers", async ({
  page,
  context,
}) => {
  await context.route("**/project-lab/**", async (route) => {
    const url = new URL(route.request().url());
    url.pathname = url.pathname.replace("/project-lab/", "/");
    const response = await route.fetch({ url: url.href });
    await route.fulfill({ response });
  });
  await page.goto("/project-lab/");
  await expect(page.locator("#render-state")).toHaveText("FRAME READY");
  await page.locator("#model-select").selectOption("neural-resynthesis");
  await expect(page.locator("#resynthesis-status")).toContainText("4/4 passes");
  expect(await page.evaluate(() => crossOriginIsolated)).toBe(false);
});
