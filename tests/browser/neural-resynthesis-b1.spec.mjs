import { test, expect } from "@playwright/test";
import { readFile } from "node:fs/promises";
import { createHash } from "node:crypto";

const parameter = (page, key) => page.locator(`[data-parameter="${key}"]`);
async function openLab(page, url = "/") {
  await page.goto(url);
  await expect(page.locator("#render-state")).toHaveText("FRAME READY");
  await page.locator("#model-select").selectOption("neural-resynthesis");
  await expect(page.locator("#resynthesis-status")).toContainText("4/4 passes");
}
async function chooseMode(page, mode) {
  const row = parameter(page, "processingMode");
  await row.evaluate((element) => {
    element.closest("details").open = true;
  });
  await row.locator("select").selectOption(mode);
}
test.beforeEach(async ({ page }) => {
  await page.route(/fonts\.(googleapis|gstatic)\.com/, (route) =>
    route.abort(),
  );
});

for (const manualPause of [false, true]) {
  test(`neural Run Passes ${manualPause ? "honors manual Pause and one Resume" : "completes with zero Resume clicks"} across visibility changes`, async ({
    page,
  }) => {
    // Hold real adapter/engine RPC replies so a visibility event lands mid-pass.
    await page.addInitScript(() => {
      const NativeWorker = window.Worker;
      window.__b1Passes = [];
      window.__b1ResumeClicks = 0;
      document.addEventListener(
        "click",
        (event) => {
          if (
            event.target.closest("#resynthesis-pause")?.textContent === "Resume"
          )
            window.__b1ResumeClicks++;
        },
        true,
      );
      window.Worker = class extends EventTarget {
        constructor(url, options) {
          super();
          if (!String(url).endsWith("/neural.worker.js"))
            return new NativeWorker(url, options);
        }
        postMessage(message) {
          const { id, type } = message;
          const reply = (data) =>
            queueMicrotask(() =>
              this.dispatchEvent(new MessageEvent("message", { data })),
            );
          if (type === "initialize") reply({ id, type: "initialized" });
          else if (type === "run") {
            window.__b1Passes.push(message.pass);
            window.__b1PendingPass = {
              pass: message.pass,
              finish: () => {
                window.__b1PendingPass = null;
                reply({ id, type: "frame", frame: message.frame });
              },
            };
          } else if (type === "dispose") reply({ id, type: "disposed" });
        }
        terminate() {}
      };
    });
    await openLab(page);
    await chooseMode(page, "vae-roundtrip");
    if (manualPause) await page.locator("#toggle-animation").click();
    await expect(page.locator("#toggle-animation")).toContainText(
      manualPause ? "ON" : "OFF",
    );
    await page.locator("#resynthesis-run").click();
    for (let pass = 1; pass <= 4; pass++) {
      await expect
        .poll(() => page.evaluate(() => window.__b1PendingPass?.pass))
        .toBe(pass);
      if (manualPause && pass === 2)
        await page.locator("#resynthesis-pause").click();
      await page.evaluate(() => {
        Object.defineProperty(document, "hidden", {
          configurable: true,
          value: true,
        });
        document.dispatchEvent(new Event("visibilitychange"));
        window.dispatchEvent(new Event("blur"));
        window.__b1PendingPass.finish();
      });
      await expect(page.locator("#resynthesis-status")).toContainText(
        `${pass}/4 passes`,
      );
      await page.evaluate(() => {
        delete document.hidden;
        document.dispatchEvent(new Event("visibilitychange"));
        window.dispatchEvent(new Event("focus"));
      });
      if (manualPause && pass === 2) {
        await expect(page.locator("#resynthesis-status")).toContainText(
          "Paused",
        );
        await expect(page.locator("#resynthesis-pause")).toHaveText("Resume");
        expect(await page.evaluate(() => window.__b1Passes)).toEqual([1, 2]);
        expect(await page.evaluate(() => window.__b1PendingPass)).toBeNull();
        expect(await page.evaluate(() => window.__b1ResumeClicks)).toBe(0);
        await page.locator("#resynthesis-pause").click();
      } else {
        await expect(page.locator("#resynthesis-status")).not.toContainText(
          "Paused",
        );
        await expect(page.locator("#resynthesis-pause")).toHaveText("Pause");
      }
    }
    await expect(page.locator("#resynthesis-pause")).toBeDisabled();
    await expect(page.locator("#resynthesis-filmstrip button")).toHaveCount(4);
    await expect(page.locator("#resynthesis-status")).not.toContainText(
      "fallback",
    );
    expect(await page.evaluate(() => window.__b1Passes)).toEqual([1, 2, 3, 4]);
    expect(await page.evaluate(() => window.__b1ResumeClicks)).toBe(
      manualPause ? 1 : 0,
    );
  });
}

test("B1 exposes fixed neural sizing and gates Full Denoise until a full_denoise pack is loaded", async ({
  page,
}) => {
  await openLab(page);
  const resolution = parameter(page, "modelResolution").locator(
    "input.fine-input",
  );
  await expect(resolution).toBeEnabled();
  await chooseMode(page, "vae-roundtrip");
  await expect(resolution).toBeDisabled();
  await expect(page.locator("#resynthesis-mode-help")).toContainText("512");
  await expect(
    parameter(page, "processingMode").locator('option[value="full-denoise"]'),
  ).toBeDisabled();
  await expect(
    parameter(page, "processingMode").locator('option[value="full-denoise"]'),
  ).toContainText("Full Denoise · WebGPU");
  await expect(
    parameter(page, "strength").locator("input.fine-input"),
  ).toBeDisabled();
  await expect(page.locator("#resynthesis-catalog-select")).toHaveValue(
    "simian-lcm-dreamshaper-v7-vae-b1",
  );
  await chooseMode(page, "shader-baseline");
  await expect(resolution).toBeEnabled();
});

test("missing verified VAE pack produces a labelled Shader Baseline fallback without loading ORT or weights", async ({
  page,
}) => {
  const neuralDownloads = [];
  const errors = [];
  page.on("request", (request) => {
    if (
      /\/vendor\/onnxruntime\/|huggingface\.co|\.onnx(?:[?/#]|$)/.test(
        request.url(),
      )
    )
      neuralDownloads.push(request.url());
  });
  page.on("pageerror", (error) => errors.push(error.message));
  await openLab(page);
  const resolution = parameter(page, "modelResolution").locator(
    "input.fine-input",
  );
  await parameter(page, "modelResolution").evaluate((element) => {
    element.closest("details").open = true;
  });
  await resolution.fill("75");
  await chooseMode(page, "vae-roundtrip");
  await expect(resolution).toBeDisabled();
  await expect(parameter(page, "rescueMode").locator("select")).toBeEnabled();
  await expect(parameter(page, "toneAnchor").locator("select")).toBeEnabled();
  await page.locator("#resynthesis-run").click();
  await expect(page.locator("#resynthesis-status")).toContainText(
    "Shader fallback:",
  );
  await expect(page.locator("#resynthesis-status")).toContainText("4/4 passes");
  await expect(page.locator(".resynthesis-badge")).toHaveText(
    "SHADER BASELINE",
  );
  await expect(parameter(page, "processingMode").locator("select")).toHaveValue(
    "vae-roundtrip",
  );
  await expect(page.locator("#resynthesis-mode-help")).toContainText(
    "Requested VAE Round-Trip · WebGPU; active Shader Baseline fallback",
  );
  await expect(page.locator("#resynthesis-mode-help")).toContainText(
    "active at 75%",
  );
  await expect(resolution).toBeEnabled();
  await expect(resolution).toHaveValue("75");
  await expect(parameter(page, "rescueMode").locator("select")).toBeDisabled();
  await expect(parameter(page, "toneAnchor").locator("select")).toBeDisabled();
  await expect(page.locator("#resynthesis-filmstrip button")).toHaveCount(4);
  expect(neuralDownloads).toEqual([]);
  expect(errors).toEqual([]);
});

for (const verboseLogging of [false, true]) {
  test(`failed neural diagnostics survive completed Shader Baseline passes with verbose logging ${verboseLogging ? "enabled" : "off"}`, async ({
    page,
  }) => {
    const neuralDownloads = [];
    const pageErrors = [];
    page.on("request", (request) => {
      if (
        /\/vendor\/onnxruntime\/|huggingface\.co|\.onnx(?:[?/#]|$)/.test(
          request.url(),
        )
      )
        neuralDownloads.push(request.url());
    });
    page.on("pageerror", (error) => pageErrors.push(error.message));
    await page.addInitScript(() => {
      const NativeWorker = window.Worker;
      window.__resynthesisDiagnosticRequests = [];
      window.Worker = class extends EventTarget {
        constructor(url, options) {
          super();
          if (!String(url).endsWith("/neural.worker.js"))
            return new NativeWorker(url, options);
          this.verboseLogging = false;
        }
        postMessage(message) {
          const { id, type } = message;
          window.__resynthesisDiagnosticRequests.push({
            id,
            type,
            verboseLogging: message.verboseLogging,
            pass: message.pass,
          });
          const reply = (data) =>
            queueMicrotask(() =>
              this.dispatchEvent(new MessageEvent("message", { data })),
            );
          if (type === "initialize") {
            this.verboseLogging = message.verboseLogging;
            reply({
              id,
              type: "initialized",
              deviceOwner: "onnxruntime-web",
              adapter: {
                vendor: "amd",
                architecture: "rdna2",
                description: "Rembrandt diagnostic fixture",
                shaderF16: true,
                maxBufferSize: 2147483648,
                maxStorageBufferBindingSize: 1073741824,
                features: ["shader-f16", "timestamp-query"],
              },
              contracts: {
                vae_encoder: {
                  inputs: [
                    {
                      name: "sample",
                      dtype: "float32",
                      dims: ["batch_size", 3, "height", "width"],
                    },
                  ],
                },
                vae_decoder: {
                  inputs: [
                    {
                      name: "latent_sample",
                      dtype: "float32",
                      dims: ["batch_size", 4, "height_latent", "width_latent"],
                    },
                  ],
                },
              },
              scaling: { factor: 0.18215 },
            });
          } else if (type === "run") {
            message.frame.close();
            reply({
              id,
              type: "progress",
              progress: { phase: "loading-session", role: "vae_encoder" },
            });
            reply({
              id,
              type: "error",
              error: {
                name: "Error",
                code: "NEURAL_ERROR",
                message: "Fixture strict WebGPU session-create rejection",
                failedRole: "vae_encoder",
                failedStage: "session-create",
                requestId: id,
                passId: message.pass,
                sourceSha256: "f".repeat(64),
                transformIdentity: "simian-posterior-mean-v1",
                deviceOwner: "onnxruntime-web",
                verboseLogging: this.verboseLogging,
                ortLogs: this.verboseLogging
                  ? [
                      {
                        level: "warn",
                        ortSeverity: null,
                        message:
                          "Fixture node /encoder/mid_block/attentions.0/ConstantOfShape was not assigned to WebGPU",
                      },
                    ]
                  : [],
              },
            });
          } else if (type === "dispose") reply({ id, type: "disposed" });
        }
        terminate() {}
      };
    });
    await openLab(page, verboseLogging ? "/?resynthesisLog=verbose" : "/");
    await chooseMode(page, "vae-roundtrip");
    await page.locator("#resynthesis-run").click();
    await expect(page.locator("#resynthesis-status")).toContainText(
      "Shader fallback: Fixture strict WebGPU session-create rejection",
    );
    await expect(page.locator("#resynthesis-status")).toContainText(
      "4/4 passes",
    );
    await expect(page.locator("#resynthesis-filmstrip button")).toHaveCount(4);
    await expect(page.locator("#render-state")).toHaveText("FRAME READY");
    await page.locator("#resynthesis-weights summary").click();
    const downloadPromise = page.waitForEvent("download");
    await page.locator("#resynthesis-diagnostics").click();
    const download = await downloadPromise;
    const diagnostics = JSON.parse(
      await readFile(await download.path(), "utf8"),
    );
    const attempt = diagnostics.failedNeuralAttempt;
    const requests = await page.evaluate(
      () => window.__resynthesisDiagnosticRequests,
    );
    const initialization = requests.filter(({ type }) => type === "initialize");
    const run = requests.find(({ type }) => type === "run");
    expect(initialization).toHaveLength(1);
    expect(initialization[0].verboseLogging).toBe(verboseLogging);
    expect(diagnostics.backend).toBe("WEBGL2 / SHADER BASELINE");
    expect(attempt).toMatchObject({
      failedRole: "vae_encoder",
      failedStage: "session-create",
      requestId: run.id,
      passId: 1,
      sourceSha256: "f".repeat(64),
      transformIdentity: "simian-posterior-mean-v1",
      deviceOwner: "onnxruntime-web",
      verboseLogging,
      adapterInfo: {
        vendor: "amd",
        architecture: "rdna2",
        description: "Rembrandt diagnostic fixture",
        shaderF16: true,
        maxBufferSize: 2147483648,
        maxStorageBufferBindingSize: 1073741824,
        features: ["shader-f16", "timestamp-query"],
      },
    });
    expect(typeof attempt.capturedAt).toBe("string");
    expect(attempt.events).toEqual([
      expect.objectContaining({
        phase: "loading-session",
        role: "vae_encoder",
        requestId: run.id,
        pass: 1,
      }),
    ]);
    expect(attempt.contracts.vae_encoder.inputs[0].dims).toEqual([
      "batch_size",
      3,
      "height",
      "width",
    ]);
    expect(attempt.contracts.vae_decoder.inputs[0].dims).toEqual([
      "batch_size",
      4,
      "height_latent",
      "width_latent",
    ]);
    expect(attempt.ortLogs).toHaveLength(verboseLogging ? 1 : 0);
    if (verboseLogging)
      expect(attempt.ortLogs[0]).toEqual({
        level: "warn",
        ortSeverity: null,
        message:
          "Fixture node /encoder/mid_block/attentions.0/ConstantOfShape was not assigned to WebGPU",
      });
    expect(neuralDownloads).toEqual([]);
    expect(pageErrors).toEqual([]);
  });
}

test("real worker RPC and isolated runtime URLs resolve beneath a static project subpath", async ({
  page,
  context,
}) => {
  const workerRequests = [];
  await context.route("**/project-lab/**", async (route) => {
    const url = new URL(route.request().url());
    if (url.pathname.endsWith("/neural.worker.js"))
      workerRequests.push(url.pathname);
    url.pathname = url.pathname.replace("/project-lab/", "/");
    await route.fulfill({ response: await route.fetch({ url: url.href }) });
  });
  await page.goto("/project-lab/assets/diagnostics/probe.html");
  const result = await page.evaluate(async () => {
    const root = new URL("../../", location.href);
    const clientModule = await import(
      new URL("assets/js/models/neural-resynthesis/worker-client.js", root)
    );
    const { configureIsolatedRuntime } = await import(
      new URL("assets/js/models/neural-resynthesis/webgpu-runtime.js", root)
    );
    const workerUrl = clientModule.neuralWorkerUrl(
      new URL("assets/js/models/neural-resynthesis/worker-client.js", root),
    );
    const client = new clientModule.NeuralWorkerClient({
      workerUrl,
      timeoutMs: 10000,
    });
    let failure;
    try {
      const status = await client.request("status");
      try {
        await client.initialize({
          packId: "missing-b1-smoke-pack",
          profile: "vae_roundtrip",
        });
      } catch (error) {
        failure = { name: error.name, message: error.message };
      }
      const config = configureIsolatedRuntime({ env: { wasm: {} } }, workerUrl);
      return {
        workerUrl: workerUrl.href,
        status,
        failure,
        pending: client.pending.size,
        wasmPaths: config.env.wasm.wasmPaths,
        threads: config.env.wasm.numThreads,
        proxy: config.env.wasm.proxy,
        isolated: crossOriginIsolated,
      };
    } finally {
      await client.dispose();
    }
  });
  expect(result.workerUrl).toContain(
    "/project-lab/assets/js/models/neural-resynthesis/neural.worker.js",
  );
  expect(result.status.type).toBe("status");
  expect(result.status.id).toBe(1);
  expect(result.status.provider).toBe("webgpu");
  expect(result.status.cpuFallback).toBe(false);
  expect(result.failure.message).toMatch(/verified|pack/i);
  expect(result.pending).toBe(0);
  expect(result.wasmPaths.wasm).toContain(
    "/project-lab/assets/vendor/onnxruntime/ort-wasm-simd-threaded.asyncify.wasm",
  );
  expect(result.threads).toBe(1);
  expect(result.proxy).toBe(false);
  expect(result.isolated).toBe(false);
  expect(workerRequests).toHaveLength(1);
});

test("all four bundled float32 conditioning assets are served and verified without a text encoder", async ({
  page,
}) => {
  await page.goto("/assets/diagnostics/probe.html");
  const requests = [];
  page.on("request", (request) => requests.push(request.url()));
  const result = await page.evaluate(async () => {
    const { loadBuiltinConditioning, BUILTIN_CONDITIONING_IDS } =
      await import("/assets/js/models/neural-resynthesis/builtin-conditioning.js");
    const manifest = await (
      await fetch("/assets/embeddings/neural-resynthesis/manifest.json")
    ).json();
    const packets = [];
    for (const id of BUILTIN_CONDITIONING_IDS) {
      const packet = await loadBuiltinConditioning(id);
      packets.push({
        id,
        bytes: packet.data.byteLength,
        dtype: packet.dtype,
        dimensions: packet.dimensions,
        finite: packet.data.every(Number.isFinite),
        nonzero: packet.data.some((value) => value !== 0),
      });
    }
    return {
      packets,
      empty: manifest.presets.find((preset) => preset.id === "empty-prompt"),
    };
  });
  expect(result.packets).toHaveLength(4);
  expect(result.packets.reduce((sum, packet) => sum + packet.bytes, 0)).toBe(
    946176,
  );
  for (const packet of result.packets) {
    expect(packet.bytes).toBe(236544);
    expect(packet.dtype).toBe("float32");
    expect(packet.dimensions).toEqual([1, 77, 768]);
    expect(packet.finite).toBe(true);
    expect(packet.nonzero).toBe(true);
  }
  expect(result.empty.prompt).toBe("");
  expect(result.empty.inputIds).toEqual([49406, ...Array(76).fill(49407)]);
  expect(
    requests.some((url) =>
      /text_encoder|\.onnx(?:[?/#]|$)|\/vendor\/onnxruntime\//.test(url),
    ),
  ).toBe(false);
});

test("Weights discloses converter, upstream restrictions and full source pins before a download", async ({
  page,
}) => {
  const externalRequests = [];
  await page.route("https://huggingface.co/**", (route) => {
    externalRequests.push(route.request().url());
    return route.abort();
  });
  await openLab(page);
  await page.locator("#resynthesis-weights summary").click();
  const provenance = page.locator("#resynthesis-weight-provenance");
  await expect(provenance).toContainText("SimianLuo/LCM_Dreamshaper_v7");
  await expect(provenance).toContainText("Repository badge: MIT");
  await expect(provenance).toContainText(
    "does not replace upstream model restrictions",
  );
  await expect(provenance).toContainText("CreativeML Open RAIL-M");
  await expect(provenance).toContainText(
    "a85df6a8bd976cdd08b4fd8f3b73f229c9e54df5",
  );
  await expect(provenance).toContainText(
    "f90150f8c77f4d7087939b1cbb74cc0fbcc2997b02559e750776cec0e210be52",
  );
  await expect(provenance).toContainText(
    "0ea3df9f76ff9de5cea29106f246bf9b71297d418b013404f91dae5a0ddba98e",
  );
  await expect(provenance.locator("a")).toHaveCount(3);
  await expect(page.locator("#resynthesis-weight-download")).toBeEnabled();
  await expect(page.locator("#resynthesis-weight-status")).toContainText(
    "No neural weights",
  );
  expect(externalRequests).toEqual([]);
});

test("download cancellation blocks processing, preserves no partial pack, and accepted mock artifacts refresh and clear", async ({
  page,
}) => {
  const manifest = JSON.parse(
    await readFile(
      new URL(
        "../../assets/js/models/neural-resynthesis/packs/lcm-dreamshaper-v7.json",
        import.meta.url,
      ),
      "utf8",
    ),
  );
  manifest.id = "b1-browser-mocked-vae";
  manifest.label = "Browser fixture VAE pair";
  const payloads = new Map();
  for (const artifact of manifest.artifacts) {
    const data = Buffer.from(`mock:${artifact.id}:graph`);
    artifact.source = {
      repository: "fixtures/b1-vae",
      commitSHA: "b".repeat(40),
      repoPath: artifact.path,
      bytes: data.length,
      sha256: createHash("sha256").update(data).digest("hex"),
    };
    payloads.set(artifact.path, data);
  }
  await page.route("https://huggingface.co/**", (route) => route.abort());
  await page.route(
    "**/assets/js/models/neural-resynthesis/packs/lcm-dreamshaper-v7.json",
    (route) => route.fulfill({ json: manifest }),
  );
  let releaseHeld;
  const hold = new Promise((resolve) => {
    releaseHeld = resolve;
  });
  let markRequested;
  const requested = new Promise((resolve) => {
    markRequested = resolve;
  });
  let holdFirst = true;
  const artifactRequests = [];
  await page.route(
    "https://huggingface.co/fixtures/b1-vae/resolve/**",
    async (route) => {
      const url = route.request().url();
      artifactRequests.push(url);
      if (holdFirst) {
        holdFirst = false;
        markRequested();
        await hold;
      }
      const path = new URL(url).pathname
        .split("/resolve/")[1]
        .split("/")
        .slice(1)
        .join("/");
      try {
        await route.fulfill({
          body: payloads.get(path),
          contentType: "application/octet-stream",
          headers: { "access-control-allow-origin": "*" },
        });
      } catch {
        // An explicitly cancelled fetch may close its intercepted request first.
      }
    },
  );
  try {
    await openLab(page);
    const commonsQueries = [];
    await page.route("https://commons.wikimedia.org/w/api.php?*", (route) => {
      commonsQueries.push(
        new URL(route.request().url()).searchParams.get("gsrsearch"),
      );
      return route.fulfill({
        json: {
          query: {
            pages: [
              {
                title: "File:Locked-study.png",
                imageinfo: [
                  {
                    url: "http://127.0.0.1:8080/assets/studies/neural-resynthesis/geometry.svg",
                    thumburl:
                      "http://127.0.0.1:8080/assets/studies/neural-resynthesis/geometry.svg",
                    descriptionurl:
                      "https://commons.wikimedia.org/wiki/File:Locked-study.png",
                    width: 512,
                    height: 384,
                    size: 1000,
                    mime: "image/png",
                    extmetadata: { LicenseShortName: { value: "CC0" } },
                  },
                ],
              },
            ],
          },
        },
      });
    });
    await page.locator(".resynthesis-commons summary").click();
    await page
      .locator("#resynthesis-commons-input")
      .fill("weight-lock fixture");
    await page.locator("#resynthesis-commons-search").click();
    await expect(page.locator(".resynthesis-commons-card")).toHaveCount(1);
    // Deliver a reply after locking even though its AbortSignal was cancelled.
    await page.evaluate(() => {
      const nativeFetch = window.fetch;
      window.__lockedCommonsRequests = 0;
      window.fetch = (url, options) => {
        if (!String(url).startsWith("https://commons.wikimedia.org/w/api.php?"))
          return nativeFetch(url, options);
        window.__lockedCommonsRequests++;
        return new Promise((resolve) => {
          window.__lateLockedCommons = () =>
            resolve(
              new Response(
                JSON.stringify({
                  query: {
                    pages: [
                      {
                        title: "File:Late-locked.png",
                        imageinfo: [
                          {
                            mime: "image/png",
                            url: "/late.png",
                            extmetadata: { LicenseShortName: { value: "CC0" } },
                          },
                        ],
                      },
                    ],
                  },
                }),
              ),
            );
        });
      };
    });
    await page.locator("#resynthesis-commons-search").click();
    await expect(page.locator("#resynthesis-commons-form")).toHaveAttribute(
      "aria-busy",
      "true",
    );
    await page.locator("#resynthesis-weights summary").click();
    const before = await page
      .locator("#output-canvas")
      .evaluate((canvas) => canvas.toDataURL());
    await page.locator("#resynthesis-weight-download").click();
    await requested;
    await expect(page.locator("#resynthesis-run")).toBeDisabled();
    await expect(page.locator("#resynthesis-image")).toBeDisabled();
    await expect(page.locator("#resynthesis-folder")).toBeDisabled();
    await expect(page.locator("#resynthesis-weight-download")).toBeDisabled();
    await expect(page.locator("#resynthesis-pack-select")).toBeDisabled();
    await expect(page.locator("#resynthesis-weight-clear")).toBeDisabled();
    await expect(page.locator("#resynthesis-weight-cancel")).toBeEnabled();
    const commonsControls = page.locator(
      "#resynthesis-commons-form input, #resynthesis-commons-form button, #resynthesis-commons-form select, [data-resynthesis-query], .resynthesis-commons-card button",
    );
    await expect(commonsControls).toHaveCount(8);
    for (const control of await commonsControls.all())
      await expect(control).toBeDisabled();
    await page.evaluate(() => {
      document
        .querySelector("#resynthesis-commons-form")
        .dispatchEvent(
          new Event("submit", { bubbles: true, cancelable: true }),
        );
      document
        .querySelector("#resynthesis-commons-license")
        .dispatchEvent(new Event("change", { bubbles: true }));
      for (const button of document.querySelectorAll(
        "[data-resynthesis-query], .resynthesis-commons-card button",
      ))
        button.dispatchEvent(new MouseEvent("click", { bubbles: true }));
      window.__lateLockedCommons();
    });
    await expect(page.locator(".resynthesis-commons-card")).toHaveCount(1);
    await expect(page.locator(".resynthesis-commons-card")).toContainText(
      "Locked-study.png",
    );
    await expect(page.locator("#resynthesis-commons-form")).not.toHaveAttribute(
      "aria-busy",
      "true",
    );
    await expect(page.locator("#resynthesis-commons-status")).toHaveText(
      "Search cancelled.",
    );
    expect(commonsQueries).toEqual(["weight-lock fixture"]);
    expect(await page.evaluate(() => window.__lockedCommonsRequests)).toBe(1);
    const study = page.locator('[data-resynthesis-study="still-life"]');
    await expect(study).toBeDisabled();
    await study.evaluate((button) =>
      button.dispatchEvent(new MouseEvent("click", { bubbles: true })),
    );
    await page
      .locator("#resynthesis-run")
      .evaluate((button) =>
        button.dispatchEvent(new MouseEvent("click", { bubbles: true })),
      );
    await expect(page.locator("#resynthesis-status")).toContainText(
      "Geometry study",
    );
    await expect(page.locator("#resynthesis-filmstrip button")).toHaveCount(4);
    expect(
      await page
        .locator("#output-canvas")
        .evaluate((canvas) => canvas.toDataURL()),
    ).toBe(before);
    await page.locator("#resynthesis-weight-cancel").click();
    await expect(page.locator("#resynthesis-weight-status")).toContainText(
      "cancelled",
    );
    await expect(page.locator("#resynthesis-run")).toBeEnabled();
    for (const control of await commonsControls.all())
      await expect(control).toBeEnabled();
    releaseHeld();
    expect(
      await page.evaluate(async () => {
        const { PackLoader } =
          await import("/assets/js/models/neural-resynthesis/pack-loader.js");
        return (await new PackLoader().list()).map((entry) => entry.id);
      }),
    ).toEqual([]);

    await page.locator("#resynthesis-weight-download").click();
    await expect(page.locator("#resynthesis-weight-status")).toContainText(
      "Integrity ready",
    );
    await expect(page.locator("#resynthesis-pack-select")).toHaveValue(
      manifest.id,
    );
    const accepted = await page.evaluate(async (id) => {
      const { PackLoader } =
        await import("/assets/js/models/neural-resynthesis/pack-loader.js");
      const record = await new PackLoader().inspect(id);
      return {
        verified: record.verified,
        ready: record.executionReady,
        profile: record.manifest.profiles.vae_roundtrip.artifacts,
        sources: record.manifest.artifacts.map((artifact) => artifact.source),
      };
    }, manifest.id);
    expect(accepted.verified).toBe(true);
    expect(accepted.ready).toBe(true);
    expect(accepted.profile).toEqual({
      vae_encoder: "vae_encoder",
      vae_decoder: "vae_decoder",
    });
    expect(accepted.sources).toEqual(
      manifest.artifacts.map((artifact) => artifact.source),
    );
    expect(artifactRequests).toHaveLength(3);
    await page.locator("#resynthesis-weight-clear").click();
    await expect(page.locator("#resynthesis-weight-status")).toContainText(
      "No neural weights",
    );
    await expect(page.locator("#resynthesis-pack-select")).toBeHidden();
    await expect(page.locator("#resynthesis-run")).toBeEnabled();
    const downloadPromise = page.waitForEvent("download");
    await page.locator("#resynthesis-diagnostics").click();
    const diagnosticsDownload = await downloadPromise;
    expect(diagnosticsDownload.suggestedFilename()).toBe(
      "neural-resynthesis-diagnostics.json",
    );
    const diagnostics = JSON.parse(
      await readFile(await diagnosticsDownload.path(), "utf8"),
    );
    expect(diagnostics.backend).toBe("WEBGL2 / SHADER BASELINE");
    expect(typeof diagnostics.capturedAt).toBe("string");
    expect(typeof diagnostics.browser).toBe("string");
    expect("packId" in diagnostics).toBe(true);
    expect("fallbackReason" in diagnostics).toBe(true);
  } finally {
    releaseHeld();
  }
});

test("model switching awaits the resynthesis release acknowledgement before activating another route", async ({
  page,
}) => {
  const errors = [];
  page.on("pageerror", (error) => errors.push(error.message));
  await openLab(page);
  await page.evaluate(async () => {
    const { NeuralResynthesisModel } =
      await import("/assets/js/models/neural-resynthesis.js");
    const original = NeuralResynthesisModel.prototype.deactivate;
    NeuralResynthesisModel.prototype.deactivate = async function () {
      await original.call(this);
      await new Promise((resolve) => {
        window.__b1FinishRelease = resolve;
      });
    };
  });
  try {
    await page.locator("#model-select").selectOption("folded-fractal");
    await expect
      .poll(() => page.evaluate(() => typeof window.__b1FinishRelease))
      .toBe("function");
    await expect(page.locator("#model-select")).toBeDisabled();
    await expect(page.locator("#active-route")).toContainText(
      "NEURAL RE-SYNTHESIS",
    );
    await expect(page.locator("#status-message")).toContainText(
      /waiting for neural worker release/i,
    );
    await expect(page.locator("#model-family")).toContainText(
      "Iterative still-image re-synthesis",
    );
    await page.evaluate(() => window.__b1FinishRelease());
    await expect(page.locator("#model-select")).toBeEnabled();
    await expect(page.locator("#model-select")).toHaveValue("folded-fractal");
    await expect(page.locator("#active-route")).toContainText("FOLDED");
    await expect(page.locator("#render-state")).toHaveText("FRAME READY");
    expect(errors).toEqual([]);
  } finally {
    await page.evaluate(() => window.__b1FinishRelease?.());
  }
});

test("an unconfirmed resynthesis release blocks replacement activation without an unhandled rejection", async ({
  page,
}) => {
  const errors = [];
  page.on("pageerror", (error) => errors.push(error.message));
  await openLab(page);
  await page.evaluate(async () => {
    const { NeuralResynthesisModel } =
      await import("/assets/js/models/neural-resynthesis.js");
    const original = NeuralResynthesisModel.prototype.deactivate;
    NeuralResynthesisModel.prototype.deactivate = async function () {
      await original.call(this);
      throw new Error("B1 mocked release acknowledgement failure");
    };
  });
  await page.locator("#model-select").selectOption("folded-fractal");
  await expect(page.locator("#render-state")).toHaveText("RELEASE UNCONFIRMED");
  await expect(page.locator("#model-select")).toBeDisabled();
  await expect(page.locator("#model-select")).toHaveValue("neural-resynthesis");
  await expect(page.locator("#active-route")).toContainText(
    "NEURAL RE-SYNTHESIS",
  );
  await expect(page.locator("#status-message")).toContainText(
    /release unconfirmed/i,
  );
  await expect(page.locator("#status-message")).toContainText(
    "B1 mocked release acknowledgement failure",
  );
  await page.locator("#model-select").evaluate((select) => {
    select.value = "fractal-functions";
    select.dispatchEvent(new Event("change", { bubbles: true }));
  });
  await expect(page.locator("#model-select")).toBeDisabled();
  await expect(page.locator("#model-select")).toHaveValue("neural-resynthesis");
  await expect(page.locator("#active-route")).toContainText(
    "NEURAL RE-SYNTHESIS",
  );
  await expect(page.locator("#render-state")).toHaveText("RELEASE UNCONFIRMED");
  await expect(page.locator("#status-message")).toContainText(
    /release unconfirmed/i,
  );
  await page.locator("#reset-parameters").click();
  await expect(page.locator("#status-message")).toContainText(
    /release unconfirmed/i,
  );
  await expect(page.locator("#render-state")).toHaveText("RELEASE UNCONFIRMED");
  expect(errors).toEqual([]);
});
