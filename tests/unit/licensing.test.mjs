import test from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";

const root = new URL("../../", import.meta.url);
const read = (relative) => readFile(new URL(relative, root), "utf8");

test("application package and lockfile identify the MIT source license", async () => {
  const info = JSON.parse(await read("package.json"));
  const lock = JSON.parse(await read("package-lock.json"));
  assert.equal(info.license, "MIT");
  assert.equal(lock.packages[""].license, info.license);
  assert.match(await read("LICENSE"), /^MIT License\n/);
});

test("original study scenes retain their MIT notice and contain no remote resources", async () => {
  assert.match(
    await read("assets/studies/neural-resynthesis/NOTICE.md"),
    /MIT/,
  );
  for (const name of ["geometry", "still-life", "fine-lines"]) {
    const scene = await read(`assets/studies/neural-resynthesis/${name}.svg`);
    assert.match(scene, /Original gl-bench study scene/);
    assert.doesNotMatch(
      scene,
      /<(?:script|image|foreignObject)\b|(?:href|src)=/i,
    );
  }
});
