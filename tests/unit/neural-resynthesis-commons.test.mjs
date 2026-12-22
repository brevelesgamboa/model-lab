import test from "node:test";
import assert from "node:assert/strict";
import { commonsHttpUrl } from "../../assets/js/app/commons-browser.js";

test("Commons URLs allow absolute HTTP(S) and reject unsafe schemes or malformed URLs", () => {
  for (const url of [
    "https://upload.wikimedia.org/wikipedia/commons/a/a0/Study.jpg",
    "https://commons.wikimedia.org/wiki/File:Study.jpg",
    "http://127.0.0.1:8080/study.png",
  ])
    assert.equal(commonsHttpUrl(url), url);
  for (const url of [
    undefined,
    null,
    {},
    "",
    "  ",
    "not a URL",
    "/relative.png",
    "https://",
    "javascript:alert(1)",
    "JaVaScRiPt:alert(1)",
    "data:image/svg+xml,<svg/>",
    "blob:https://commons.wikimedia.org/id",
    "file:///etc/passwd",
    "//example.test/a.png",
    "https://user:pass@example.test/a.png",
    "https://example.test/\nimage.png",
  ])
    assert.equal(commonsHttpUrl(url), null, String(url));
});
