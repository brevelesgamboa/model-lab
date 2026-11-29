import test from "node:test";
import assert from "node:assert/strict";
import {
  resolveFullResImageUrl,
  searchCommons,
} from "../../assets/js/core/commons-search.js";
import { computeCropRect } from "../../assets/js/studio/nca-trainer-controller.js";

test("searchCommons requests size and mime and exposes original metadata", async () => {
  let requestedUrl = "";
  const results = await searchCommons("brick texture", {
    fetchImpl: async (url) => {
      requestedUrl = String(url);
      return {
        ok: true,
        async json() {
          return {
            query: {
              pages: [
                {
                  title: "File:Brick_wall.jpg",
                  imageinfo: [
                    {
                      url: "https://upload.wikimedia.org/full/Brick_wall.jpg",
                      thumburl:
                        "https://upload.wikimedia.org/thumb/420px-Brick_wall.jpg",
                      descriptionurl:
                        "https://commons.wikimedia.org/wiki/File:Brick_wall.jpg",
                      width: 2400,
                      height: 1600,
                      size: 1850000,
                      mime: "image/jpeg",
                      extmetadata: {
                        LicenseShortName: { value: "CC BY 4.0" },
                        Artist: { value: "<a>Photographer</a>" },
                      },
                    },
                  ],
                },
              ],
            },
          };
        },
      };
    },
  });

  const parsed = new URL(requestedUrl);
  assert.equal(parsed.searchParams.get("iiprop"), "url|size|mime|extmetadata");
  assert.equal(parsed.searchParams.get("iiurlwidth"), "420");
  assert.equal(results.length, 1);
  assert.deepEqual(
    {
      title: results[0].title,
      originalUrl: results[0].originalUrl,
      thumbnailUrl: results[0].thumbnailUrl,
      width: results[0].width,
      height: results[0].height,
      bytes: results[0].bytes,
      mime: results[0].mime,
      artist: results[0].artist,
    },
    {
      title: "Brick_wall.jpg",
      originalUrl: "https://upload.wikimedia.org/full/Brick_wall.jpg",
      thumbnailUrl: "https://upload.wikimedia.org/thumb/420px-Brick_wall.jpg",
      width: 2400,
      height: 1600,
      bytes: 1850000,
      mime: "image/jpeg",
      artist: "Photographer",
    },
  );
});

test("resolveFullResImageUrl uses originalUrl for safe web images and queries 1920px rendition otherwise", async () => {
  let apiCalls = 0;
  const directUrl = await resolveFullResImageUrl(
    {
      title: "Safe_texture.png",
      pageTitle: "File:Safe_texture.png",
      originalUrl: "https://upload.wikimedia.org/full/Safe_texture.png",
      thumbnailUrl: "https://upload.wikimedia.org/thumb/420px.png",
      width: 3000,
      height: 2000,
      bytes: 4 * 1024 * 1024,
      mime: "image/png",
    },
    {
      fetchImpl: async () => {
        apiCalls += 1;
        throw new Error("Should not fetch API for safe web original.");
      },
    },
  );
  assert.equal(
    directUrl,
    "https://upload.wikimedia.org/full/Safe_texture.png",
  );
  assert.equal(apiCalls, 0);

  for (const item of [
    {
      title: "Huge.jpg",
      pageTitle: "File:Huge.jpg",
      originalUrl: "https://upload.wikimedia.org/full/Huge.jpg",
      thumbnailUrl: "https://upload.wikimedia.org/thumb/420px-Huge.jpg",
      width: 6000,
      height: 4000,
      bytes: 5 * 1024 * 1024,
      mime: "image/jpeg",
    },
    {
      title: "Heavy.png",
      pageTitle: "File:Heavy.png",
      originalUrl: "https://upload.wikimedia.org/full/Heavy.png",
      thumbnailUrl: "https://upload.wikimedia.org/thumb/420px-Heavy.png",
      width: 2048,
      height: 2048,
      bytes: 14 * 1024 * 1024,
      mime: "image/png",
    },
    {
      title: "Scan.tif",
      pageTitle: "File:Scan.tif",
      originalUrl: "https://upload.wikimedia.org/full/Scan.tif",
      thumbnailUrl: "https://upload.wikimedia.org/thumb/420px-Scan.tif.jpg",
      width: 2000,
      height: 1500,
      bytes: 3 * 1024 * 1024,
      mime: "image/tiff",
    },
  ]) {
    let queryUrl = "";
    const resolved = await resolveFullResImageUrl(item, {
      fetchImpl: async (url) => {
        queryUrl = String(url);
        return {
          ok: true,
          async json() {
            return {
              query: {
                pages: [
                  {
                    imageinfo: [
                      {
                        thumburl: `https://upload.wikimedia.org/rendition/1920px-${item.title}.jpg`,
                        url: item.originalUrl,
                      },
                    ],
                  },
                ],
              },
            };
          },
        };
      },
    });
    const parsed = new URL(queryUrl);
    assert.equal(parsed.searchParams.get("prop"), "imageinfo");
    assert.equal(parsed.searchParams.get("iiprop"), "url");
    assert.equal(parsed.searchParams.get("iiurlwidth"), "1920");
    assert.equal(parsed.searchParams.get("origin"), "*");
    assert.equal(parsed.searchParams.get("titles"), item.pageTitle);
    assert.equal(
      resolved,
      `https://upload.wikimedia.org/rendition/1920px-${item.title}.jpg`,
    );
  }
});

test("computeCropRect strictly clamps square crop inside image bounds at all zoom levels and borders", () => {
  for (const [sourceWidth, sourceHeight] of [
    [2400, 1200],
    [1200, 2400],
    [1920, 1080],
    [512, 512],
  ]) {
    for (const zoom of [1, 1.35, 1.7, 2.5, 6]) {
      for (const centerX of [0, 0.001, 0.5, 0.999, 1]) {
        for (const centerY of [0, 0.001, 0.5, 0.999, 1]) {
          const rect = computeCropRect({
            sourceWidth,
            sourceHeight,
            zoom,
            centerX,
            centerY,
          });
          assert.ok(rect.sx >= 0);
          assert.ok(rect.sy >= 0);
          assert.ok(rect.sx + rect.side <= sourceWidth);
          assert.ok(rect.sy + rect.side <= sourceHeight);
          assert.ok(rect.side > 0);
        }
      }
    }
  }
  const topLeft = computeCropRect({
    sourceWidth: 2000,
    sourceHeight: 1000,
    zoom: 2,
    centerX: 0,
    centerY: 0,
  });
  assert.equal(topLeft.sx, 0);
  assert.equal(topLeft.sy, 0);
  assert.equal(topLeft.side, 500);
});
