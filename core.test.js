import test from "node:test";
import assert from "node:assert/strict";
import { decode, prepare, alignment } from "./public/core.js";

test("CTC merges repeats but preserves duplicates separated by blanks", () => {
  const tokens = ["<blank>", "<unk>", "▁I", "▁SEE", "▁YOU", "<eos>"];
  const data = [0, 2, 2, 3, 0, 3, 4, 5].flatMap((i) =>
    tokens.map((_, k) => (i === k ? 0 : -5)),
  );
  assert.equal(decode(data, tokens), "I see see you");
});
const points = [
  [102.074, 94.272],
  [156.361, 93.578],
  [129.004, 135.903],
  [129.313, 157.823],
];
const pixels = new Uint8Array(256 * 256).fill(128);
const frames = Array.from({ length: 31 }, (_, i) => ({
  points,
  pixels,
  t: (i * 1000) / 30,
}));
test("alignment handles scale, translation and rotation", () => {
  const rotated = points.map(([x, y]) => [10 - 2 * y, 7 + 2 * x]);
  const [a, b, x, y] = alignment([{ points: rotated }], 0);
  assert.ok(Math.abs(a) < 1e-6 && Math.abs(b - 2) < 1e-6);
  assert.ok(
    Math.abs(x - rotated[3][0]) < 1e-6 && Math.abs(y - rotated[3][1]) < 1e-6,
  );
});
test("samples 25 fps and normalizes grayscale", () => {
  const result = prepare(frames, 256, 256);
  assert.equal(result.length, 26 * 88 * 88);
  assert.ok(
    result.every((x) => Math.abs(x - (128 / 255 - 0.421) / 0.165) < 1e-6),
  );
});
test("rejects missing frames and short clips", () => {
  assert.throws(() => prepare(frames.slice(0, 3), 256, 256), /longer/);
  assert.throws(
    () =>
      prepare(
        frames.filter((_, i) => i < 10 || i > 20),
        256,
        256,
      ),
    /Lost/,
  );
});
