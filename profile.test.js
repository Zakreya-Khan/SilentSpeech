import test from "node:test";
import assert from "node:assert/strict";
import {
  compare,
  train,
  predict,
  signature,
  normalize,
} from "./public/profile.js";
function features(offset = 0, length = 50) {
  return {
    length,
    seq: Array.from({ length: 16 }, (_, i) => ({
      motion: Array.from({ length: 24 }, (_, j) =>
        j === i + offset ? 100 : 0,
      ),
      tokens: { [i + offset * 20]: 100 },
    })),
  };
}
test("fresh takes can correct a prediction without receiving a prompt", () => {
  const samples = train([], "Hello world!", features());
  const fresh = features(0, 53);
  fresh.seq[4] = fresh.seq[5];
  assert.equal(predict(samples, fresh, "yellow"), "Hello world!");
  assert.equal(predict(samples, features(2), "other"), "other");
  assert.equal(predict(samples, null, "fallback"), "fallback");
  assert.equal(predict(samples, features(0, 120), "long"), "long");
});
test("ambiguous matches fall back to the general model", () => {
  const samples = train(train([], "First", features()), "Second", features());
  assert.equal(predict(samples, features(), "uncertain"), "uncertain");
});
test("training rotates the oldest take, without mutating the original list", () => {
  let data = [];
  for (let i = 0; i < 7; i++)
    data = train(data, i % 2 ? "Yes." : "yes", features(0, 40 + i));
  assert.equal(data.length, 6);
  assert.equal(data[0].sample.length, 41);
  assert.throws(() => train(data, "yes", features(0, 46)), /Already/);
  assert.equal(normalize("I'll   be back!"), "ill be back");
});
test("static video rejected even if the network emits speech", () => {
  const x = new Float32Array(32 * 7744),
    logs = new Float32Array(32 * 20);
  assert.equal(signature(x, logs, 20), null);
  for (let i = 0; i < 32; i++)
    for (let j = 28; j < 60; j++)
      x.fill(Math.sin(i), i * 7744 + j * 88 + 20, i * 7744 + j * 88 + 44);
  const sample = signature(x, logs, 20);
  assert.ok(sample);
  assert.ok(compare(sample, sample) > 0.95);
  assert.ok(!JSON.stringify(sample).includes("pixels"));
});
