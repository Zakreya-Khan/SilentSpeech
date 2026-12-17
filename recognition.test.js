import test from "node:test";
import assert from "node:assert/strict";
import { tokenizer, align, fit, adapt } from "./public/neural.js";
import { measure, geometry } from "./public/mesh.js";
import { edits, evaluation, prompts, normalize } from "./public/profile.js";
import { beam, languageModel } from "./public/beam.js";

const vocab = [
  "<blank>",
  "<unk>",
  "▁GOOD",
  "▁MORNING",
  "▁WALK",
  "▁",
  "G",
  "<eos>",
];
const frame = (...entries) => {
  const scores = new Float32Array(vocab.length).fill(-30);
  for (const [id, value] of entries) scores[id] = value;
  return [...scores];
};
const clear = (id) => frame([id, 0]);
const empty = clear(0);
test("token labels and forced alignment preserve repeats, reject impossible paths", () => {
  const ids = tokenizer(vocab)("Good, good morning!");
  assert.deepEqual(ids, [2, 2, 3]);
  const logs = [clear(2), empty, clear(2), clear(3)].flat();
  const features = [[1], [2], [3], [4]];
  assert.deepEqual(
    align(ids, logs, 8, features).map((p) => p.x),
    [[1], [3], [4]],
  );
  assert.deepEqual(align(ids, logs, 8, features.slice(0, 3)), []);
});
test("beam merges repeats, splits on blanks and keeps runner up", () => {
  assert.equal(
    beam([...clear(2), ...clear(2), ...empty, ...clear(2)], vocab, () => 0)[0],
    "Good good",
  );
  assert.deepEqual(
    beam(empty, vocab, () => 0),
    [],
  );
  const logs = [...clear(2), ...frame([3, -0.78], [4, -0.62])];
  assert.equal(beam(logs, vocab, () => 0)[0], "Good walk");
  assert.deepEqual(
    beam(
      logs,
      vocab,
      languageModel(
        "good morning\t4000000\na walk\t4000000\nto the\t9000000000",
      ),
    ),
    ["Good morning", "Good walk"],
  );
});
test("neural adaptation changes a new sequence without phrase matching", () => {
  const pairs = Array.from({ length: 12 }, (_, i) =>
    i % 2 ? { id: 3, x: [100, 0] } : { id: 4, x: [0, 100] },
  );
  const net = fit(pairs);
  const features = [
    [0, 0],
    [93, 7],
  ];
  const scores = Float32Array.from([
    ...clear(2),
    ...frame([3, -0.78], [4, -0.62]),
  ]);
  assert.ok(net.probabilities(features[1])[net.ids.indexOf(3)] > 0.9);
  assert.equal(
    beam(adapt(net, features, scores, 8), vocab, () => 0)[0],
    "Good morning",
  );
  assert.equal(beam(scores, vocab, () => 0)[0], "Good walk");
  assert.equal(fit([]), null);
  assert.deepEqual(
    fit(pairs).probabilities(features[1]),
    net.probabilities(features[1]),
  );
});
test("mouth vectors are translation invariant and time dependent", () => {
  const face = Array.from({ length: 478 }, () => ({ x: 0.5, y: 0.6 }));
  for (const i of [33, 133]) face[i] = { x: 0.4, y: 0.4 };
  for (const i of [362, 263]) face[i] = { x: 0.6, y: 0.4 };
  const a = measure(face, 640, 480);
  const b = measure(
    face.map((p) => ({ ...p, x: p.x + 0.1 })),
    640,
    480,
  );
  assert.ok(a.shape.every((x, i) => Math.abs(x - b.shape[i]) < 1e-6));
  face[14].y += 0.04;
  const open = measure(face, 640, 480);
  const rows = geometry(
    [
      { ...a, t: 0 },
      { ...open, t: 40 },
    ],
    2,
  );
  assert.equal(rows[0].length, 120);
  assert.notDeepEqual(rows[0], rows[1]);
  assert.equal(measure(face, 100, 100), null);
});
test("evaluation prompts are distinct, edits penalize insertion, deletion and substitution", () => {
  assert.equal(new Set([...prompts, ...evaluation].map(normalize)).size, 44);
  assert.deepEqual(edits("Good morning", "good"), [1, 2]);
  assert.deepEqual(edits("Good morning", "good walk today"), [2, 2]);
  assert.deepEqual(edits("Yes", ""), [1, 1]);
});
