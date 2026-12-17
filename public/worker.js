import { signature } from "./profile.js";
import * as ort from "./ort.wasm.min.mjs";
import { decode, prepare } from "./core.js";
import { geometry } from "./mesh.js";
import { beam, languageModel } from "./beam.js";
import { adapt, fit } from "./neural.js";
ort.env.wasm.numThreads = Math.min(4, navigator.hardwareConcurrency || 1);
ort.env.wasm.wasmPaths = new URL("/", location.href).href;
try {
  const tokens = await (await fetch("/models/tokens.json")).json();
  const lm = languageModel(await (await fetch("/models/bigrams.txt")).text());
  const session = await ort.InferenceSession.create(
    "/models/lipread_ctc.int8.onnx",
    { executionProviders: ["wasm"] },
  );
  let net = null;
  self.onmessage = async ({
    data: { frames, w, h, pairs, personal, test },
  }) => {
    try {
      if (pairs) {
        net = fit(pairs);
        postMessage({
          trained: true,
          classes: net?.ids.length || 0,
          count: pairs.length,
        });
        return;
      }
      const x = prepare(frames, w, h);
      const features = geometry(frames, x.length / 7744);
      frames.length = 0;
      const video = new ort.Tensor("float32", x, [
        1,
        1,
        features.length,
        88,
        88,
      ]);
      const { log_probs } = await session.run({ video });
      const logs = log_probs.data;
      const sample = signature(x, logs, tokens.length);
      const scores =
        personal && sample ? adapt(net, features, logs, tokens.length) : logs;
      const candidates = beam(scores, tokens, lm);
      const context = test && net ? beam(logs, tokens, lm) : candidates;
      const text = decode(logs, tokens);
      const alignment =
        sample && !test ? { features, logs: logs.slice() } : null;
      postMessage(
        { text, sample, alignment, candidates, context: context[0] || "" },
        alignment ? [alignment.logs.buffer] : [],
      );
    } catch (e) {
      postMessage({ error: e.message });
    }
  };
  postMessage({ ready: true, tokens });
} catch (e) {
  postMessage({ fatal: e.message });
}
