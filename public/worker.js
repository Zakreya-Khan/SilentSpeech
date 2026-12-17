import { signature } from "./profile.js";
import * as ort from "./ort.wasm.min.mjs";
import { decode, prepare } from "./core.js";
ort.env.wasm.numThreads = Math.min(4, navigator.hardwareConcurrency || 1);
ort.env.wasm.wasmPaths = new URL("/", location.href).href;
try {
  const tokens = await (await fetch("/models/tokens.json")).json();
  const session = await ort.InferenceSession.create(
    "/models/lipread_ctc.int8.onnx",
    { executionProviders: ["wasm"] },
  );
  self.onmessage = async ({ data: { frames, w, h } }) => {
    try {
      const x = prepare(frames, w, h);
      frames.length = 0;
      const video = new ort.Tensor("float32", x, [
        1,
        1,
        x.length / 7744,
        88,
        88,
      ]);
      const { log_probs } = await session.run({ video });
      postMessage({
        text: decode(log_probs.data, tokens),
        sample: signature(x, log_probs.data, tokens.length),
      });
    } catch (e) {
      postMessage({ error: e.message });
    }
  };
  postMessage({ ready: true });
} catch (e) {
  postMessage({ fatal: e.message });
}
