import { createServer } from "node:http";
import { createReadStream } from "node:fs";
import { mkdir, rename, stat } from "node:fs/promises";
import { createHash } from "node:crypto";
import { execFile } from "node:child_process";
import { promisify } from "node:util";
import { fileURLToPath } from "node:url";

process.chdir(fileURLToPath(new URL(".", import.meta.url)));
const base =
  "https://huggingface.co/eschmechel/auto-avsr-lrs3-vsr-int8-onnx/resolve/9359b251b8d9b8e2d63bada99013bb92eee3b087/";
const models = {
  "mesh.task": [
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
    "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
  ],
  "bigrams.txt": [
    "https://norvig.com/ngrams/count_2w.txt",
    "781c0596c3eea532d30bef9f3dba1d5137d652f00376260822c761a7584dfb8c",
  ],
  "tokens.json": [
    base + "tokens.json",
    "97f0f20cfebadaf51f7cdb9e7a26835fa0fbd6a956701434e899a4f9934d979c",
  ],
  "lipread_ctc.int8.onnx": [
    base + "lipread_ctc.int8.onnx",
    "da02d72ee472eb3d7d50f7dd309bfe81973acb4cac8bb770dd86aa97872f195b",
  ],
};
async function digest(path) {
  const hash = createHash("sha256");
  for await (const data of createReadStream(path)) hash.update(data);
  return hash.digest("hex");
}
await mkdir("public/models", { recursive: true });
for (const [name, [url, sha]] of Object.entries(models)) {
  const path = "public/models/" + name;
  if ((await digest(path).catch(() => null)) === sha) continue;
  console.log("Downloading", name);
  await promisify(execFile)("curl", [
    "-fsSL",
    "--retry",
    "2",
    url,
    "-o",
    path + ".part",
  ]);
  if ((await digest(path + ".part")) !== sha)
    throw Error("Model checksum failed for " + name);
  await rename(path + ".part", path);
}
const files = new Map();
function mount(prefix, root, names) {
  for (const name of names.split(" "))
    files.set("/" + prefix + name, root + "/" + name);
}
mount(
  "",
  "public",
  "index.html style.css app.js core.js worker.js profile.js practice.js neural.js beam.js mesh.js",
);
mount("models/", "public/models", Object.keys(models).join(" "));
mount(
  "",
  "node_modules/@mediapipe/tasks-vision",
  "vision_bundle.mjs wasm/vision_wasm_internal.js wasm/vision_wasm_internal.wasm wasm/vision_wasm_nosimd_internal.js wasm/vision_wasm_nosimd_internal.wasm",
);
mount(
  "",
  "node_modules/onnxruntime-web/dist",
  "ort.wasm.min.mjs ort-wasm-simd-threaded.mjs ort-wasm-simd-threaded.wasm",
);
const types = {
  html: "text/html",
  css: "text/css",
  js: "text/javascript",
  mjs: "text/javascript",
  json: "application/json",
  wasm: "application/wasm",
};
const host = "127.0.0.1",
  port = 4178;
createServer(async (req, res) => {
  const path = files.get(req.url === "/" ? "/index.html" : req.url);
  if (!path || req.headers.host !== host + ":" + port || req.method !== "GET")
    return res.writeHead(404).end();
  const info = await stat(path).catch(() => null);
  if (!info) return res.writeHead(404).end();
  res.writeHead(200, {
    "Content-Type": types[path.split(".").pop()] || "application/octet-stream",
    "Content-Length": info.size,
    "Cross-Origin-Opener-Policy": "same-origin",
    "Cross-Origin-Embedder-Policy": "require-corp",
    "Permissions-Policy": "microphone=(), camera=(self)",
    "Content-Security-Policy":
      "default-src 'self'; img-src 'self' data:; script-src 'self' 'wasm-unsafe-eval' blob:; worker-src 'self' blob:; frame-ancestors 'none'; object-src 'none'",
  });
  createReadStream(path).pipe(res);
}).listen(port, host, () => {
  const url = "http://" + host + ":" + port;
  console.log("Silent Speech running at", url);
  if (process.argv.includes("--open"))
    execFile("open", ["-a", "Google Chrome", url]);
});
