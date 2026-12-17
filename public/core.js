// Eye, nose and mouth centers from Auto-AVSR's MediaPipe mean face.
const ref = [
  [102.074, 94.272],
  [156.361, 93.578],
  [129.004, 135.903],
  [129.313, 157.823],
];
const mean = (pts) =>
  pts.reduce(
    ([x, y], [a, b]) => [x + a / pts.length, y + b / pts.length],
    [0, 0],
  );
const [cx, cy] = mean(ref);

// Inverse similarity transform. Fit the average face shape in a short
// window, but retain current head translation so motion stays in sync.
export function alignment(frames, i) {
  const r = Math.min(6, i, frames.length - 1 - i);
  const window = frames.slice(i - r, i + r + 1);
  const smooth = ref.map((_, k) => mean(window.map((f) => f.points[k])));
  const [x, y] = mean(smooth),
    [u, v] = mean(frames[i].points);
  let a = 0,
    b = 0,
    d = 0;
  ref.forEach(([X, Y], k) => {
    X -= cx;
    Y -= cy;
    const dx = smooth[k][0] - x,
      dy = smooth[k][1] - y;
    a += dx * X + dy * Y;
    b += dy * X - dx * Y;
    d += X * X + Y * Y;
  });
  return [a / d, b / d, u + smooth[3][0] - x, v + smooth[3][1] - y];
}

export function prepare(frames, w, h) {
  const duration = frames.at(-1).t - frames[0].t;
  const n = Math.min(250, Math.round(duration / 40) + 1);
  if (n < 16 || frames.length < n * 0.6)
    throw Error("Try a longer phrase in brighter light.");
  const output = new Float32Array(n * 88 * 88);
  let j = 0,
    p = 0;
  for (let k = 0; k < n; k++) {
    const t = frames[0].t + k * 40;
    while (j + 1 < frames.length && t > (frames[j].t + frames[j + 1].t) / 2)
      j++;
    if (Math.abs(t - frames[j].t) > 100)
      throw Error("Lost sight of your face. Please try again.");
    const [a, b, mx, my] = alignment(frames, j);
    const pixels = frames[j].pixels;
    for (let y = -44; y < 44; y++)
      for (let x = -44; x < 44; x++) {
        const u = mx + a * x - b * y,
          v = my + b * x + a * y;
        if (u < 0 || v < 0 || u >= w - 1 || v >= h - 1)
          throw Error("Move back and center your face.");
        const l = Math.floor(u),
          m = Math.floor(v),
          idx = m * w + l;
        const dx = u - l,
          dy = v - m;
        const top = pixels[idx] * (1 - dx) + pixels[idx + 1] * dx;
        const bottom = pixels[idx + w] * (1 - dx) + pixels[idx + w + 1] * dx;
        output[p++] = ((top * (1 - dy) + bottom * dy) / 255 - 0.421) / 0.165;
      }
  }
  return output;
}

export function decode(data, tokens) {
  const size = tokens.length;
  let prev = -1,
    text = "";
  for (let i = 0; i < data.length; i += size) {
    let id = 0;
    for (let j = 1; j < size; j++) if (data[i + j] > data[i + id]) id = j;
    if (id !== prev && id > 1 && id < size - 1) text += tokens[id];
    prev = id;
  }
  return text
    .replaceAll("▁", " ")
    .trim()
    .toLowerCase()
    .replace(/^./, (s) => s.toUpperCase())
    .replace(/\bi\b/g, "I");
}
