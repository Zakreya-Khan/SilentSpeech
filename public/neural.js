// Segment labels into vocabulary pieces, preferring whole words.
export function tokenizer(tokens) {
  const ids = new Map(tokens.map((v, i) => [v, i]));
  const longest = Math.max(...tokens.map((t) => t.length));
  return (label) => {
    const words =
      label
        .toUpperCase()
        .replaceAll("’", "'")
        .match(/[A-Z0-9']+/g) || [];
    const text = words.map((w) => "▁" + w).join("");
    const best = [[]];
    for (let i = 0; i < text.length; i++) {
      if (!best[i]) continue;
      for (let j = i + 1; j <= Math.min(text.length, i + longest); j++) {
        const id = ids.get(text.slice(i, j));
        if (
          id > 1 &&
          id < tokens.length - 1 &&
          (!best[j] || best[j].length > best[i].length + 1)
        )
          best[j] = [...best[i], id];
      }
    }
    return best[text.length] || [];
  };
}

// CTC Viterbi alignment of approved text to the frozen network's frame scores.
// Blank states separate duplicate tokens. Store one peak per target piece.
export function align(ids, logs, size, features) {
  if (!ids.length || ids.length > features.length) return [];
  const chain = [0, ...ids.flatMap((id) => [id, 0])];
  let prev = chain.map(() => -Infinity);
  prev[0] = 0;
  const back = [];
  for (let t = 0; t < features.length; t++) {
    const path = [];
    const row = chain.map((id, j) => {
      let k = j;
      if (j && prev[j - 1] > prev[k]) k = j - 1;
      if (j > 1 && id && id !== chain[j - 2] && prev[j - 2] > prev[k])
        k = j - 2;
      path.push(k);
      return prev[k] + logs[t * size + id];
    });
    back.push(path);
    prev = row;
  }
  let j = chain.length - 1;
  if (prev[j - 1] > prev[j]) j--;
  if (!Number.isFinite(prev[j])) return [];
  const peaks = [];
  for (let t = back.length - 1; t >= 0; t--) {
    if (j % 2) {
      const id = chain[j],
        k = (j - 1) / 2;
      if (
        peaks[k] === undefined ||
        logs[t * size + id] > logs[peaks[k] * size + id]
      )
        peaks[k] = t;
    }
    j = back[t][j];
  }
  return ids.map((id, i) => ({ id, x: features[peaks[i]] }));
}

function vector(raw) {
  const scale = Math.max(50, Math.hypot(...raw));
  return Float32Array.from(raw, (v) => v / scale);
}
function dot(w, x) {
  let s = 0;
  for (let j = 0; j < x.length; j++) s += w[j] * x[j];
  return s;
}
// A small two-layer visual adapter. Replay every retained example on each
// change, so deleting a take also removes its contribution to the weights.
export function fit(pairs, epochs = 24) {
  const ids = [...new Set(pairs.map((p) => p.id))];
  if (ids.length < 2) return null;
  let seed = 37;
  const random = () =>
    (seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 4294967296;
  const matrix = (r, c) =>
    Array.from({ length: r }, () =>
      Float32Array.from({ length: c }, () => (random() - 0.5) * 0.35),
    );
  const hidden = matrix(32, pairs[0].x.length),
    output = matrix(ids.length, 32);
  const examples = pairs.map(({ id, x }) => ({
    y: ids.indexOf(id),
    x: vector(x),
  }));
  const forward = (x) => {
    const h = hidden.map((w) => Math.tanh(dot(w, x)));
    const z = output.map((w) => dot(w, h));
    const max = Math.max(...z),
      p = z.map((v) => Math.exp(v - max)),
      sum = p.reduce((a, b) => a + b, 0);
    return { h, p: p.map((v) => v / sum) };
  };
  for (let e = 0; e < epochs; e++) {
    const eta = 0.16 / (1 + e * 0.06);
    for (let i = examples.length - 1; i >= 0; i--) {
      const k = Math.floor(random() * (i + 1));
      [examples[i], examples[k]] = [examples[k], examples[i]];
      const { x, y } = examples[i],
        { h, p } = forward(x);
      const dh = new Float32Array(h.length);
      for (let j = 0; j < p.length; j++) {
        const grad = eta * (p[j] - Number(y === j));
        for (let l = 0; l < h.length; l++) {
          dh[l] += grad * output[j][l];
          output[j][l] -= grad * h[l];
        }
      }
      for (let l = 0; l < h.length; l++) {
        const grad = dh[l] * (1 - h[l] ** 2);
        for (let m = 0; m < x.length; m++) hidden[l][m] -= grad * x[m];
      }
    }
  }
  return { ids, probabilities: (raw) => forward(vector(raw)).p };
}
export function adapt(net, features, logs, size) {
  if (!net) return logs;
  const out = logs.slice();
  for (let t = 0; t < features.length; t++) {
    const i = t * size;
    if (logs[i] > -0.005) continue;
    const p = net.probabilities(features[t]);
    for (let k = 0; k < p.length; k++) {
      const at = i + net.ids[k];
      // Bounded likelihood-ratio boost. Do not replace strong visual evidence.
      out[at] += Math.min(2.4, Math.max(0, 0.85 * Math.log(p[k] * p.length)));
    }
  }
  return out;
}
