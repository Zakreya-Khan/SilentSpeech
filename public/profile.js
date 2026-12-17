// Compact features from the visual encoder's token probabilities and
// time-varying mouth contrast. No source frames or audio in the profile.
export const prompts = [
  "Can you give me a minute?",
  "I need some water.",
  "Thank you for your help.",
  "Could you say that again?",
  "I'll be right back.",
  "What time is it?",
  "Please open the window.",
  "I'm ready to go.",
  "Let's meet tomorrow morning.",
  "Can you send me a message?",
  "I don't understand.",
  "How was your day?",
];
export const normalize = (s) =>
  s
    .toLowerCase()
    .replace(/[^a-z0-9 ]/g, "")
    .trim()
    .replace(/ +/g, " ");
const bins = 16;
function unit(a) {
  const n = Math.hypot(...a) || 1;
  return a.map((x) => Math.round((100 * x) / n));
}
export function signature(x, logs, size) {
  const length = x.length / 7744;
  const rows = [];
  for (let i = 0; i < length; i++) {
    const row = [];
    // 6 x 4 grid over the central 48 x 32 pixels.
    for (let y = 28; y < 60; y += 8)
      for (let z = 20; z < 68; z += 8) {
        let sum = 0;
        for (let v = y; v < y + 8; v++)
          for (let u = z; u < z + 8; u++) sum += x[i * 7744 + 88 * v + u];
        row.push(sum / 64);
      }
    const avg = row.reduce((a, b) => a + b) / row.length;
    rows.push(row.map((v) => v - avg));
  }
  const mean = rows[0].map(
    (_, k) => rows.reduce((s, row) => s + row[k], 0) / length,
  );
  const seq = [];
  let energy = 0,
    signal = 0;
  for (let i = 0; i < bins; i++) {
    const lo = Math.floor((i * length) / bins),
      hi = Math.floor(((i + 1) * length) / bins);
    const motion = mean.map(
      (m, k) =>
        rows.slice(lo, hi).reduce((s, r) => s + r[k], 0) / (hi - lo) - m,
    );
    energy += motion.reduce((s, v) => s + v * v, 0);
    const best = [];
    for (let id = 2; id < size - 1; id++) {
      let peak = -Infinity;
      for (let j = lo; j < hi; j++) peak = Math.max(peak, logs[j * size + id]);
      if (best.length === 12 && peak <= best[11].peak) continue;
      best.push({ id, peak });
      best.sort((a, b) => b.peak - a.peak);
      if (best.length > 12) best.pop();
    }
    signal += Math.exp(best[0].peak);
    const weights = unit(
      best.map((t) => Math.exp((t.peak - best[0].peak) / 3)),
    );
    seq.push({
      motion: unit(motion),
      tokens: Object.fromEntries(best.map(({ id }, k) => [id, weights[k]])),
    });
  }
  return energy / (bins * 24) > 0.002 && signal > 0.12 ? { length, seq } : null;
}
function similarity(a, b) {
  let token = 0,
    motion = 0;
  for (const key in a.tokens) token += a.tokens[key] * (b.tokens[key] || 0);
  for (let i = 0; i < a.motion.length; i++) motion += a.motion[i] * b.motion[i];
  return (0.72 * token + 0.28 * motion) / 10000;
}
// Banded dynamic time warping allows modest changes in articulation speed.
export function compare(a, b) {
  const ratio = Math.min(a.length, b.length) / Math.max(a.length, b.length);
  if (ratio < 0.55) return 0;
  const prev = new Float64Array(bins + 1).fill(Infinity);
  prev[0] = 0;
  for (let i = 1; i <= bins; i++) {
    const row = new Float64Array(bins + 1).fill(Infinity);
    for (let j = Math.max(1, i - 3); j <= Math.min(bins, i + 3); j++) {
      const cost = 1 - similarity(a.seq[i - 1], b.seq[j - 1]);
      row[j] = cost + Math.min(prev[j - 1], prev[j] + 0.06, row[j - 1] + 0.06);
    }
    prev.set(row);
  }
  return 1 - prev[bins] / bins - 0.12 * (1 - ratio);
}
export function train(samples, label, sample) {
  const key = normalize(label);
  if (!sample || !key || label.length > 140)
    throw Error("Use a short English phrase of up to 140 characters.");
  const prior = samples.filter((s) => normalize(s.label) === key);
  if (
    !prior.length &&
    new Set(samples.map((s) => normalize(s.label))).size >= 32
  )
    throw Error("Your profile has 32 phrases. Remove one to add another.");
  if (prior.some((s) => JSON.stringify(s.sample) === JSON.stringify(sample)))
    throw Error("Already saved. Record another take.");
  return [
    ...samples.filter((s) => prior.length < 6 || s !== prior[0]),
    { label, sample },
  ];
}
export function predict(samples, sample, base) {
  if (!sample) return base;
  const groups = new Map();
  for (const s of samples) {
    const key = normalize(s.label);
    if (!groups.has(key)) groups.set(key, { label: s.label, scores: [] });
    groups.get(key).scores.push(compare(s.sample, sample));
  }
  const ranked = Array.from(groups.values(), ({ label, scores }) => {
    scores.sort((a, b) => b - a);
    return {
      label,
      score:
        scores.length === 1
          ? scores[0] - 0.13
          : 0.65 * scores[0] + 0.35 * scores[1],
    };
  }).sort((a, b) => b.score - a.score);
  const [best, next] = ranked;
  return best && best.score >= 0.46 && best.score - (next?.score || 0) > 0.07
    ? best.label
    : base;
}
