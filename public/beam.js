// Back off to next-word frequency when a word pair is absent.
export function languageModel(text) {
  const pairs = new Map(),
    starts = new Map(),
    ends = new Map();
  let total = 0;
  for (const line of text.split("\n")) {
    const [pair, n] = line.split("\t");
    if (!n || !Number.isFinite(+n)) continue;
    const [a, b] = pair.toLowerCase().split(" ");
    pairs.set(a + " " + b, +n);
    starts.set(a, (starts.get(a) || 0) + Number(n));
    ends.set(b, (ends.get(b) || 0) + Number(n));
    total += Number(n);
  }
  return (sentence) => {
    const words =
      sentence
        .toLowerCase()
        .replaceAll("'", "")
        .match(/[a-z0-9]+/g) || [];
    let score = 0;
    for (let i = 1; i < words.length; i++) {
      const a = words[i - 1],
        b = words[i],
        n = pairs.get(a + " " + b) || 0;
      const prior = (ends.get(b) || 10000) / (total || 1);
      const p = (n + 3e6 * prior) / ((starts.get(a) || 0) + 3e6);
      score += Math.max(-3, Math.min(3, Math.log(p) + 6));
    }
    return score;
  };
}
const neg = -Infinity;
function add(a, b) {
  if (a === neg) return b;
  if (b === neg) return a;
  return Math.max(a, b) + Math.log1p(Math.exp(-Math.abs(a - b)));
}
function printed(ids, tokens) {
  const s = ids
    .map((i) => tokens[i])
    .join("")
    .replaceAll("▁", " ")
    .trim()
    .toLowerCase();
  return s.replace(/^./, (c) => c.toUpperCase()).replace(/\bi\b/g, "I");
}
// Keep separate probabilities for paths ending in blank and non-blank.
// Merge equivalent CTC paths before pruning, then rank by local context.
export function beam(logs, tokens, lm, width = 32) {
  const size = tokens.length;
  let paths = [{ ids: [], blank: 0, other: neg, total: 0 }];
  for (let t = 0; t < logs.length; t += size) {
    const top = [];
    for (let i = 2; i < size - 1; i++) {
      if (logs[t + i] < logs[t] - 10) continue;
      if (top.length >= 10 && logs[t + i] <= logs[t + top[9]]) continue;
      top.push(i);
      top.sort((a, b) => logs[t + b] - logs[t + a]);
      if (top.length > 10) top.pop();
    }
    const next = new Map();
    function get(ids) {
      const key = ids.join(",");
      if (!next.has(key)) next.set(key, { ids, blank: neg, other: neg });
      return next.get(key);
    }
    for (const p of paths) {
      const keep = get(p.ids);
      keep.blank = add(keep.blank, p.total + logs[t]);
      const last = p.ids.at(-1);
      if (last !== undefined)
        keep.other = add(keep.other, p.other + logs[t + last]);
      for (const id of top) {
        const score = (id === last ? p.blank : p.total) + logs[t + id];
        if (score === neg) continue;
        const child = get([...p.ids, id]);
        child.other = add(child.other, score);
      }
    }
    paths = Array.from(next.values());
    for (const p of paths) p.total = add(p.blank, p.other);
    paths.sort((a, b) => b.total - a.total);
    paths.length = Math.min(width, paths.length);
  }
  const unique = new Map();
  for (const p of paths) {
    const text = printed(p.ids, tokens);
    unique.set(text, add(unique.get(text) ?? neg, p.total));
  }
  const ranked = Array.from(unique, ([text, score]) => ({
    text,
    score: score + 0.19 * lm(text),
  })).sort((a, b) => b.score - a.score);
  if (!ranked[0]?.text) return [];
  return ranked
    .filter((p) => p.text && p.score >= ranked[0].score - 5)
    .slice(0, 4)
    .map((p) => p.text);
}
