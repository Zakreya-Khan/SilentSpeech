// Both lip rings plus jaw and chin, in roll-corrected eye-distance units.
const lip = [
  61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84,
  181, 91, 146, 78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402,
  317, 14, 87, 178, 88, 95,
];
export function measure(face, w, h) {
  const avg = (...ids) =>
    ids.reduce(
      ([x, y], id) => [
        x + (face[id].x * w) / ids.length,
        y + (face[id].y * h) / ids.length,
      ],
      [0, 0],
    );
  const left = avg(33, 133),
    right = avg(362, 263),
    nose = avg(2, 98, 327),
    mouth = avg(61, 291, 13, 14);
  const dx = right[0] - left[0],
    dy = right[1] - left[1],
    d = dx * dx + dy * dy;
  if (
    d < 40 * 40 ||
    Math.abs(dy) > 0.55 * dx ||
    Math.abs(nose[0] - (left[0] + right[0]) / 2) > 0.4 * dx
  )
    return null;
  const shape = [...lip, 152, 172, 397].flatMap((i) => {
    const [x, y] = avg(i),
      u = x - mouth[0],
      v = y - mouth[1];
    return [(u * dx + v * dy) / d, (v * dx - u * dy) / d];
  });
  return { points: [left, right, nose, mouth], shape };
}
// Reduce 40 landmarks into stable mouth widths, openings, curvature and jaw position.
export function geometry(frames, count) {
  const rows = Array.from({ length: count }, (_, i) => {
    const target = frames[0].t + i * 40;
    const { shape: s } = frames.reduce((a, b) =>
      Math.abs(a.t - target) < Math.abs(b.t - target) ? a : b,
    );
    const width = (i, j) => s[j * 2] - s[i * 2],
      gap = (i, j) => s[j * 2 + 1] - s[i * 2 + 1];
    return [
      width(0, 10),
      width(20, 30),
      width(3, 7),
      width(13, 17) * -1,
      ...[22, 23, 24, 25, 26, 27, 28].map((k) => gap(k, 60 - k)),
      ...[2, 3, 4, 5, 6, 7, 8].map((k) => gap(k, 20 - k)),
      gap(0, 5),
      gap(10, 5),
      gap(5, 40),
      gap(41, 40),
      gap(42, 40),
      gap(5, 25),
    ];
  });
  const mean = rows[0].map(
    (_, j) => rows.reduce((a, r) => a + r[j], 0) / count,
  );
  const at = (t) => rows[Math.max(0, Math.min(t, count - 1))];
  return rows.map((_, t) =>
    [-5, -2, 0, 2, 5].flatMap((offset) =>
      at(t + offset).map((v, j) =>
        Math.max(-127, Math.min(127, Math.round((v - mean[j]) * 500))),
      ),
    ),
  );
}
