// The same cleaning steps as clean_data.py. The two must match exactly, because the
// network only understands letters prepared the way it was trained on.
export const NUM_POINTS = 64;
const MIN_MOVE = 0.02;

const distance = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);

// Center the letter and make its longer side 1, without stretching it.
function scale(lines) {
  const xs = lines.flat().map(p => p[0]), ys = lines.flat().map(p => p[1]);
  const left = Math.min(...xs), right = Math.max(...xs), top = Math.min(...ys), bottom = Math.max(...ys);
  const size = Math.max(right - left, bottom - top);
  return lines.map(line => line.map(([x, y]) => [(x - (left + right) / 2) / size, (y - (top + bottom) / 2) / size]));
}

// Drop points where the finger barely moved.
function removePauses(line) {
  const kept = [line[0]];
  for (const point of line) if (distance(point, kept.at(-1)) >= MIN_MOVE) kept.push(point);
  return kept;
}

const lineLength = line => line.slice(1).reduce((sum, p, i) => sum + distance(p, line[i]), 0);

// Place `count` points evenly along a line.
function resample(line, count) {
  const along = [0];
  for (let i = 1; i < line.length; i++) along.push(along[i - 1] + distance(line[i], line[i - 1]));
  const points = [];
  for (let n = 0, i = 1; n < count; n++) {
    const target = along.at(-1) * n / (count - 1);
    while (i < line.length - 1 && along[i] < target) i++;
    const t = Math.min(1, (target - along[i - 1]) / (along[i] - along[i - 1]));
    points.push([0, 1].map(k => line[i - 1][k] + t * (line[i][k] - line[i - 1][k])));
  }
  return points;
}

// Divide the points between the lines: 2 each, then the rest by length.
function sharePoints(lengths) {
  const spare = NUM_POINTS - 2 * lengths.length, total = lengths.reduce((a, b) => a + b);
  const exact = lengths.map(l => spare * l / total), counts = exact.map(Math.floor);
  const byRemainder = exact.map((_, i) => i).sort((a, b) => (counts[a] - exact[a]) - (counts[b] - exact[b]));
  const missing = spare - counts.reduce((a, b) => a + b);
  for (const i of byRemainder.slice(0, missing)) counts[i]++;
  return counts.map(c => c + 2);
}

// Takes a list of lines, each a list of [x, y]. Returns the 3 x 64 numbers the network
// expects (all x, then all y, then pen_down), or null if there is nothing to read.
export function cleanLetter(rawLines) {
  const lines = scale(rawLines).map(removePauses).filter(line => line.length > 1);
  if (!lines.length || lines.length > NUM_POINTS / 4) return null;
  const counts = sharePoints(lines.map(lineLength));
  const result = new Float32Array(3 * NUM_POINTS);
  let n = 0;
  lines.forEach((line, l) => resample(line, counts[l]).forEach(([x, y], i) => {
    result[n] = x;
    result[NUM_POINTS + n] = y;
    result[2 * NUM_POINTS + n] = i === 0 ? 1 : 0;
    n++;
  }));
  return result;
}
