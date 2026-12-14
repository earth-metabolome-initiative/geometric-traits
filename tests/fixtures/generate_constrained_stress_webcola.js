// Records WebCola 3.4.0 outputs as fixtures for the constrained stress layout.
const cola = require('webcola');
const fs = require('fs');
const zlib = require('zlib');

const { Solver, Variable, Constraint, Rectangle, generateXConstraints, generateYConstraints, Descent, Projection } = cola;
Solver.LAGRANGIAN_TOLERANCE = -1e-12;

function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const round = (value) => Math.round(value * 1000) / 1000;

function solveFully(vs, cs) {
  const solver = new Solver(vs, cs);
  solver.solve();
  for (let round = 0; round < 10000; round++) {
    const before = vs.map((v) => v.position());
    solver.satisfy();
    if (vs.every((v, i) => v.position() === before[i])) return;
  }
  throw new Error('VPSC did not settle');
}

function projectionCases(random) {
  const cases = [];
  for (let index = 0; index < 60; index++) {
    const n = 2 + Math.floor(random() * 14);
    const desired = Array.from({ length: n }, () => round(random() * 100));
    const order = desired.map((_, i) => i);
    for (let i = n - 1; i > 0; i--) {
      const j = Math.floor(random() * (i + 1));
      [order[i], order[j]] = [order[j], order[i]];
    }
    const constraints = [];
    const m = 1 + Math.floor(random() * 2 * n);
    for (let k = 0; k < m; k++) {
      const a = Math.floor(random() * n);
      const b = Math.floor(random() * n);
      if (a === b) continue;
      const [low, high] = a < b ? [a, b] : [b, a];
      constraints.push({ left: order[low], right: order[high], gap: round(random() * 30) });
    }
    const vs = desired.map((d) => new Variable(d));
    const cs = constraints.map((c) => new Constraint(vs[c.left], vs[c.right], c.gap));
    solveFully(vs, cs);
    cases.push({ desired, constraints, expected: vs.map((v) => v.position()) });
  }
  return cases;
}

function removeOverlapsFully(rects) {
  let vs = rects.map((r) => new Variable(r.cx()));
  solveFully(vs, generateXConstraints(rects, vs));
  vs.forEach((v, i) => rects[i].setXCentre(v.position()));
  vs = rects.map((r) => new Variable(r.cy()));
  solveFully(vs, generateYConstraints(rects, vs));
  vs.forEach((v, i) => rects[i].setYCentre(v.position()));
}

function overlapCases(random) {
  const cases = [];
  for (let index = 0; index < 60; index++) {
    const n = 2 + Math.floor(random() * 20);
    const nodes = Array.from({ length: n }, () => ({
      center: [round(random() * 100), round(random() * 100)],
      size: [round(5 + random() * 30), round(5 + random() * 30)],
    }));
    const rects = nodes.map(({ center: [x, y], size: [w, h] }) => new Rectangle(x - w / 2, x + w / 2, y - h / 2, y + h / 2));
    removeOverlapsFully(rects);
    cases.push({ nodes, expected: rects.map((r) => [r.cx(), r.cy()]) });
  }
  return cases;
}

function hopDistances(n, edges) {
  const adjacency = Array.from({ length: n }, () => []);
  for (const [a, b] of edges) {
    adjacency[a].push(b);
    adjacency[b].push(a);
  }
  return adjacency.map((_, source) => {
    const distance = new Array(n).fill(Infinity);
    distance[source] = 0;
    const queue = [source];
    while (queue.length) {
      const node = queue.shift();
      for (const next of adjacency[node]) {
        if (distance[next] === Infinity) {
          distance[next] = distance[node] + 1;
          queue.push(next);
        }
      }
    }
    return distance;
  });
}

function graphs(random) {
  const list = [];
  const range = (n) => Array.from({ length: n }, (_, i) => i);
  list.push({ name: 'path', n: 6, edges: range(5).map((i) => [i, i + 1]) });
  list.push({ name: 'cycle', n: 8, edges: range(8).map((i) => [i, (i + 1) % 8]) });
  list.push({ name: 'star', n: 7, edges: range(6).map((i) => [0, i + 1]) });
  const grid = [];
  for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) {
    if (c < 2) grid.push([3 * r + c, 3 * r + c + 1]);
    if (r < 2) grid.push([3 * r + c, 3 * r + c + 3]);
  }
  list.push({ name: 'grid', n: 9, edges: grid });
  list.push({ name: 'binary_tree', n: 10, edges: range(9).map((i) => [Math.floor(i / 2), i + 1]) });
  for (let k = 0; k < 3; k++) {
    const n = 8 + Math.floor(random() * 5);
    const edges = range(n - 1).map((i) => [Math.floor(random() * (i + 1)), i + 1]);
    for (let extra = 0; extra < 3; extra++) {
      const a = Math.floor(random() * n), b = Math.floor(random() * n);
      if (a !== b && !edges.some(([x, y]) => (x === a && y === b) || (x === b && y === a))) edges.push([a, b]);
    }
    list.push({ name: `random_${k}`, n, edges });
  }
  return list;
}

function layoutCases(random) {
  const cases = [];
  const edgeLength = 50;
  for (const graph of graphs(random)) {
    for (const variant of ['plain', 'constrained', 'non_overlap']) {
      const { n, edges } = graph;
      const nodes = Array.from({ length: n }, () => ({
        center: [round(random() * 200), round(random() * 200)],
        size: variant === 'non_overlap' ? [round(20 + random() * 30), round(15 + random() * 15)] : [0, 0],
      }));
      const constraints = [];
      if (variant !== 'plain') {
        for (const [a, b] of edges) {
          if (random() < 0.4) constraints.push({ axis: 'y', left: a, right: b, gap: 40 });
          else if (random() < 0.2) constraints.push({ axis: 'x', left: a, right: b, gap: 20 });
        }
      }
      const hops = hopDistances(n, edges);
      const D = hops.map((row) => row.map((h) => h * edgeLength));
      const colaNodes = nodes.map(({ center: [x, y], size: [width, height] }) => ({ x, y, width, height }));
      const rootGroup = { leaves: colaNodes, groups: [] };
      const projection = new Projection(colaNodes, [], rootGroup, constraints, variant === 'non_overlap');
      const descent = new Descent([nodes.map((v) => v.center[0]), nodes.map((v) => v.center[1])], D);
      descent.project = projection.projectFunctions();
      descent.threshold = 1e-12;
      descent.run(50000);
      const positions = descent.x[0].map((x, i) => [x, descent.x[1][i]]);
      let stress = 0;
      for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) {
        const distance = Math.hypot(positions[i][0] - positions[j][0], positions[i][1] - positions[j][1]);
        stress += (distance - D[i][j]) ** 2 / D[i][j] ** 2;
      }
      cases.push({ name: `${graph.name}_${variant}`, edge_length: edgeLength, nodes, edges, constraints, avoid_overlaps: variant === 'non_overlap', expected: positions, stress });
    }
  }
  return cases;
}

const random = mulberry32(20261214);
const fixture = {
  oracle: `webcola ${require('webcola/package.json').version}`,
  projection: projectionCases(random),
  overlap_removal: overlapCases(random),
  layout: layoutCases(random),
};
fs.writeFileSync(process.argv[2], zlib.gzipSync(JSON.stringify(fixture), { level: 9 }));
console.log(fixture.layout.map((c) => `${c.name} ${c.stress.toFixed(6)}`).join('\n'));
