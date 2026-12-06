// Convert decoded glTF mesh JSON to a compact binary vertex/index buffer.
const fs = require("fs");
const path = require("path");
const dir = path.join(__dirname, "..", "assets", "flight_helmet");
const j = JSON.parse(fs.readFileSync(path.join(dir, "mesh.json"), "utf8"));
const stride = 13 * 4;
const chunks = [];
const indices = [];
let vertexBase = 0;
for (const m of j.meshes) {
  const n = m.position.length;
  const buf = Buffer.alloc(n * stride);
  for (let i = 0; i < n; ++i) {
    const o = i * stride;
    const vals = [...m.position[i], ...m.normal[i], ...m.uv[i], ...m.tangent[i], m.material];
    vals.forEach((v, k) => buf.writeFloatLE(v, o + k * 4));
  }
  chunks.push(buf);
  for (const idx of m.index) indices.push(vertexBase + idx);
  vertexBase += n;
}
const vertices = Buffer.concat(chunks);
const ib = Buffer.alloc(indices.length * 4);
indices.forEach((v, i) => ib.writeUInt32LE(v, i * 4));
const header = Buffer.alloc(8);
header.writeUInt32LE(vertexBase, 0);
header.writeUInt32LE(indices.length, 4);
fs.writeFileSync(path.join(dir, "helmet.bin"), Buffer.concat([header, vertices, ib]));
console.log("vertices", vertexBase, "indices", indices.length,
  "bytes", 8 + vertices.length + ib.length);
