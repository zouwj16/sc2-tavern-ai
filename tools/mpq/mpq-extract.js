const fs = require('fs');
const path = require('path');
const zlib = require('zlib');

const [archivePath, outputDir, includePattern] = process.argv.slice(2);
const includeFilter = includePattern ? new RegExp(includePattern, 'i') : null;
if (!archivePath || !outputDir) {
  throw new Error('usage: node mpq-extract.js <archive.SC2Map> <output-directory>');
}

const archive = fs.readFileSync(archivePath);
if (archive.toString('latin1', 0, 4) !== 'MPQ\x1a') throw new Error('not an MPQ archive');

const cryptTable = new Uint32Array(0x500);
let seed = 0x00100001;
for (let i = 0; i < 0x100; i++) {
  for (let j = 0, index = i; j < 5; j++, index += 0x100) {
    seed = (Math.imul(seed, 125) + 3) % 0x2aaaab;
    const high = (seed & 0xffff) << 16;
    seed = (Math.imul(seed, 125) + 3) % 0x2aaaab;
    cryptTable[index] = (high | (seed & 0xffff)) >>> 0;
  }
}

function normalizedBytes(name, encoding = 'latin1') {
  return Buffer.from(name.replaceAll('/', '\\').toUpperCase(), encoding);
}

function hashString(name, type, encoding = 'latin1') {
  let s1 = 0x7fed7fed >>> 0;
  let s2 = 0xeeeeeeee >>> 0;
  for (const ch of normalizedBytes(name, encoding)) {
    s1 = (cryptTable[(type << 8) + ch] ^ ((s1 + s2) >>> 0)) >>> 0;
    s2 = (ch + s1 + s2 + ((s2 << 5) >>> 0) + 3) >>> 0;
  }
  return s1 >>> 0;
}

function decrypt(data, key) {
  const out = Buffer.from(data);
  let s1 = key >>> 0;
  let s2 = 0xeeeeeeee >>> 0;
  for (let p = 0; p + 4 <= out.length; p += 4) {
    s2 = (s2 + cryptTable[0x400 + (s1 & 0xff)]) >>> 0;
    const plain = (out.readUInt32LE(p) ^ ((s1 + s2) >>> 0)) >>> 0;
    out.writeUInt32LE(plain, p);
    s1 = ((((~s1) << 21) >>> 0) + 0x11111111 | (s1 >>> 11)) >>> 0;
    s2 = (plain + s2 + ((s2 << 5) >>> 0) + 3) >>> 0;
  }
  return out;
}

const sectorSize = 512 << archive.readUInt16LE(14);
const hashPos = archive.readUInt32LE(16);
const blockPos = archive.readUInt32LE(20);
const hashCount = archive.readUInt32LE(24);
const blockCount = archive.readUInt32LE(28);
const hashBytes = decrypt(archive.subarray(hashPos, hashPos + hashCount * 16), hashString('(hash table)', 3));
const blockBytes = decrypt(archive.subarray(blockPos, blockPos + blockCount * 16), hashString('(block table)', 3));

const hashes = Array.from({ length: hashCount }, (_, i) => {
  const p = i * 16;
  return {
    a: hashBytes.readUInt32LE(p),
    b: hashBytes.readUInt32LE(p + 4),
    block: hashBytes.readUInt32LE(p + 12),
  };
});
const blocks = Array.from({ length: blockCount }, (_, i) => {
  const p = i * 16;
  return {
    offset: blockBytes.readUInt32LE(p),
    packed: blockBytes.readUInt32LE(p + 4),
    size: blockBytes.readUInt32LE(p + 8),
    flags: blockBytes.readUInt32LE(p + 12),
  };
});

function findBlock(name, encoding = 'latin1') {
  const start = hashString(name, 0, encoding) % hashCount;
  const a = hashString(name, 1, encoding);
  const b = hashString(name, 2, encoding);
  for (let n = 0; n < hashCount; n++) {
    const e = hashes[(start + n) % hashCount];
    if (e.block === 0xffffffff) return null;
    if (e.block !== 0xfffffffe && e.a === a && e.b === b) return blocks[e.block];
  }
  return null;
}

function decompressChunk(chunk, expected) {
  if (chunk.length === expected) return chunk;
  const mask = chunk[0];
  let data = chunk.subarray(1);
  if (mask & 0x02) data = zlib.inflateSync(data);
  if (mask & 0xfd) throw new Error(`unsupported MPQ compression mask 0x${mask.toString(16)}`);
  return data;
}

function readFile(name) {
  let encoding = 'latin1';
  let block = findBlock(name, encoding);
  if (!block && /[^\x00-\x7f]/.test(name)) {
    encoding = 'utf8';
    block = findBlock(name, encoding);
  }
  if (!block || !(block.flags & 0x80000000)) return null;
  if (block.size === 0) return Buffer.alloc(0);
  let key = hashString(name.split(/[\\/]/).pop(), 3, encoding);
  if (block.flags & 0x00020000) key = ((key + block.offset) ^ block.size) >>> 0;
  let packed = archive.subarray(block.offset, block.offset + block.packed);
  if (block.flags & 0x01000000) {
    if (block.flags & 0x00010000) packed = decrypt(packed, key);
    return (block.flags & 0x00000200) && packed.length < block.size
      ? decompressChunk(packed, block.size).subarray(0, block.size)
      : packed.subarray(0, block.size);
  }
  const sectors = Math.ceil(block.size / sectorSize);
  const tableLength = (sectors + 1 + ((block.flags & 0x04000000) ? 1 : 0)) * 4;
  let table = packed.subarray(0, tableLength);
  if (block.flags & 0x00010000) table = decrypt(table, (key - 1) >>> 0);
  const offsets = Array.from({ length: sectors + 1 }, (_, i) => table.readUInt32LE(i * 4));
  const output = [];
  for (let i = 0; i < sectors; i++) {
    let chunk = packed.subarray(offsets[i], offsets[i + 1]);
    if (block.flags & 0x00010000) chunk = decrypt(chunk, (key + i) >>> 0);
    const expected = Math.min(sectorSize, block.size - i * sectorSize);
    if ((block.flags & 0x00000200) && chunk.length < expected) chunk = decompressChunk(chunk, expected);
    output.push(chunk.subarray(0, expected));
  }
  return Buffer.concat(output, block.size);
}

const list = readFile('(listfile)');
if (!list) throw new Error('archive has no readable (listfile)');
const names = list.toString('utf8').split(/\r?\n/).filter(Boolean);
fs.mkdirSync(outputDir, { recursive: true });
let extracted = 0;
const skipped = [];
for (const name of names) {
  if (includeFilter && !includeFilter.test(name)) continue;
  const data = readFile(name);
  if (!data) {
    skipped.push(name);
    continue;
  }
  const relative = name.replaceAll('\\', path.sep).replaceAll('/', path.sep);
  const destination = path.resolve(outputDir, relative);
  const root = path.resolve(outputDir) + path.sep;
  if (!destination.startsWith(root)) throw new Error(`unsafe archive path: ${name}`);
  fs.mkdirSync(path.dirname(destination), { recursive: true });
  fs.writeFileSync(destination, data);
  extracted++;
}
fs.writeFileSync(path.join(outputDir, '(listfile)'), list);
console.log(JSON.stringify({ listed: names.length, extracted, skipped }, null, 2));
