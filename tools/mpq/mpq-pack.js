const fs = require('fs');
const path = require('path');
const zlib = require('zlib');

const [inputDir, archivePath] = process.argv.slice(2);
if (!inputDir || !archivePath) {
  throw new Error('usage: node mpq-pack.js <input-directory> <archive.SC2Map>');
}

const root = path.resolve(inputDir);
const listPath = path.join(root, '(listfile)');
if (!fs.statSync(root).isDirectory()) throw new Error('input is not a directory');
if (!fs.existsSync(listPath)) throw new Error('input directory has no (listfile)');

const list = fs.readFileSync(listPath);
const listedNames = list.toString('utf8').split(/\r?\n/).filter(Boolean);
const names = [...listedNames, '(listfile)'];
if (new Set(names).size !== names.length) throw new Error('duplicate archive name');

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

function nameEncoding(name) {
  return /[^\x00-\x7f]/.test(name) ? 'utf8' : 'latin1';
}

function normalizedBytes(name, encoding) {
  return Buffer.from(name.replaceAll('/', '\\').toUpperCase(), encoding);
}

function hashString(name, type, encoding = nameEncoding(name)) {
  let s1 = 0x7fed7fed >>> 0;
  let s2 = 0xeeeeeeee >>> 0;
  for (const ch of normalizedBytes(name, encoding)) {
    s1 = (cryptTable[(type << 8) + ch] ^ ((s1 + s2) >>> 0)) >>> 0;
    s2 = (ch + s1 + s2 + ((s2 << 5) >>> 0) + 3) >>> 0;
  }
  return s1 >>> 0;
}

function encrypt(data, key) {
  const out = Buffer.from(data);
  let s1 = key >>> 0;
  let s2 = 0xeeeeeeee >>> 0;
  for (let p = 0; p + 4 <= out.length; p += 4) {
    s2 = (s2 + cryptTable[0x400 + (s1 & 0xff)]) >>> 0;
    const plain = out.readUInt32LE(p);
    const cipher = (plain ^ ((s1 + s2) >>> 0)) >>> 0;
    out.writeUInt32LE(cipher, p);
    s1 = ((((~s1) << 21) >>> 0) + 0x11111111 | (s1 >>> 11)) >>> 0;
    s2 = (plain + s2 + ((s2 << 5) >>> 0) + 3) >>> 0;
  }
  return out;
}

const blockSizeExponent = 5;
const sectorSize = 512 << blockSizeExponent;
const MPQ_FILE_COMPRESS = 0x00000200;
const MPQ_FILE_EXISTS = 0x80000000;

function archiveFilePath(name) {
  const relative = name.replaceAll('\\', path.sep).replaceAll('/', path.sep);
  const resolved = path.resolve(root, relative);
  if (resolved !== root && !resolved.startsWith(root + path.sep)) {
    throw new Error(`unsafe archive path: ${name}`);
  }
  return resolved;
}

function packSectors(data) {
  const sectorCount = Math.ceil(data.length / sectorSize);
  const tableLength = (sectorCount + 1) * 4;
  const chunks = [];
  const offsets = [tableLength];
  let position = tableLength;
  for (let i = 0; i < sectorCount; i++) {
    const raw = data.subarray(i * sectorSize, Math.min(data.length, (i + 1) * sectorSize));
    const deflated = zlib.deflateSync(raw, { level: 9 });
    const chunk = deflated.length + 1 < raw.length
      ? Buffer.concat([Buffer.from([0x02]), deflated])
      : raw;
    chunks.push(chunk);
    position += chunk.length;
    offsets.push(position);
  }
  const table = Buffer.alloc(tableLength);
  offsets.forEach((offset, index) => table.writeUInt32LE(offset, index * 4));
  return Buffer.concat([table, ...chunks], position);
}

const fileRecords = names.map((name) => {
  const data = name === '(listfile)' ? list : fs.readFileSync(archiveFilePath(name));
  return {
    name,
    size: data.length,
    flags: (MPQ_FILE_EXISTS | MPQ_FILE_COMPRESS) >>> 0,
    packed: packSectors(data),
  };
});

let hashCount = 1;
while (hashCount < fileRecords.length * 2) hashCount <<= 1;
const headerSize = 32;
let cursor = headerSize;
for (const record of fileRecords) {
  record.offset = cursor;
  cursor += record.packed.length;
}
const hashTablePos = cursor;
const hashTable = Buffer.alloc(hashCount * 16, 0xff);
const blockTablePos = hashTablePos + hashTable.length;
const blockTable = Buffer.alloc(fileRecords.length * 16);

fileRecords.forEach((record, blockIndex) => {
  const p = blockIndex * 16;
  blockTable.writeUInt32LE(record.offset, p);
  blockTable.writeUInt32LE(record.packed.length, p + 4);
  blockTable.writeUInt32LE(record.size, p + 8);
  blockTable.writeUInt32LE(record.flags, p + 12);

  const encoding = nameEncoding(record.name);
  let slot = hashString(record.name, 0, encoding) % hashCount;
  while (hashTable.readUInt32LE(slot * 16 + 12) !== 0xffffffff) {
    slot = (slot + 1) % hashCount;
  }
  const h = slot * 16;
  hashTable.writeUInt32LE(hashString(record.name, 1, encoding), h);
  hashTable.writeUInt32LE(hashString(record.name, 2, encoding), h + 4);
  hashTable.writeUInt16LE(0, h + 8);
  hashTable.writeUInt16LE(0, h + 10);
  hashTable.writeUInt32LE(blockIndex, h + 12);
});

const encryptedHashTable = encrypt(hashTable, hashString('(hash table)', 3, 'latin1'));
const encryptedBlockTable = encrypt(blockTable, hashString('(block table)', 3, 'latin1'));
const archiveSize = blockTablePos + encryptedBlockTable.length;
const header = Buffer.alloc(headerSize);
header.write('MPQ\x1a', 0, 4, 'latin1');
header.writeUInt32LE(headerSize, 4);
header.writeUInt32LE(archiveSize, 8);
header.writeUInt16LE(0, 12);
header.writeUInt16LE(blockSizeExponent, 14);
header.writeUInt32LE(hashTablePos, 16);
header.writeUInt32LE(blockTablePos, 20);
header.writeUInt32LE(hashCount, 24);
header.writeUInt32LE(fileRecords.length, 28);

fs.mkdirSync(path.dirname(path.resolve(archivePath)), { recursive: true });
fs.writeFileSync(archivePath, Buffer.concat([
  header,
  ...fileRecords.map((record) => record.packed),
  encryptedHashTable,
  encryptedBlockTable,
], archiveSize));

console.log(JSON.stringify({
  output: path.resolve(archivePath),
  listed: listedNames.length,
  packedFiles: fileRecords.length,
  bytes: archiveSize,
}, null, 2));
