// Zero-copy little-endian binary decoders for TVF1 and TVB1 payloads.

const textDecoder = new TextDecoder("utf-8");

function readMagic(view, offset) {
  return String.fromCharCode(
    view.getUint8(offset),
    view.getUint8(offset + 1),
    view.getUint8(offset + 2),
    view.getUint8(offset + 3),
  );
}

/**
 * Decode a single TVF1 frame payload with zero-copy typed array views.
 * @param {ArrayBuffer} buffer
 * @param {number} [byteOffset=0]
 * @param {number} [byteLength]
 * @returns {{
 *   index: number,
 *   timestep: number | null,
 *   nAtoms: number,
 *   hasBox: boolean,
 *   hasAtomIds: boolean,
 *   speciesTable: string[],
 *   boxOrigin: Float32Array | null,
 *   boxMatrix: Float32Array | null,
 *   positions: Float32Array,
 *   speciesIndices: Uint16Array,
 *   atomIds: Int32Array | null,
 *   byteLength: number
 * }}
 */
export function decodeTVF1(
  buffer,
  byteOffset = 0,
  byteLength = buffer.byteLength - byteOffset,
) {
  if (byteLength < 8 || (byteOffset & 3) !== 0 || (byteLength & 3) !== 0) {
    throw new Error(`Invalid TVF1 alignment or length (offset=${byteOffset}, len=${byteLength})`);
  }
  const view = new DataView(buffer, byteOffset, byteLength);
  if (readMagic(view, 0) !== "TVF1") {
    throw new Error(`Invalid TVF1 magic: ${readMagic(view, 0)}`);
  }

  const headerLen = view.getUint32(4, true);
  if ((headerLen & 3) !== 0 || 8 + headerLen > byteLength) {
    throw new Error(`Invalid TVF1 header length: ${headerLen}`);
  }
  let pos = 8;
  const headerBytes = new Uint8Array(buffer, byteOffset + pos, headerLen);
  const header = JSON.parse(textDecoder.decode(headerBytes));
  pos += headerLen;

  const nAtoms = header.n_atoms | 0;
  if (nAtoms < 0) {
    throw new Error(`Negative n_atoms in TVF1 header: ${nAtoms}`);
  }

  let boxOrigin = null;
  let boxMatrix = null;
  if (header.has_box) {
    if (pos + 48 > byteLength) {
      throw new Error("Truncated TVF1 box section");
    }
    boxOrigin = new Float32Array(buffer, byteOffset + pos, 3);
    pos += 12;
    boxMatrix = new Float32Array(buffer, byteOffset + pos, 9);
    pos += 36;
  }

  const posBytes = nAtoms * 12;
  if (pos + posBytes > byteLength) {
    throw new Error("Truncated TVF1 positions section");
  }
  const positions = new Float32Array(buffer, byteOffset + pos, nAtoms * 3);
  pos += posBytes;

  const specPad = (nAtoms & 1) === 1 ? 2 : 0;
  const specBytes = nAtoms * 2 + specPad;
  if (pos + specBytes > byteLength) {
    throw new Error("Truncated TVF1 species_indices section");
  }
  const speciesIndices = new Uint16Array(buffer, byteOffset + pos, nAtoms);
  pos += specBytes;

  let atomIds = null;
  if (header.has_atom_ids) {
    const idBytes = nAtoms * 4;
    if (pos + idBytes > byteLength) {
      throw new Error("Truncated TVF1 atom_ids section");
    }
    atomIds = new Int32Array(buffer, byteOffset + pos, nAtoms);
    pos += idBytes;
  }

  if (pos !== byteLength) {
    throw new Error(`Unexpected trailing bytes in TVF1 payload: ${byteLength - pos}`);
  }

  return {
    index: header.index,
    timestep: header.timestep ?? null,
    nAtoms,
    hasBox: Boolean(header.has_box),
    hasAtomIds: Boolean(header.has_atom_ids),
    speciesTable: header.species_table,
    boxOrigin,
    boxMatrix,
    positions,
    speciesIndices,
    atomIds,
    byteLength,
  };
}

/**
 * Decode a TVB1 batch payload into an array of zero-copy TVF1 frame objects.
 * @param {ArrayBuffer} buffer
 * @returns {Array<ReturnType<typeof decodeTVF1>>}
 */
export function decodeTVB1(buffer) {
  const total = buffer.byteLength;
  if (total < 8 || (total & 3) !== 0) {
    throw new Error(`Invalid TVB1 buffer length: ${total}`);
  }
  const view = new DataView(buffer);
  if (readMagic(view, 0) !== "TVB1") {
    throw new Error(`Invalid TVB1 magic: ${readMagic(view, 0)}`);
  }

  const nFrames = view.getUint32(4, true);
  const frames = new Array(nFrames);
  let pos = 8;
  for (let i = 0; i < nFrames; i++) {
    if (pos + 4 > total) {
      throw new Error(`Truncated TVB1 entry length at ${i}`);
    }
    const frameLen = view.getUint32(pos, true);
    pos += 4;
    if ((frameLen & 3) !== 0 || pos + frameLen > total) {
      throw new Error(`Invalid TVB1 entry ${i} length: ${frameLen}`);
    }
    frames[i] = decodeTVF1(buffer, pos, frameLen);
    pos += frameLen;
  }
  if (pos !== total) {
    throw new Error(`Unexpected trailing bytes in TVB1 payload: ${total - pos}`);
  }
  return frames;
}
