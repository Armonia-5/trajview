// Pure zero-dependency ISO BMFF MP4 micro-muxer for WebCodecs H.264 (AVCC) samples.
// Produces standard ftyp + mdat + moov layout compatible with Windows Media Player, VLC, PowerPoint, and browsers.

const TEXT_ENCODER = new TextEncoder();
const UINT32_MAX = 0xffffffff;

function normalizeBytes(input) {
  if (!input) {
    return null;
  }
  if (input instanceof Uint8Array) {
    return new Uint8Array(input);
  }
  if (ArrayBuffer.isView(input)) {
    return new Uint8Array(input.buffer.slice(input.byteOffset, input.byteOffset + input.byteLength));
  }
  if (input instanceof ArrayBuffer) {
    return new Uint8Array(input.slice(0));
  }
  return null;
}

function concatBytes(parts) {
  let total = 0;
  for (let i = 0; i < parts.length; i++) {
    total += parts[i].byteLength;
  }
  const out = new Uint8Array(total);
  let offset = 0;
  for (let i = 0; i < parts.length; i++) {
    const part = parts[i];
    out.set(part, offset);
    offset += part.byteLength;
  }
  return out;
}

function fourcc(str) {
  const bytes = new Uint8Array(4);
  for (let i = 0; i < 4; i++) {
    bytes[i] = str.charCodeAt(i) & 0xff;
  }
  return bytes;
}

function u8(value) {
  return new Uint8Array([value & 0xff]);
}

function u16(value) {
  const b = new Uint8Array(2);
  new DataView(b.buffer).setUint16(0, value & 0xffff, false);
  return b;
}

function i16(value) {
  const b = new Uint8Array(2);
  new DataView(b.buffer).setInt16(0, value, false);
  return b;
}

function u32(value) {
  const b = new Uint8Array(4);
  new DataView(b.buffer).setUint32(0, value >>> 0, false);
  return b;
}

function u32Array(values) {
  const b = new Uint8Array(values.length * 4);
  const dv = new DataView(b.buffer);
  for (let i = 0; i < values.length; i++) {
    dv.setUint32(i * 4, values[i] >>> 0, false);
  }
  return b;
}

function zeros(count) {
  return new Uint8Array(count);
}

function box(type, ...payloads) {
  let payloadSize = 0;
  for (let i = 0; i < payloads.length; i++) {
    payloadSize += payloads[i].byteLength;
  }
  const totalSize = 8 + payloadSize;
  const out = new Uint8Array(totalSize);
  const dv = new DataView(out.buffer);
  dv.setUint32(0, totalSize >>> 0, false);
  out.set(fourcc(type), 4);
  let offset = 8;
  for (let i = 0; i < payloads.length; i++) {
    out.set(payloads[i], offset);
    offset += payloads[i].byteLength;
  }
  return out;
}

function fullBox(type, version, flags, ...payloads) {
  const vf = new Uint8Array(4);
  vf[0] = version & 0xff;
  vf[1] = (flags >>> 16) & 0xff;
  vf[2] = (flags >>> 8) & 0xff;
  vf[3] = flags & 0xff;
  return box(type, vf, ...payloads);
}

function identityMatrix() {
  return u32Array([
    0x00010000, 0, 0,
    0, 0x00010000, 0,
    0, 0, 0x40000000,
  ]);
}

export class Mp4Muxer {
  /**
   * @param {{ width: number, height: number, fps: number, description?: ArrayBuffer|ArrayBufferView|null }} options
   */
  constructor({ width, height, fps, description = null }) {
    const w = Math.floor(Number(width));
    const h = Math.floor(Number(height));
    const f = Number(fps);
    if (!Number.isFinite(w) || w <= 0 || !Number.isFinite(h) || h <= 0) {
      throw new Error(`Invalid MP4 video dimensions: ${width}x${height}`);
    }
    if (!Number.isFinite(f) || f <= 0) {
      throw new Error(`Invalid MP4 frame rate: ${fps}`);
    }
    this.width = w;
    this.height = h;
    this.fps = f;
    this._description = normalizeBytes(description);
    this._samples = [];
    this._keyframeIndices = [];
    this._totalSampleBytes = 0;
  }

  get sampleCount() {
    return this._samples.length;
  }

  hasDescription() {
    return Boolean(this._description && this._description.byteLength > 0);
  }

  setDescription(description) {
    const normalized = normalizeBytes(description);
    if (normalized && normalized.byteLength > 0) {
      this._description = normalized;
    }
  }

  /**
   * Append one encoded H.264 AVCC sample.
   * @param {Uint8Array|ArrayBufferView|ArrayBuffer} data
   * @param {boolean} isKeyframe
   */
  addSample(data, isKeyframe = false) {
    const bytes = normalizeBytes(data);
    if (!bytes || bytes.byteLength === 0) {
      return;
    }
    const oneBasedIndex = this._samples.length + 1;
    this._samples.push(bytes);
    this._totalSampleBytes += bytes.byteLength;
    if (isKeyframe) {
      this._keyframeIndices.push(oneBasedIndex);
    }
  }

  /**
   * Build and return the complete MP4 file bytes (ftyp + mdat + moov).
   * @returns {Uint8Array}
   */
  finalize() {
    if (this._samples.length === 0) {
      throw new Error("Cannot finalize MP4 with zero video samples.");
    }
    if (!this._description || this._description.byteLength === 0) {
      throw new Error("Cannot finalize MP4 without H.264 avcC decoder description.");
    }

    const sampleCount = this._samples.length;
    const movieTimescale = 1000;
    const movieDuration = Math.round((sampleCount * movieTimescale) / this.fps);
    const mediaTimescale = Math.round(this.fps * 1000);
    const mediaDuration = sampleCount * 1000;

    // 1. ftyp box (32 bytes)
    const ftyp = box(
      "ftyp",
      fourcc("isom"),
      u32(0x00000200),
      fourcc("isom"),
      fourcc("iso2"),
      fourcc("avc1"),
      fourcc("mp41"),
    );

    // 2. mdat box
    const mdatHeaderSize = 8;
    const mdatSize = mdatHeaderSize + this._totalSampleBytes;
    const mdatDataOffset = ftyp.byteLength + mdatHeaderSize;
    if (mdatDataOffset + this._totalSampleBytes > UINT32_MAX || mdatSize > UINT32_MAX) {
      throw new Error("MP4 output exceeds 32-bit chunk offset limit (4 GiB).");
    }

    const mdatHeader = new Uint8Array(mdatHeaderSize);
    new DataView(mdatHeader.buffer).setUint32(0, mdatSize >>> 0, false);
    mdatHeader.set(fourcc("mdat"), 4);

    // Compute sample sizes and exact 32-bit chunk offsets into mdat payload.
    const sampleSizes = new Array(sampleCount);
    const chunkOffsets = new Array(sampleCount);
    let cursor = mdatDataOffset;
    for (let i = 0; i < sampleCount; i++) {
      const len = this._samples[i].byteLength;
      sampleSizes[i] = len;
      chunkOffsets[i] = cursor;
      cursor += len;
    }

    const keyframes = this._keyframeIndices.length > 0 ? this._keyframeIndices : [1];

    // 3. moov box
    const mvhd = fullBox(
      "mvhd",
      0,
      0,
      u32(0), // creation_time
      u32(0), // modification_time
      u32(movieTimescale),
      u32(movieDuration),
      u32(0x00010000), // rate 1.0
      u16(0x0100), // volume 1.0
      zeros(10), // reserved
      identityMatrix(),
      zeros(24), // pre_defined
      u32(2), // next_track_ID
    );

    const tkhd = fullBox(
      "tkhd",
      0,
      0x000003, // track_enabled | track_in_movie
      u32(0), // creation_time
      u32(0), // modification_time
      u32(1), // track_ID
      u32(0), // reserved
      u32(movieDuration),
      zeros(8), // reserved
      u16(0), // layer
      u16(0), // alternate_group
      u16(0), // volume (video)
      u16(0), // reserved
      identityMatrix(),
      u32((this.width << 16) >>> 0),
      u32((this.height << 16) >>> 0),
    );

    const mdhd = fullBox(
      "mdhd",
      0,
      0,
      u32(0), // creation_time
      u32(0), // modification_time
      u32(mediaTimescale),
      u32(mediaDuration),
      u16(0x55c4), // language 'und'
      u16(0), // pre_defined
    );

    const hdlr = fullBox(
      "hdlr",
      0,
      0,
      u32(0), // pre_defined
      fourcc("vide"),
      zeros(12), // reserved
      TEXT_ENCODER.encode("VideoHandler\0"),
    );

    const vmhd = fullBox(
      "vmhd",
      0,
      1,
      u16(0), // graphicsmode
      zeros(6), // opcolor
    );

    const urlBox = fullBox("url ", 0, 1);
    const dref = fullBox("dref", 0, 0, u32(1), urlBox);
    const dinf = box("dinf", dref);

    const avcC = box("avcC", this._description);
    const avc1 = box(
      "avc1",
      zeros(6), // reserved
      u16(1), // data_reference_index
      u16(0), // pre_defined
      u16(0), // reserved
      zeros(12), // pre_defined
      u16(this.width),
      u16(this.height),
      u32(0x00480000), // horizresolution 72 dpi
      u32(0x00480000), // vertresolution 72 dpi
      u32(0), // reserved
      u16(1), // frame_count
      zeros(32), // compressorname
      u16(0x0018), // depth 24
      i16(-1), // pre_defined
      avcC,
    );

    const stsd = fullBox("stsd", 0, 0, u32(1), avc1);
    const stts = fullBox("stts", 0, 0, u32(1), u32(sampleCount), u32(1000));
    const stss = fullBox("stss", 0, 0, u32(keyframes.length), u32Array(keyframes));
    const stsc = fullBox("stsc", 0, 0, u32(1), u32(1), u32(1), u32(1));
    const stsz = fullBox("stsz", 0, 0, u32(0), u32(sampleCount), u32Array(sampleSizes));
    const stco = fullBox("stco", 0, 0, u32(sampleCount), u32Array(chunkOffsets));

    const stbl = box("stbl", stsd, stts, stss, stsc, stsz, stco);
    const minf = box("minf", vmhd, dinf, stbl);
    const mdia = box("mdia", mdhd, hdlr, minf);
    const trak = box("trak", tkhd, mdia);
    const moov = box("moov", mvhd, trak);

    return concatBytes([ftyp, mdatHeader, ...this._samples, moov]);
  }
}
