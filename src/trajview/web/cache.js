// Client-side LRU frame cache with adaptive TVB1 batch prefetching and scrub debouncing.

import { decodeTVB1, decodeTVF1 } from "./protocol.js";

const DEFAULT_MAX_BYTES = 64 * 1024 * 1024;
const DEFAULT_MAX_FRAMES = 1024;
const TARGET_BATCH_BYTES = 4 * 1024 * 1024;
const DEFAULT_BATCH_FRAMES = 60;
const MAX_BATCH_FRAMES = 100;
const LOW_WATER_FRAMES = 25;

export class FrameCache {
  constructor(nFrames, opts = {}) {
    this.nFrames = Math.max(0, nFrames | 0);
    this.maxBytes = opts.maxBytes ?? DEFAULT_MAX_BYTES;
    this.maxFrames = opts.maxFrames ?? DEFAULT_MAX_FRAMES;

    /** @type {Map<number, {frame: any, byteSize: number}>} */
    this.lru = new Map();
    this.currentBytes = 0;
    this.estimatedFrameBytes = 0;

    this.activePrefetches = new Set();
    this.inFlightBatches = 0;
    this.singleAbort = null;
    this.scrubTimer = null;
    this.scrubCancel = null;
    this.lastError = null;
    this.onUpdate = opts.onUpdate || null;
  }

  has(index) {
    return this.lru.has(index);
  }

  getCached(index) {
    const entry = this.lru.get(index);
    if (!entry) return null;
    // Refresh recency
    this.lru.delete(index);
    this.lru.set(index, entry);
    return entry.frame;
  }

  put(frame) {
    const idx = frame.index;
    const size = frame.byteLength || (frame.nAtoms * 18 + 128);
    if (size > 0) {
      this.estimatedFrameBytes = this.estimatedFrameBytes
        ? Math.round(this.estimatedFrameBytes * 0.7 + size * 0.3)
        : size;
    }

    if (size > this.maxBytes || this.maxFrames === 0) {
      return;
    }
    const existing = this.lru.get(idx);
    if (existing) {
      this.currentBytes -= existing.byteSize;
      this.lru.delete(idx);
    }
    while (
      this.lru.size > 0 &&
      (this.lru.size >= this.maxFrames || this.currentBytes + size > this.maxBytes)
    ) {
      const oldestKey = this.lru.keys().next().value;
      const oldest = this.lru.get(oldestKey);
      this.currentBytes -= oldest.byteSize;
      this.lru.delete(oldestKey);
    }
    this.lru.set(idx, { frame, byteSize: size });
    this.currentBytes += size;
  }

  computeBatchSize() {
    if (this.estimatedFrameBytes <= 0) {
      return DEFAULT_BATCH_FRAMES;
    }
    const byBytes = Math.floor(TARGET_BATCH_BYTES / this.estimatedFrameBytes);
    return Math.max(1, Math.min(MAX_BATCH_FRAMES, Math.min(DEFAULT_BATCH_FRAMES, byBytes)));
  }

  countBufferedAhead(startIdx, stride, direction) {
    const step = direction >= 0 ? stride : -stride;
    let count = 0;
    let idx = startIdx;
    while (idx >= 0 && idx < this.nFrames && count < this.computeBatchSize() + LOW_WATER_FRAMES) {
      if (!this.lru.has(idx)) break;
      count++;
      idx += step;
    }
    return count;
  }

  getStats() {
    return {
      frames: this.lru.size,
      bytes: this.currentBytes,
      mib: this.currentBytes / (1024 * 1024),
      inFlight: this.inFlightBatches,
      batchSize: this.computeBatchSize(),
    };
  }

  cancelSingleFetch() {
    if (this.scrubTimer !== null) {
      clearTimeout(this.scrubTimer);
      this.scrubTimer = null;
    }
    if (this.scrubCancel) {
      const cancel = this.scrubCancel;
      this.scrubCancel = null;
      cancel();
    }
    if (this.singleAbort) {
      this.singleAbort.abort();
      this.singleAbort = null;
    }
  }

  async fetchSingle(index, { debounceMs = 0, signal = null } = {}) {
    if (index < 0 || index >= this.nFrames) {
      throw new Error(`Frame index ${index} out of range`);
    }
    const cached = this.getCached(index);
    if (cached) {
      return cached;
    }

    if (signal && signal.aborted) {
      throw new DOMException("Aborted", "AbortError");
    }

    if (signal) {
      const res = await fetch(`/api/frame/${index}`, {
        cache: "no-store",
        signal,
      });
      if (!res.ok) {
        throw new Error(`HTTP ${res.status} fetching frame ${index}`);
      }
      const buf = await res.arrayBuffer();
      const frame = decodeTVF1(buf);
      this.put(frame);
      this.lastError = null;
      if (this.onUpdate) this.onUpdate();
      return frame;
    }

    this.cancelSingleFetch();
    if (debounceMs > 0) {
      await new Promise((resolve, reject) => {
        this.scrubCancel = () => reject(new DOMException("Scrub cancelled", "AbortError"));
        this.scrubTimer = setTimeout(() => {
          this.scrubTimer = null;
          this.scrubCancel = null;
          resolve();
        }, debounceMs);
      });
    }

    const controller = new AbortController();
    this.singleAbort = controller;
    try {
      const res = await fetch(`/api/frame/${index}`, {
        cache: "no-store",
        signal: controller.signal,
      });
      if (!res.ok) {
        throw new Error(`HTTP ${res.status} fetching frame ${index}`);
      }
      const buf = await res.arrayBuffer();
      const frame = decodeTVF1(buf);
      this.put(frame);
      this.lastError = null;
      if (this.onUpdate) this.onUpdate();
      return frame;
    } finally {
      if (this.singleAbort === controller) {
        this.singleAbort = null;
      }
    }
  }

  /**
   * Fetch a contiguous strided TVB1 batch and return the decoded frames array.
   */
  async fetchBatchFrames(start, count, stride, { signal = null } = {}) {
    if (this.nFrames === 0 || start >= this.nFrames) return [];
    if (signal && signal.aborted) {
      throw new DOMException("Aborted", "AbortError");
    }
    const clampedStart = Math.max(0, start | 0);
    const clampedStride = Math.max(1, stride | 0);
    const clampedCount = Math.max(1, Math.min(MAX_BATCH_FRAMES, count | 0));
    const url = `/api/frames?start=${clampedStart}&count=${clampedCount}&stride=${clampedStride}`;

    this.inFlightBatches++;
    if (this.onUpdate) this.onUpdate();
    try {
      const res = await fetch(url, { cache: "no-store", signal: signal || undefined });
      if (!res.ok) {
        throw new Error(
          `HTTP ${res.status} fetching batch (${clampedStart}, ${clampedCount}, ${clampedStride})`,
        );
      }
      const buf = await res.arrayBuffer();
      const frames = decodeTVB1(buf);
      for (let i = 0; i < frames.length; i++) {
        this.put(frames[i]);
      }
      this.lastError = null;
      return frames;
    } catch (err) {
      if (!(err && err.name === "AbortError")) {
        this.lastError = String(err);
      }
      throw err;
    } finally {
      this.inFlightBatches = Math.max(0, this.inFlightBatches - 1);
      if (this.onUpdate) this.onUpdate();
    }
  }

  /**
   * Fetch a contiguous strided TVB1 batch starting at `start` (always >= 0).
   */
  async fetchBatch(start, count, stride, { signal = null } = {}) {
    if (this.nFrames === 0 || start >= this.nFrames) return 0;
    const clampedStart = Math.max(0, start | 0);
    const clampedStride = Math.max(1, stride | 0);
    const clampedCount = Math.max(1, Math.min(MAX_BATCH_FRAMES, count | 0));
    const key = `${clampedStart}:${clampedCount}:${clampedStride}`;
    if (!signal && this.activePrefetches.has(key)) {
      return 0;
    }

    if (!signal) {
      this.activePrefetches.add(key);
    }
    try {
      const frames = await this.fetchBatchFrames(clampedStart, clampedCount, clampedStride, {
        signal,
      });
      return frames.length;
    } finally {
      if (!signal) {
        this.activePrefetches.delete(key);
      }
    }
  }

  /**
   * Immediately trigger a TVB1 prefetch batch aligned to a newly selected stride.
   */
  prefetchForStride(currentIdx, stride, direction = 1) {
    if (this.nFrames === 0) return;
    const cleanStride = Math.max(1, stride | 0);
    const dir = direction < 0 ? -1 : 1;
    const batchSize = this.computeBatchSize();
    if (dir > 0) {
      let start = Math.max(0, Math.min(this.nFrames - 1, currentIdx | 0));
      while (start < this.nFrames && this.lru.has(start)) {
        start += cleanStride;
      }
      if (start < this.nFrames) {
        this.fetchBatch(start, batchSize, cleanStride).catch(() => {});
      }
    } else {
      let end = Math.max(0, Math.min(this.nFrames - 1, currentIdx | 0));
      while (end >= 0 && this.lru.has(end)) {
        end -= cleanStride;
      }
      if (end >= 0) {
        const stepsBack = Math.min(batchSize - 1, Math.floor(end / cleanStride));
        const start = end - stepsBack * cleanStride;
        this.fetchBatch(start, stepsBack + 1, cleanStride).catch(() => {});
      }
    }
  }

  /**
   * Ensure lookahead frames are prefetched in either forward (+1) or reverse (-1) direction.
   */
  maybePrefetch(currentIdx, stride, direction) {
    if (this.nFrames === 0 || this.inFlightBatches >= 2) {
      return;
    }
    const dir = direction >= 0 ? 1 : -1;
    const batchSize = this.computeBatchSize();
    const threshold = Math.min(LOW_WATER_FRAMES, Math.max(4, Math.floor(batchSize * 0.6)));
    const ahead = this.countBufferedAhead(currentIdx, stride, dir);
    if (ahead >= threshold) {
      return;
    }

    if (dir > 0) {
      let start = currentIdx;
      while (start < this.nFrames && this.lru.has(start)) {
        start += stride;
      }
      if (start < this.nFrames) {
        this.fetchBatch(start, batchSize, stride).catch(() => {});
      }
    } else {
      let end = currentIdx;
      while (end >= 0 && this.lru.has(end)) {
        end -= stride;
      }
      if (end >= 0) {
        const stepsBack = Math.min(batchSize - 1, Math.floor(end / stride));
        const start = end - stepsBack * stride;
        this.fetchBatch(start, stepsBack + 1, stride).catch(() => {});
      }
    }
  }
}
