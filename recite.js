// ear.mjs
import * as ort from "./recite-ort.js";

// package/dist/runtime/audio.js
var Resampler = class _Resampler {
  from;
  to;
  ratio;
  cutoff;
  history = new Float32Array(0);
  /** Input position of the next output sample, relative to `history[0]`. */
  pos = 0;
  static TAPS = 16;
  constructor(from, to) {
    this.from = from;
    this.to = to;
    this.ratio = from / to;
    this.cutoff = Math.min(1, to / from) * 0.95;
  }
  push(input) {
    if (this.from === this.to)
      return input;
    const buf = new Float32Array(this.history.length + input.length);
    buf.set(this.history);
    buf.set(input, this.history.length);
    const taps = Math.ceil(_Resampler.TAPS / this.cutoff);
    const out = [];
    for (; this.pos + taps < buf.length; this.pos += this.ratio) {
      const c = Math.floor(this.pos);
      let s = 0;
      let norm = 0;
      for (let k = c - taps + 1; k <= c + taps; k++) {
        const x = (k - this.pos) * this.cutoff;
        const w = 0.5 + 0.5 * Math.cos(Math.PI * (k - this.pos) / (taps + 1));
        const h = (x === 0 ? 1 : Math.sin(Math.PI * x) / (Math.PI * x)) * w;
        norm += h;
        if (k >= 0)
          s += buf[k] * h;
      }
      out.push(s / norm);
    }
    const keep = Math.max(0, Math.floor(this.pos) - taps);
    this.history = buf.slice(keep);
    this.pos -= keep;
    return Float32Array.from(out);
  }
  /** The samples still held back for the filter's right side. */
  flush() {
    const taps = Math.ceil(_Resampler.TAPS / this.cutoff);
    return this.from === this.to ? new Float32Array(0) : this.push(new Float32Array(taps + 1));
  }
};

// package/dist/runtime/fbank.js
var SAMPLE_RATE = 16e3;
var WIN = 400;
var HOP = 160;
var NFFT = 512;
var MELS = 80;
var EPS = 11920928955078125e-23;
var mel = (hz) => 1127 * Math.log(1 + hz / 700);
var povey = Float64Array.from({ length: WIN }, (_, i) => Math.pow(0.5 - 0.5 * Math.cos(2 * Math.PI * i / (WIN - 1)), 0.85));
var makeMelBank = (highFrequency) => {
  const lo = mel(20);
  const hi = mel(highFrequency);
  const step = (hi - lo) / (MELS + 1);
  return Array.from({ length: MELS }, (_, m) => {
    const [l, c, r] = [lo + m * step, lo + (m + 1) * step, lo + (m + 2) * step];
    const bins = [];
    const weights = [];
    for (let k = 0; k < NFFT / 2; k++) {
      const f = mel(k * SAMPLE_RATE / NFFT);
      const v = Math.min((f - l) / (c - l), (r - f) / (r - c));
      if (v > 0) {
        bins.push(k);
        weights.push(v);
      }
    }
    return { start: bins[0] ?? 0, weights: Float64Array.from(weights) };
  });
};
var melBank = makeMelBank(SAMPLE_RATE / 2 - 400);
var cos = Float64Array.from({ length: NFFT / 2 }, (_, k) => Math.cos(-2 * Math.PI * k / NFFT));
var sin = Float64Array.from({ length: NFFT / 2 }, (_, k) => Math.sin(-2 * Math.PI * k / NFFT));
var reversed = Uint16Array.from({ length: NFFT }, (_, i) => {
  let r = 0;
  for (let b = 1, x = i; b < NFFT; b <<= 1, x >>= 1)
    r = r << 1 | x & 1;
  return r;
});
function fft(re, im) {
  for (let i = 0; i < NFFT; i++) {
    const j = reversed[i];
    if (i < j) {
      const r = re[i];
      re[i] = re[j];
      re[j] = r;
    }
  }
  for (let a = 0; a < NFFT; a += 2) {
    const xr = re[a + 1];
    re[a + 1] = re[a] - xr;
    re[a] += xr;
  }
  {
    const wr = cos[NFFT / 4];
    const wi = sin[NFFT / 4];
    for (let a = 0; a < NFFT; a += 4) {
      const b = a + 2;
      const xr = re[b];
      re[b] = re[a] - xr;
      re[a] += xr;
      const c = a + 1, e = a + 3;
      const yr = re[e] * wr;
      const yi = re[e] * wi;
      re[e] = re[c] - yr;
      im[e] = -yi;
      re[c] += yr;
      im[c] = yi;
    }
  }
  for (let len = 8; len < NFFT; len <<= 1) {
    const half2 = len >> 1;
    const stride = NFFT / len;
    for (let a = 0; a < NFFT; a += len) {
      const b = a + half2;
      const xr = re[b];
      const xi = im[b];
      re[b] = re[a] - xr;
      im[b] = im[a] - xi;
      re[a] += xr;
      im[a] += xi;
    }
    for (let k = 1; k < half2; k++) {
      const wr = cos[k * stride];
      const wi = sin[k * stride];
      for (let a = k; a < NFFT; a += len) {
        const b = a + half2;
        const xr = re[b] * wr - im[b] * wi;
        const xi = re[b] * wi + im[b] * wr;
        re[b] = re[a] - xr;
        im[b] = im[a] - xi;
        re[a] += xr;
        im[a] += xi;
      }
    }
  }
  const half = NFFT >> 1;
  re[0] += re[half];
  im[0] += im[half];
  for (let a = 1; a < half; a++) {
    const b = a + half;
    const wr = cos[a];
    const wi = sin[a];
    re[a] += re[b] * wr - im[b] * wi;
    im[a] += re[b] * wi + im[b] * wr;
  }
}
var Fbank = class {
  bank;
  /** The bank's weights end to end, and each filter's first and last-plus-one bin: one array read a weight. */
  flat;
  constructor(options = {}) {
    this.bank = options.highFrequency === void 0 ? melBank : makeMelBank(options.highFrequency);
    const starts = Int32Array.from(this.bank, (b) => b.start);
    const ends = Int32Array.from(this.bank, (b) => b.start + b.weights.length);
    const weights = new Float64Array(this.bank.reduce((n, b) => n + b.weights.length, 0));
    let at = 0;
    for (const b of this.bank) {
      weights.set(b.weights, at);
      at += b.weights.length;
    }
    this.flat = { starts, ends, weights };
  }
  pending = new Float32Array(0);
  re = new Float64Array(NFFT);
  im = new Float64Array(NFFT);
  /** Accepts 16 kHz float samples in [-1, 1]; returns every newly complete frame. */
  push(samples) {
    const buf = new Float32Array(this.pending.length + samples.length);
    buf.set(this.pending);
    buf.set(samples, this.pending.length);
    const { re, im } = this;
    const out = [];
    let off = 0;
    for (; off + WIN <= buf.length; off += HOP) {
      re.fill(0, WIN);
      im.fill(0);
      let mean = 0;
      for (let i = 0; i < WIN; i++)
        mean += buf[off + i];
      mean /= WIN;
      let prev = buf[off] - mean;
      for (let i = 0; i < WIN; i++) {
        const x = buf[off + i] - mean;
        re[i] = (x - 0.97 * prev) * povey[i];
        prev = x;
      }
      fft(re, im);
      const frame = new Float32Array(MELS);
      const { starts, ends, weights } = this.flat;
      for (let m = 0, w = 0; m < MELS; m++) {
        let e = 0;
        for (let k = starts[m], end = ends[m]; k < end; k++, w++)
          e += weights[w] * (re[k] * re[k] + im[k] * im[k]);
        frame[m] = Math.log(Math.max(e, EPS));
      }
      out.push(frame);
    }
    this.pending = buf.slice(off);
    return out;
  }
};

// package/dist/runtime/v6-cmvn.js
var MEL_BINS = 80;
var VERIFIER_FEAT_DIM = 82;
var RUNNING_CMVN_WINDOW_FRAMES = 1e3;
var CMVN_PRIOR_WEIGHT = 50;
var CMVN_VAR_FLOOR = 0.01;
var GLOBAL_PRIOR_MEAN = -8;
var GLOBAL_PRIOR_VAR = 16;
var RunningCmvnBuffer = class {
  maxFrames;
  windowFrames;
  raw;
  speech;
  sumX = new Float64Array(MEL_BINS);
  sumX2 = new Float64Array(MEL_BINS);
  speechCount = 0;
  totalFrames = 0;
  // Store pre-computed normalized 82-dim frames in a ring/growable buffer for O(1) crop slicing!
  norm82;
  capacity;
  prevLogE = 0;
  constructor(options = {}) {
    this.windowFrames = options.windowFrames ?? RUNNING_CMVN_WINDOW_FRAMES;
    this.maxFrames = this.windowFrames;
    this.raw = new Float32Array(this.maxFrames * MEL_BINS);
    this.speech = new Uint8Array(this.maxFrames);
    this.capacity = options.initialCapacity ?? 4096;
    this.norm82 = new Float32Array(this.capacity * VERIFIER_FEAT_DIM);
  }
  get length() {
    return this.totalFrames;
  }
  ensureCapacity(needed) {
    if (needed <= this.capacity)
      return;
    let next = this.capacity;
    while (next < needed)
      next *= 2;
    const grown = new Float32Array(next * VERIFIER_FEAT_DIM);
    grown.set(this.norm82.subarray(0, this.totalFrames * VERIFIER_FEAT_DIM));
    this.norm82 = grown;
    this.capacity = next;
  }
  /**
   * Push one or more 10 ms 80-dim fbank frames (`fbank.length === nFrames * 80`)
   * with optional per-frame speech mask (`isSpeech[t] === 1` updates running CMVN).
   */
  push(fbank80, isSpeech) {
    const nFrames = Math.floor(fbank80.length / MEL_BINS);
    if (nFrames <= 0)
      return;
    this.ensureCapacity(this.totalFrames + nFrames);
    const priorX = CMVN_PRIOR_WEIGHT * GLOBAL_PRIOR_MEAN;
    const priorX2 = CMVN_PRIOR_WEIGHT * (GLOBAL_PRIOR_VAR + GLOBAL_PRIOR_MEAN * GLOBAL_PRIOR_MEAN);
    for (let t = 0; t < nFrames; t++) {
      const srcOff = t * MEL_BINS;
      const slot = this.totalFrames % this.maxFrames;
      if (this.totalFrames >= this.maxFrames && this.speech[slot] === 1) {
        const oldOff = slot * MEL_BINS;
        for (let m = 0; m < MEL_BINS; m++) {
          const v = this.raw[oldOff + m];
          this.sumX[m] -= v;
          this.sumX2[m] -= v * v;
        }
        this.speechCount--;
      }
      let eSum = 0;
      for (let m = 0; m < MEL_BINS; m++)
        eSum += fbank80[srcOff + m];
      const frameMean = eSum / MEL_BINS;
      const spFlag = isSpeech !== void 0 ? isSpeech[t] ? 1 : 0 : frameMean >= -13.5 ? 1 : 0;
      const dstRawOff = slot * MEL_BINS;
      for (let m = 0; m < MEL_BINS; m++) {
        const v = fbank80[srcOff + m];
        this.raw[dstRawOff + m] = v;
        if (spFlag === 1) {
          this.sumX[m] += v;
          this.sumX2[m] += v * v;
        }
      }
      this.speech[slot] = spFlag;
      if (spFlag === 1)
        this.speechCount++;
      const totN = this.speechCount + CMVN_PRIOR_WEIGHT;
      const outOff = this.totalFrames * VERIFIER_FEAT_DIM;
      for (let m = 0; m < MEL_BINS; m++) {
        const mean = (this.sumX[m] + priorX) / totN;
        const ex2 = (this.sumX2[m] + priorX2) / totN;
        const variance = Math.max(CMVN_VAR_FLOOR, ex2 - mean * mean);
        this.norm82[outOff + m] = (fbank80[srcOff + m] - mean) / Math.sqrt(variance);
      }
      const logE = (frameMean - GLOBAL_PRIOR_MEAN) * 0.25;
      const deltaE = this.totalFrames > 0 ? logE - this.prevLogE : 0;
      this.prevLogE = logE;
      this.norm82[outOff + 80] = logE;
      this.norm82[outOff + 81] = deltaE;
      this.totalFrames++;
    }
  }
  /** Slice a pre-normalized `[start10, end10)` crop with padding if shorter than `minFrames`. */
  slice(start10, end10, minFrames = 16, maxFrames = 420) {
    if (this.totalFrames === 0)
      return null;
    const s = Math.max(0, Math.min(start10, this.totalFrames - 1));
    let e = Math.max(s + 1, Math.min(end10, this.totalFrames));
    if (e - s > maxFrames)
      e = s + maxFrames;
    const rawFrames = e - s;
    const outFrames = Math.max(minFrames, rawFrames);
    const out = new Float32Array(outFrames * VERIFIER_FEAT_DIM);
    out.set(this.norm82.subarray(s * VERIFIER_FEAT_DIM, e * VERIFIER_FEAT_DIM));
    return { data: out, frames: outFrames };
  }
  /**
   * Slice `[start10, end10)` capped at `maxFrames` (default 600 = 6.0 s).
   * Whenever the raw span exceeds `trimAboveFrames` (default 350 = 3.5 s) and 20 ms VAD is supplied,
   * compresses contiguous non-speech runs (`vadRec < 0.30`) longer than `maxSilenceRun10`
   * (default 30 = 300 ms) down to `maxSilenceRun10`, keeping cross-ayah pauses inside the verifier's
   * reliable training horizon without truncating flanking speech.
   */
  sliceWithSilenceTrim(start10, end10, maskStart10, maskEnd10, vad20, total20 = 0, minFrames = 16, maxFrames = 600, maxSilenceRun10 = 30, trimAboveFrames = 350) {
    if (this.totalFrames === 0)
      return null;
    const s = Math.max(0, Math.min(start10, this.totalFrames - 1));
    const e = Math.max(s + 1, Math.min(end10, this.totalFrames));
    const rawFrames = e - s;
    if (rawFrames <= trimAboveFrames || !vad20 || total20 <= 0) {
      const exceededMaxFrames2 = rawFrames > maxFrames;
      const effEnd = exceededMaxFrames2 ? s + maxFrames : e;
      const keepFrames = effEnd - s;
      const outFrames2 = Math.max(minFrames, keepFrames);
      const out2 = new Float32Array(outFrames2 * VERIFIER_FEAT_DIM);
      out2.set(this.norm82.subarray(s * VERIFIER_FEAT_DIM, effEnd * VERIFIER_FEAT_DIM));
      const relLo2 = Math.max(0, Math.min(outFrames2, maskStart10 - s));
      const relHi2 = Math.max(relLo2, Math.min(outFrames2, maskEnd10 - s));
      return { data: out2, frames: outFrames2, rawFrames, trimmedFrames: rawFrames, relLo: relLo2, relHi: relHi2, exceededMaxFrames: exceededMaxFrames2 };
    }
    const kept = [];
    let silenceRun = 0;
    let relLo = -1;
    let relHi = 0;
    for (let t = s; t < e; t++) {
      const f20 = Math.min(total20 - 1, Math.max(0, Math.floor(t / 2)));
      const isSpeech = vad20[f20 * 3 + 1] >= 0.3;
      if (isSpeech) {
        silenceRun = 0;
      } else {
        silenceRun++;
        if (silenceRun > maxSilenceRun10)
          continue;
      }
      const outIdx = kept.length;
      if (relLo < 0 && t >= maskStart10)
        relLo = outIdx;
      if (t < maskEnd10)
        relHi = outIdx + 1;
      kept.push(t);
    }
    const trimmedFrames = kept.length;
    const exceededMaxFrames = trimmedFrames > maxFrames;
    const keepCount = exceededMaxFrames ? maxFrames : trimmedFrames;
    const outFrames = Math.max(minFrames, keepCount);
    const out = new Float32Array(outFrames * VERIFIER_FEAT_DIM);
    for (let i = 0; i < keepCount; i++) {
      const srcOff = kept[i] * VERIFIER_FEAT_DIM;
      out.set(this.norm82.subarray(srcOff, srcOff + VERIFIER_FEAT_DIM), i * VERIFIER_FEAT_DIM);
    }
    const finalLo = relLo < 0 ? 0 : Math.min(outFrames, relLo);
    const finalHi = Math.max(finalLo, Math.min(outFrames, relHi));
    return { data: out, frames: outFrames, rawFrames, trimmedFrames, relLo: finalLo, relHi: finalHi, exceededMaxFrames };
  }
};

// package/dist/runtime/v6-listener.js
function makeZeroTensor(shape, dtype) {
  const n = shape.reduce((a, b) => a * b, 1);
  if (dtype === "int64")
    return { type: "int64", data: new BigInt64Array(n), dims: shape };
  return { type: "float32", data: new Float32Array(n), dims: shape };
}
function createV6StreamListener(manifest, backend, options = {}) {
  const topK = options.topK ?? 5;
  const resetOnPauseMs = options.resetOnPauseMs ?? 0;
  const pauseFrames40 = resetOnPauseMs > 0 ? Math.max(4, Math.round(resetOnPauseMs / 40)) : 0;
  const blankFallbackFrames40 = resetOnPauseMs > 0 ? Math.max(16, pauseFrames40 + 6) : 0;
  const V = manifest.vocabSize;
  const win10 = manifest.inputWindow10ms;
  const stride10 = manifest.stride10ms;
  const chunk20 = manifest.chunkFrames20ms;
  const chunk40 = chunk20 >> 1;
  const idToChar = [""];
  let nsId = -1;
  for (let i = 0; i < manifest.tokens.length; i++) {
    const ch = manifest.tokens[i];
    idToChar.push(ch);
    if (ch === "§")
      nsId = i + 1;
  }
  let fbank = new Fbank();
  let resampler = null;
  let cmvn = new RunningCmvnBuffer();
  let states = [];
  let pending10 = [];
  let pendingCount = 0;
  let frame40 = 0;
  let frame20 = 0;
  let prevTok = 0;
  let prevStart = 0;
  let prevPeak = 0;
  let consecPause40 = 0;
  let consecBlank40 = 0;
  let speechSinceReset = false;
  const initStates = () => {
    states = manifest.stateShapes.map((sh, i) => makeZeroTensor(sh, manifest.stateDtypes[i] ?? "float32"));
  };
  initStates();
  const reset = () => {
    fbank = new Fbank();
    resampler = null;
    cmvn = new RunningCmvnBuffer();
    pending10 = [];
    pendingCount = 0;
    frame40 = 0;
    frame20 = 0;
    prevTok = 0;
    prevStart = 0;
    prevPeak = 0;
    consecPause40 = 0;
    consecBlank40 = 0;
    speechSinceReset = false;
    initStates();
  };
  async function runOneChunk(window80, emit40 = chunk40) {
    const emit20 = emit40 * 2;
    const emit10 = Math.min(stride10, emit40 * 4);
    const feeds = {
      fbank: { type: "float32", data: window80, dims: [1, win10, 80] }
    };
    for (let i = 0; i < states.length; i++) {
      feeds[manifest.inputNames[i + 1]] = states[i];
    }
    const out = await backend.run(feeds);
    const streamLp = out.stream_phonemes.data;
    const vadLp = out.vad_probs.data;
    const holds = out.prosody_holds.data;
    const sigQ = out.signal_quality.data;
    for (let i = 0; i < states.length; i++) {
      states[i] = out[manifest.outputNames[i + 4]];
    }
    const vadProbs = new Float32Array(emit20 * 3);
    const speechMask10 = new Uint8Array(emit10);
    for (let t = 0; t < emit20; t++) {
      const p0 = Math.exp(vadLp[t * 3 + 0]);
      const p1 = Math.exp(vadLp[t * 3 + 1]);
      const p2 = Math.exp(vadLp[t * 3 + 2]);
      vadProbs[t * 3 + 0] = p0;
      vadProbs[t * 3 + 1] = p1;
      vadProbs[t * 3 + 2] = p2;
      const isRec = p1 >= 0.5 ? 1 : 0;
      if (t * 2 < emit10)
        speechMask10[t * 2] = isRec;
      if (t * 2 + 1 < emit10)
        speechMask10[t * 2 + 1] = isRec;
    }
    cmvn.push(window80.subarray(0, emit10 * 80), speechMask10);
    const phonemes = [];
    const ids = new Uint16Array(emit40 * topK);
    const probs = new Float32Array(emit40 * topK);
    for (let t = 0; t < emit40; t++) {
      const off = t * V;
      let bestId = 0;
      let bestLp = streamLp[off];
      const topIds = new Int32Array(topK).fill(0);
      const topLps = new Float32Array(topK).fill(-Infinity);
      for (let v = 0; v < V; v++) {
        const lp = streamLp[off + v];
        if (lp > bestLp) {
          bestLp = lp;
          bestId = v;
        }
        if (lp > topLps[topK - 1]) {
          let pos = topK - 1;
          while (pos > 0 && lp > topLps[pos - 1]) {
            topLps[pos] = topLps[pos - 1];
            topIds[pos] = topIds[pos - 1];
            pos--;
          }
          topLps[pos] = lp;
          topIds[pos] = v;
        }
      }
      for (let k = 0; k < topK; k++) {
        ids[t * topK + k] = topIds[k];
        probs[t * topK + k] = Math.exp(topLps[k]);
      }
      const absF = frame40 + t;
      const prob = Math.exp(bestLp);
      const effId = bestId === nsId ? 0 : bestId;
      const vadRec = 0.5 * (vadProbs[t * 6 + 1] + vadProbs[t * 6 + 4]);
      if (effId === 0) {
        consecBlank40++;
        if (vadRec < 0.35)
          consecPause40++;
        else
          consecPause40 = 0;
      } else {
        consecBlank40 = 0;
        consecPause40 = 0;
        speechSinceReset = true;
      }
      if (effId !== prevTok) {
        if (prevTok !== 0) {
          phonemes.push({ p: idToChar[prevTok], start: prevStart, end: absF - 1, conf: prevPeak });
        }
        prevTok = effId;
        prevStart = absF;
        prevPeak = prob;
      } else if (effId !== 0 && prob > prevPeak) {
        prevPeak = prob;
      }
    }
    if (pauseFrames40 > 0 && speechSinceReset && (consecPause40 >= pauseFrames40 || consecBlank40 >= blankFallbackFrames40)) {
      initStates();
      consecPause40 = 0;
      consecBlank40 = 0;
      speechSinceReset = false;
    }
    const evidence = {
      inventory: manifest.inventory,
      frameMs: 40,
      phonemes,
      posteriors: { k: topK, startFrame: frame40, nFrames: emit40, ids: Array.from(ids), probs: Array.from(probs) }
    };
    const chunk = {
      evidence,
      vadProbs20ms: vadProbs,
      prosodyHolds20ms: Float32Array.from(holds.subarray(0, emit20 * 3)),
      signalQuality40ms: Float32Array.from(sigQ.subarray(0, emit40 * 2)),
      startFrame20ms: frame20,
      nFrames20ms: emit20
    };
    frame40 += emit40;
    frame20 += emit20;
    return chunk;
  }
  async function drainAvailable(flushAll) {
    const out = [];
    while (pendingCount >= win10) {
      const win = Float32Array.from(pending10.slice(0, win10 * 80));
      pending10 = pending10.slice(stride10 * 80);
      pendingCount -= stride10;
      out.push(await runOneChunk(win, chunk40));
    }
    if (flushAll) {
      while (pendingCount > 0) {
        const padded = new Float32Array(win10 * 80).fill(-15);
        const take = Math.min(pendingCount, win10);
        padded.set(pending10.slice(0, take * 80));
        const emit40 = pendingCount >= stride10 ? chunk40 : Math.max(1, Math.round(pendingCount / 4));
        if (pendingCount > stride10) {
          pending10 = pending10.slice(stride10 * 80);
          pendingCount -= stride10;
        } else {
          pending10 = [];
          pendingCount = 0;
        }
        out.push(await runOneChunk(padded, emit40));
      }
      if (prevTok !== 0) {
        const last = out.at(-1);
        if (last) {
          last.evidence.phonemes.push({ p: idToChar[prevTok], start: prevStart, end: Math.max(prevStart, frame40 - 1), conf: prevPeak });
        } else {
          out.push({
            evidence: {
              inventory: manifest.inventory,
              frameMs: 40,
              phonemes: [{ p: idToChar[prevTok], start: prevStart, end: Math.max(prevStart, frame40 - 1), conf: prevPeak }]
            },
            vadProbs20ms: new Float32Array(0),
            prosodyHolds20ms: new Float32Array(0),
            signalQuality40ms: new Float32Array(0),
            startFrame20ms: frame20,
            nFrames20ms: 0
          });
        }
        prevTok = 0;
      }
    }
    return out;
  }
  return {
    manifest,
    get cmvn() {
      return cmvn;
    },
    async pushAudio(samples, sampleRate) {
      let pcm = samples;
      if (sampleRate !== SAMPLE_RATE) {
        if (!resampler || resampler.from !== sampleRate)
          resampler = new Resampler(sampleRate, SAMPLE_RATE);
        pcm = resampler.push(samples);
      }
      const frames = fbank.push(pcm);
      for (const f of frames) {
        for (let m = 0; m < 80; m++)
          pending10.push(f[m]);
        pendingCount++;
      }
      return drainAvailable(false);
    },
    async end() {
      if (resampler) {
        const tail = resampler.flush();
        if (tail.length) {
          const frames = fbank.push(tail);
          for (const f of frames) {
            for (let m = 0; m < 80; m++)
              pending10.push(f[m]);
            pendingCount++;
          }
        }
      }
      if (pendingCount > 0 || frame40 > 0) {
        for (let t = 0; t < 12; t++) {
          for (let m = 0; m < 80; m++)
            pending10.push(-15);
          pendingCount++;
        }
      }
      return drainAvailable(true);
    },
    reset
  };
}

// package/dist/models-v6.json
var models_v6_default = {
  schema: 2,
  tiers: [
    {
      tier: "lite",
      id: "tilawa-v6-lite-int8",
      version: "2",
      base: "models/tilawa-v6-lite-int8/2/",
      bytes: 25730001,
      sha256: "fa3afec750979740f4477cee9837f9fbe07290eea239e11743baddb06f19d8a0",
      supported: [
        "wrong_word",
        "omitted_word",
        "added_word",
        "skipped_passage",
        "short_vowel",
        "long_vowel",
        "vowel_length",
        "consonant_h_ha",
        "consonant_ain_hamza",
        "consonant_sad_sin",
        "consonant_dad_dal",
        "consonant_ta_ta",
        "consonant_qaf_kaf",
        "consonant_dhal_zay",
        "consonant_tha_sin",
        "consonant_zha_dhal",
        "consonant_kha_ha",
        "consonant_shin_sin",
        "consonant_other",
        "missing_shadda",
        "madd_natural",
        "tafkheem",
        "ghunna",
        "qalqalah"
      ],
      manifest: {
        schema: 3,
        id: "tilawa-v6-lite-int8",
        file: "model.onnx",
        sha256: "fa3afec750979740f4477cee9837f9fbe07290eea239e11743baddb06f19d8a0",
        bytes: 25730001,
        checkpointFile: "latest.pt",
        checkpointSha256: "54e0ebf87fda55a7ffc25f100046706beebf7aae1ef9b214e5a5ec1be1280edc",
        inventory: "tilawa-hafs-v6-45",
        vocabSize: 45,
        tokens: "ءهعحغخقكجشيضلɫرʀنمتدطسزصثذظفبوŋɱaiuāīū§QTBJD",
        sampleRate: 16e3,
        frameMs: 40,
        auxFrameMs: 20,
        chunkFrames20ms: 16,
        leftContextFrames20ms: 128,
        rightContextFrames20ms: 0,
        inputWindow10ms: 45,
        stride10ms: 32,
        shift10ms: -8,
        inputNames: [
          "fbank",
          "state_in_0",
          "state_in_1",
          "state_in_2",
          "state_in_3",
          "state_in_4",
          "state_in_5",
          "state_in_6",
          "state_in_7",
          "state_in_8",
          "state_in_9",
          "state_in_10",
          "state_in_11",
          "state_in_12",
          "state_in_13",
          "state_in_14",
          "state_in_15",
          "state_in_16",
          "state_in_17",
          "state_in_18",
          "state_in_19",
          "state_in_20",
          "state_in_21",
          "state_in_22",
          "state_in_23",
          "state_in_24",
          "state_in_25",
          "state_in_26",
          "state_in_27",
          "state_in_28",
          "state_in_29",
          "state_in_30",
          "state_in_31",
          "state_in_32",
          "state_in_33",
          "state_in_34",
          "state_in_35",
          "state_in_36",
          "state_in_37",
          "state_in_38",
          "state_in_39",
          "state_in_40",
          "state_in_41",
          "state_in_42",
          "state_in_43",
          "state_in_44",
          "state_in_45",
          "state_in_46",
          "state_in_47",
          "state_in_48",
          "state_in_49",
          "state_in_50",
          "state_in_51",
          "state_in_52",
          "state_in_53",
          "state_in_54",
          "state_in_55",
          "state_in_56",
          "state_in_57",
          "state_in_58",
          "state_in_59",
          "state_in_60",
          "state_in_61",
          "state_in_62",
          "state_in_63",
          "state_in_64",
          "state_in_65",
          "state_in_66",
          "state_in_67",
          "state_in_68",
          "state_in_69",
          "state_in_70",
          "state_in_71",
          "state_in_72",
          "state_in_73",
          "state_in_74",
          "state_in_75",
          "state_in_76",
          "state_in_77",
          "state_in_78",
          "state_in_79"
        ],
        outputNames: [
          "stream_phonemes",
          "vad_probs",
          "prosody_holds",
          "signal_quality",
          "state_out_0",
          "state_out_1",
          "state_out_2",
          "state_out_3",
          "state_out_4",
          "state_out_5",
          "state_out_6",
          "state_out_7",
          "state_out_8",
          "state_out_9",
          "state_out_10",
          "state_out_11",
          "state_out_12",
          "state_out_13",
          "state_out_14",
          "state_out_15",
          "state_out_16",
          "state_out_17",
          "state_out_18",
          "state_out_19",
          "state_out_20",
          "state_out_21",
          "state_out_22",
          "state_out_23",
          "state_out_24",
          "state_out_25",
          "state_out_26",
          "state_out_27",
          "state_out_28",
          "state_out_29",
          "state_out_30",
          "state_out_31",
          "state_out_32",
          "state_out_33",
          "state_out_34",
          "state_out_35",
          "state_out_36",
          "state_out_37",
          "state_out_38",
          "state_out_39",
          "state_out_40",
          "state_out_41",
          "state_out_42",
          "state_out_43",
          "state_out_44",
          "state_out_45",
          "state_out_46",
          "state_out_47",
          "state_out_48",
          "state_out_49",
          "state_out_50",
          "state_out_51",
          "state_out_52",
          "state_out_53",
          "state_out_54",
          "state_out_55",
          "state_out_56",
          "state_out_57",
          "state_out_58",
          "state_out_59",
          "state_out_60",
          "state_out_61",
          "state_out_62",
          "state_out_63",
          "state_out_64",
          "state_out_65",
          "state_out_66",
          "state_out_67",
          "state_out_68",
          "state_out_69",
          "state_out_70",
          "state_out_71",
          "state_out_72",
          "state_out_73",
          "state_out_74",
          "state_out_75",
          "state_out_76",
          "state_out_77",
          "state_out_78",
          "state_out_79"
        ],
        stateShapes: [
          [
            128,
            1,
            96
          ],
          [
            1,
            1,
            128,
            120
          ],
          [
            128,
            1,
            48
          ],
          [
            128,
            1,
            48
          ],
          [
            1,
            160,
            15
          ],
          [
            1,
            160,
            15
          ],
          [
            128,
            1,
            96
          ],
          [
            1,
            1,
            128,
            120
          ],
          [
            128,
            1,
            48
          ],
          [
            128,
            1,
            48
          ],
          [
            1,
            160,
            15
          ],
          [
            1,
            160,
            15
          ],
          [
            64,
            1,
            96
          ],
          [
            1,
            1,
            64,
            144
          ],
          [
            64,
            1,
            48
          ],
          [
            64,
            1,
            48
          ],
          [
            1,
            192,
            15
          ],
          [
            1,
            192,
            15
          ],
          [
            64,
            1,
            96
          ],
          [
            1,
            1,
            64,
            144
          ],
          [
            64,
            1,
            48
          ],
          [
            64,
            1,
            48
          ],
          [
            1,
            192,
            15
          ],
          [
            1,
            192,
            15
          ],
          [
            32,
            1,
            96
          ],
          [
            1,
            1,
            32,
            192
          ],
          [
            32,
            1,
            48
          ],
          [
            32,
            1,
            48
          ],
          [
            1,
            256,
            7
          ],
          [
            1,
            256,
            7
          ],
          [
            32,
            1,
            96
          ],
          [
            1,
            1,
            32,
            192
          ],
          [
            32,
            1,
            48
          ],
          [
            32,
            1,
            48
          ],
          [
            1,
            256,
            7
          ],
          [
            1,
            256,
            7
          ],
          [
            16,
            1,
            192
          ],
          [
            1,
            1,
            16,
            240
          ],
          [
            16,
            1,
            96
          ],
          [
            16,
            1,
            96
          ],
          [
            1,
            320,
            7
          ],
          [
            1,
            320,
            7
          ],
          [
            16,
            1,
            192
          ],
          [
            1,
            1,
            16,
            240
          ],
          [
            16,
            1,
            96
          ],
          [
            16,
            1,
            96
          ],
          [
            1,
            320,
            7
          ],
          [
            1,
            320,
            7
          ],
          [
            16,
            1,
            192
          ],
          [
            1,
            1,
            16,
            240
          ],
          [
            16,
            1,
            96
          ],
          [
            16,
            1,
            96
          ],
          [
            1,
            320,
            7
          ],
          [
            1,
            320,
            7
          ],
          [
            32,
            1,
            96
          ],
          [
            1,
            1,
            32,
            192
          ],
          [
            32,
            1,
            48
          ],
          [
            32,
            1,
            48
          ],
          [
            1,
            256,
            7
          ],
          [
            1,
            256,
            7
          ],
          [
            32,
            1,
            96
          ],
          [
            1,
            1,
            32,
            192
          ],
          [
            32,
            1,
            48
          ],
          [
            32,
            1,
            48
          ],
          [
            1,
            256,
            7
          ],
          [
            1,
            256,
            7
          ],
          [
            64,
            1,
            96
          ],
          [
            1,
            1,
            64,
            144
          ],
          [
            64,
            1,
            48
          ],
          [
            64,
            1,
            48
          ],
          [
            1,
            192,
            15
          ],
          [
            1,
            192,
            15
          ],
          [
            64,
            1,
            96
          ],
          [
            1,
            1,
            64,
            144
          ],
          [
            64,
            1,
            48
          ],
          [
            64,
            1,
            48
          ],
          [
            1,
            192,
            15
          ],
          [
            1,
            192,
            15
          ],
          [
            1,
            128,
            3,
            19
          ],
          [
            1
          ]
        ],
        stateDtypes: [
          "float32",
          "float32",
          "float32",
          "float32",
          "float32",
          "float32",
          "float32",
          "float32",
          "float32",
          "float32",
          "float32",
          "float32",
          "float32",
          "float32",
          "float32",
          "float32",
          "float32",
          "float32",
          "float32",
          "float32",
          "float32",
          "float32",
          "float32",
          "float32",
          "float32",
          "float32",
          "float32",
          "float32",
          "float32",
          "float32",
          "float32",
          "float32",
          "float32",
          "float32",
          "float32",
          "float32",
          "float32",
          "float32",
          "float32",
          "float32",
          "float32",
          "float32",
          "float32",
          "float32",
          "float32",
          "float32",
          "float32",
          "float32",
          "float32",
          "float32",
          "float32",
          "float32",
          "float32",
          "float32",
          "float32",
          "float32",
          "float32",
          "float32",
          "float32",
          "float32",
          "float32",
          "float32",
          "float32",
          "float32",
          "float32",
          "float32",
          "float32",
          "float32",
          "float32",
          "float32",
          "float32",
          "float32",
          "float32",
          "float32",
          "float32",
          "float32",
          "float32",
          "float32",
          "float32",
          "int64"
        ],
        heads: {
          stream_phonemes: [
            "B",
            8,
            45
          ],
          vad_probs: [
            "B",
            16,
            3
          ],
          prosody_holds: [
            "B",
            16,
            3
          ],
          signal_quality: [
            "B",
            8,
            2
          ]
        },
        trainingManifestSha256: "a592cf0af403ca8d4e6fe3ba2c8a30cc9fe1e69cedd63e931f7850f5a039bb01",
        augNoiseSha256: "edf6f6f1e9a81df08d854f3a41dbfb38885ccc7ed868eb3dc5acc8534fcb02f9",
        augRirSha256: "5d935410f0bfe95ff782ebbf6ed2e506b35a0cd8450b22bb166098610344a2b7",
        trainingSources: [
          {
            id: "MBZUAI/ArVoice",
            license: "cc-by-4.0",
            manifestSha256: "98ade23b24851329f0a528dac4edc0f453f71121"
          },
          {
            id: "Salama1429/tarteel-ai-everyayah-Quran",
            license: "cc-by-4.0",
            manifestSha256: "f52cc1f0daadb3b69ac1aea519717f4a449b13cd"
          },
          {
            id: "fawazahmed0/quran-audio",
            license: "cc0-1.0",
            manifestSha256: "9d5921942a8358b46ebfe7a32f95522fa96b50c1"
          },
          {
            id: "obadx/muaalem-annotated-v3",
            license: "mit",
            manifestSha256: "8e3fe50ec5efcc4beab054acdbd0178bc690c246"
          },
          {
            id: "rabah2026/Quran-Ayah-Corpus",
            license: "apache-2.0",
            manifestSha256: "80cad1ab411c2e54ba3411553c8bb7fab5f47042"
          },
          {
            id: "tarteel-ai/tlog",
            license: "cc-by-4.0",
            manifestSha256: "9fe4f7e6d1b372c2c11157d6d2f0f91ca344eb51"
          },
          {
            id: "zaibihassan/Quranic-Recitation-Data",
            license: "apache-2.0",
            manifestSha256: "38cd909ac076"
          },
          {
            id: "field-dev-v2",
            license: "consented",
            manifestSha256: "field-dev-v2-2026-11-24"
          },
          {
            id: "help/v1",
            license: "consented",
            manifestSha256: "help-v1-2026-09-30"
          }
        ]
      }
    }
  ],
  verifier: {
    id: "tilawa-v6-verifier-int8",
    version: "2",
    base: "models/tilawa-v6-verifier-int8/2/",
    file: "verifier.onnx",
    bytes: 13692713,
    sha256: "292b3eb01361e3d6c43b4ab07f68770026708e74abd0f9b0a91fc95057299a2a",
    manifest: {
      schema: "tilawa.v6.verifier/1",
      id: "tilawa-v6-verifier-int8",
      inventory: "tilawa-hafs-v6-45",
      vocabSize: 45,
      tokens: "ءهعحغخقكجشيضلɫرʀنمتدطسزصثذظفبوŋɱaiuāīū§QTBJD",
      frameMs: 20,
      inDim: 83,
      streamShift10ms: 0
    }
  },
  gate: {
    schema: "tilawa.v6.gate/1",
    calibrationSplit: "practice_dual_domain_channel_invariant_5fold_cv_1703.5min",
    classes: {
      skipped_passage: {
        bias: -9.92574,
        wVerifierLlr: 0.04371,
        wStreamLlr: 0.6,
        wHoldDurationDeficit: 2.57153,
        wHoldAbsence: 0,
        wVadRecitation: 0,
        wVadNonSpeech: 0,
        wSignalQuality: 0,
        wVerifierEditRatio: 3.19684,
        wDeclaredBonus: 0,
        wErrorHypEditRatio: 0,
        wFlankFitRatio: 0,
        wLlrPerPhoneme: 0.50217,
        confirmThreshold: 0.2324,
        uncertainThreshold: 0.12782,
        minSignalQuality: 0.25,
        maxVerifierLlr: 60
      },
      wrong_word: {
        bias: -6.49171,
        wVerifierLlr: 0.03404,
        wStreamLlr: 0.77275,
        wHoldDurationDeficit: 0,
        wHoldAbsence: 0,
        wVadRecitation: 0,
        wVadNonSpeech: 0,
        wSignalQuality: 0,
        wVerifierEditRatio: 0,
        wDeclaredBonus: 0,
        wErrorHypEditRatio: -0.86905,
        wFlankFitRatio: 0.55161,
        wLlrPerPhoneme: 0.16317,
        confirmThreshold: 0.51833,
        uncertainThreshold: 0.28508,
        minSignalQuality: 0.25,
        maxVerifierLlr: 60
      },
      omitted_word: {
        bias: -7.04964,
        wVerifierLlr: 0.01143,
        wStreamLlr: 0.67683,
        wHoldDurationDeficit: 0,
        wHoldAbsence: 0,
        wVadRecitation: 0,
        wVadNonSpeech: 0,
        wSignalQuality: 0,
        wVerifierEditRatio: 3.58618,
        wDeclaredBonus: 0,
        wErrorHypEditRatio: -3.40884,
        wFlankFitRatio: 3e-5,
        wLlrPerPhoneme: 0.39032,
        confirmThreshold: 0.2112,
        uncertainThreshold: 0.11616,
        minSignalQuality: 0.25,
        maxVerifierLlr: 60
      },
      added_word: {
        bias: -2.96169,
        wVerifierLlr: 0.08632,
        wStreamLlr: 0.30602,
        wHoldDurationDeficit: 0,
        wHoldAbsence: 0,
        wVadRecitation: 0,
        wVadNonSpeech: 0,
        wSignalQuality: 0,
        wVerifierEditRatio: 23e-5,
        wDeclaredBonus: 0,
        confirmThreshold: 0.39412,
        uncertainThreshold: 0.25,
        minSignalQuality: 0.25
      },
      short_vowel: {
        bias: -1.64498,
        wVerifierLlr: 0.02384,
        wStreamLlr: 0.13311,
        wHoldDurationDeficit: 0,
        wHoldAbsence: 0,
        wVadRecitation: 0.05865,
        wVadNonSpeech: -44e-5,
        wSignalQuality: 0,
        wVerifierEditRatio: 0,
        wDeclaredBonus: 5e-5,
        confirmThreshold: 0.32835,
        uncertainThreshold: 0.25,
        minSignalQuality: 0.3
      },
      makharij: {
        bias: -4.5,
        wVerifierLlr: 0.55,
        wStreamLlr: 0.08,
        wHoldDurationDeficit: 0,
        wHoldAbsence: 0,
        wVadRecitation: 0.4,
        wVadNonSpeech: -2.5,
        wSignalQuality: 1.5,
        wVerifierEditRatio: 1.2,
        wDeclaredBonus: 0.25,
        confirmThreshold: 0.98411,
        uncertainThreshold: 0.54126,
        minSignalQuality: 0.3
      },
      madd_natural: {
        bias: -2.50182,
        wVerifierLlr: 0.42891,
        wStreamLlr: 0.04468,
        wHoldDurationDeficit: 1.31879,
        wHoldAbsence: 1.66513,
        wVadRecitation: 0.16895,
        wVadNonSpeech: -64e-5,
        wSignalQuality: 572e-5,
        wVerifierEditRatio: 1.25663,
        wDeclaredBonus: 0.10148,
        confirmThreshold: 0.76733,
        uncertainThreshold: 0.42203,
        minSignalQuality: 0.3
      },
      long_vowel: {
        bias: -0.90227,
        wVerifierLlr: 0.05765,
        wStreamLlr: 0.26213,
        wHoldDurationDeficit: 0,
        wHoldAbsence: 0,
        wVadRecitation: 0,
        wVadNonSpeech: -3e-5,
        wSignalQuality: 0.13764,
        wVerifierEditRatio: -0.1436,
        wDeclaredBonus: 0,
        confirmThreshold: 0.84604,
        uncertainThreshold: 0.46532,
        minSignalQuality: 0.3
      },
      shadda: {
        bias: -3.8,
        wVerifierLlr: 0.15,
        wStreamLlr: 0.05,
        wHoldDurationDeficit: 2.6,
        wHoldAbsence: 3.2,
        wVadRecitation: 0.3,
        wVadNonSpeech: -2.5,
        wSignalQuality: 1.4,
        wVerifierEditRatio: 0,
        wDeclaredBonus: 0.2,
        confirmThreshold: 0.86606,
        uncertainThreshold: 0.47633,
        minSignalQuality: 0.32
      },
      ghunna: {
        bias: -3.8,
        wVerifierLlr: 0.15,
        wStreamLlr: 0.05,
        wHoldDurationDeficit: 2.6,
        wHoldAbsence: 3.2,
        wVadRecitation: 0.3,
        wVadNonSpeech: -2.5,
        wSignalQuality: 1.4,
        wVerifierEditRatio: 0,
        wDeclaredBonus: 0.2,
        confirmThreshold: 0.95753,
        uncertainThreshold: 0.52664,
        minSignalQuality: 0.32
      },
      tafkheem: {
        bias: -4.1,
        wVerifierLlr: 0.55,
        wStreamLlr: 0.08,
        wHoldDurationDeficit: 0,
        wHoldAbsence: 0,
        wVadRecitation: 0.4,
        wVadNonSpeech: -2.5,
        wSignalQuality: 1.5,
        wVerifierEditRatio: 1.2,
        wDeclaredBonus: 0.25,
        confirmThreshold: 0.78,
        uncertainThreshold: 0.429,
        minSignalQuality: 0.3
      },
      qalqalah: {
        bias: -4.1,
        wVerifierLlr: 0.55,
        wStreamLlr: 0.08,
        wHoldDurationDeficit: 0,
        wHoldAbsence: 0,
        wVadRecitation: 0.4,
        wVadNonSpeech: -2.5,
        wSignalQuality: 1.5,
        wVerifierEditRatio: 1.2,
        wDeclaredBonus: 0.25,
        confirmThreshold: 0.78,
        uncertainThreshold: 0.429,
        minSignalQuality: 0.3
      }
    }
  }
};

// finder.mjs
var FOLD = { "ɫ": "ل", "ʀ": "ر", "ŋ": "ن", "ɱ": "م", "Q": "ق", "T": "ط", "B": "ب", "J": "ج", "D": "د", "ā": "a", "ī": "i", "ū": "u", "§": "" };
var ALPHA = "ءهعحغخقكجشيضلرنمتدطسزصثذظفبوaiu";
var NEAR = ["حهخ", "عءغه", "قكغ", "سصزثش", "تطد", "دضذظ", "ذزظ", "نمل", "يi", "وu", "aiu", "كج", "فب", "هa", "ءa", "لن", "رل"];
var C = ALPHA.length + 1;
var COST = new Float32Array(C * C).fill(1);
for (let i = 0; i < C; i++) COST[i * C + i] = 0;
for (const g of NEAR) for (const a of g) for (const b of g) if (a !== b) COST[(ALPHA.indexOf(a) + 1) * C + ALPHA.indexOf(b) + 1] = 0.5;
var code = (s) => {
  const o = [];
  for (const c of s) {
    const f = c in FOLD ? FOLD[c] : c, n = f ? ALPHA.indexOf(f) + 1 : 0;
    if (n && n !== o.at(-1)) o.push(n);
  }
  return o;
};
function makeFinder(sounds, sizes) {
  const S = [], W = [], ay = [];
  let prev = 0;
  sounds.forEach((t, i) => {
    t.split(" ").forEach((w, j) => {
      for (const n of code(w)) {
        if (n === prev) continue;
        S.push(n);
        W.push(ay.length);
        prev = n;
      }
      ay.push(i);
    });
  });
  const wordAyah = Int32Array.from(ay), seq = Uint8Array.from(S), at = Int32Array.from(W), N = seq.length, G = C ** 4, head = new Int32Array(G + 1);
  const gram = (s, i) => ((s[i] * C + s[i + 1]) * C + s[i + 2]) * C + s[i + 3];
  for (let i = 0; i + 4 <= N; i++) head[gram(seq, i) + 1]++;
  for (let i = 0; i < G; i++) head[i + 1] += head[i];
  const pos = new Int32Array(N), fill = head.slice();
  for (let i = 0; i + 4 <= N; i++) pos[fill[gram(seq, i)]++] = i;
  const firstWord = new Int32Array(sounds.length + 1).fill(ay.length);
  for (let i = ay.length - 1; i >= 0; i--) firstWord[ay[i]] = i;
  const first = [];
  let k = 0;
  sizes.forEach((n, s) => {
    for (let a = 1; a <= n; a++) first[k++] = [s + 1, a];
  });
  return function find(text, most = 12) {
    const h = code(text), m = h.length;
    if (m < 6) return [];
    const V = new Float32Array((N + m >> 3) + 3);
    for (let i = 0; i + 4 <= m; i++) {
      const g = gram(h, i), a = head[g], b = head[g + 1], n = b - a;
      if (!n) continue;
      const w = Math.log(N / n);
      for (let j = a; j < b; j++) V[pos[j] - i + m >> 3] += w;
    }
    const top = [];
    for (let i = 1; i < V.length - 1; i++) {
      const v = V[i] + Math.max(V[i - 1], V[i + 1]);
      if (v > 0) top.push([v, i]);
    }
    top.sort((x, y) => y[0] - x[0]);
    const used = [], out = /* @__PURE__ */ new Map();
    for (const [, b] of top) {
      if (used.length >= 60) break;
      if (used.some((u) => Math.abs(u - b) < 3)) continue;
      used.push(b);
      const pad = 8 + (m >> 3), lo = Math.max(0, b * 8 - m - pad), hi = Math.min(N, b * 8 + pad + 8), w = hi - lo;
      let D = new Float32Array(w + 1), E = new Float32Array(w + 1), P = new Int32Array(w + 1).map((_, i) => i), Q = new Int32Array(w + 1);
      for (let x = 1; x <= m; x++) {
        E[0] = x * 0.8;
        Q[0] = 0;
        const c = h[x - 1] * C;
        for (let y2 = 1; y2 <= w; y2++) {
          const s = D[y2 - 1] + COST[c + seq[lo + y2 - 1]], d = D[y2] + 0.8, i = E[y2 - 1] + 0.8;
          if (s <= d && s <= i) {
            E[y2] = s;
            Q[y2] = P[y2 - 1];
          } else if (d <= i) {
            E[y2] = d;
            Q[y2] = P[y2];
          } else {
            E[y2] = i;
            Q[y2] = Q[y2 - 1];
          }
        }
        [D, E] = [E, D];
        [P, Q] = [Q, P];
      }
      let y = 1;
      for (let j = 1; j <= w; j++) if (D[j] < D[y]) y = j;
      const sure = 1 - D[y] / m, p = lo + P[y], q = lo + y - 1;
      let a = wordAyah[at[Math.min(p + 6, q)]], z = wordAyah[at[Math.max(q - 6, p)]];
      const whole = (at[p] === firstWord[a] && (p < 3 || at[p - 2] !== at[p]) ? 0.02 : 0) + (at[q] === firstWord[z + 1] - 1 ? 0.02 : 0), id = a + "-" + z;
      if (!(out.get(id)?.sure >= sure)) out.set(id, { rank: sure + whole, s: first[a][0], a: first[a][1], s2: first[z][0], b: first[z][1], sure, from: at[p], to: at[q], at: at[p] - firstWord[a] });
    }
    return [...out.values()].sort((x, y) => Math.round(y.rank * 100) - Math.round(x.rank * 100) || x.from - y.from).slice(0, most);
  };
}

// wfind.mjs
var FOLD2 = { "ɫ": "ل", "ʀ": "ر", "ŋ": "ن", "ɱ": "م", "Q": "ق", "T": "ط", "B": "ب", "J": "ج", "D": "د", "§": "" };
var ALPHA2 = "ءهعحغخقكجشيضلرنمتدطسزصثذظفبوaiuāīū";
var C2 = ALPHA2.length + 1;
var NEAR2 = ["حهخ", "عءغه", "قكغ", "سصزثش", "تطد", "دضذظ", "ذزظ", "نمل", "يiī", "وuū", "aiu", "āaه", "كج", "فب", "ءa", "رل"];
var HALF = { "aā": 0.25, "iī": 0.25, "uū": 0.25 };
var COST2 = new Float32Array(C2 * C2).fill(1);
var ix = (c) => ALPHA2.indexOf(c) + 1;
for (let i = 0; i < C2; i++) COST2[i * C2 + i] = 0;
var put = (a, b, v) => {
  COST2[ix(a) * C2 + ix(b)] = COST2[ix(b) * C2 + ix(a)] = v;
};
for (const g of NEAR2) for (const a of g) for (const b of g) if (a !== b) put(a, b, 0.5);
for (const k in HALF) put(k[0], k[1], HALF[k]);
var LOSE = new Float32Array(C2).fill(0.9);
for (const c of "aiuءه") LOSE[ix(c)] = 0.5;
var code2 = (s) => {
  const o = [];
  for (const c of s) {
    const f = c in FOLD2 ? FOLD2[c] : c, n = f ? ix(f) : 0;
    if (n && n !== o.at(-1)) o.push(n);
  }
  return o;
};
function makeWords(list) {
  const L = list.map(([t, n, f], i) => ({ t, n, i, f: [...new Set(f.split(" "))].map(code2) }));
  const dist = (a, b, cap) => {
    let D = new Float32Array(b.length + 1), E = new Float32Array(b.length + 1);
    for (let y = 1; y <= b.length; y++) D[y] = D[y - 1] + LOSE[b[y - 1]];
    for (let x = 1; x <= a.length; x++) {
      E[0] = D[0] + LOSE[a[x - 1]];
      let m = E[0];
      for (let y = 1; y <= b.length; y++) {
        const v = Math.min(D[y - 1] + COST2[a[x - 1] * C2 + b[y - 1]], D[y] + LOSE[a[x - 1]], E[y - 1] + LOSE[b[y - 1]]);
        E[y] = v;
        if (v < m) m = v;
      }
      [D, E] = [E, D];
      if (m > cap) return 99;
    }
    return D[b.length];
  };
  const near = (h, extra, out) => {
    const cap = h.length * 0.5;
    for (const w of L) {
      let d = 99;
      for (const f of w.f) if (Math.abs(f.length - h.length) < 5) d = Math.min(d, dist(h, f, cap));
      if (d < 99) {
        const sure = 1 - d / h.length, rank = sure + extra + Math.min(0.06, Math.log10(w.n + 1) * 0.02), was = out.get(w.i);
        if (!was || was.rank < rank) out.set(w.i, { t: w.t, n: w.n, sure, rank });
      }
    }
  };
  return (heard, most = 8) => {
    const h = code2(heard), out = /* @__PURE__ */ new Map();
    if (h.length < 2) return [];
    near(h, 0, out);
    if (h.length > 4 && h[0] === ix("و") && h[1] === ix("a")) near(h.slice(2), 0.02, out);
    return [...out.values()].sort((a, b) => b.rank - a.rank).slice(0, most);
  };
}

// ear.mjs
var VOICE = 0.3;
var get = async (f) => {
  const r = await fetch(new URL(f, import.meta.url));
  if (!r.ok) throw Error(f);
  return r;
};
async function makeEar(sizes) {
  const [wasm, model, sounds] = await Promise.all([get("recite.wasm").then((r) => r.arrayBuffer()), get("recite.onnx").then((r) => r.arrayBuffer()), get("recite.json").then((r) => r.json())]);
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.wasmBinary = wasm;
  ort.env.logLevel = "error";
  const s = await ort.InferenceSession.create(new Uint8Array(model), { executionProviders: ["wasm"], graphOptimizationLevel: "all" }), find = makeFinder(sounds, sizes);
  const backend = { name: "wasm", async run(feeds) {
    const f = {};
    for (const k in feeds) {
      const t = feeds[k];
      f[k] = t instanceof ort.Tensor ? t : new ort.Tensor(t.type, t.data, t.dims);
    }
    return s.run(f);
  }, async release() {
    await s.release();
  } };
  const tidy = (t) => t.replace(/(?:وa){3,}و?/g, "").replace(/(?:وa?){2,}$/, "");
  const look = (t) => {
    const h = tidy(t), l = find(h), a = l[0], b = a && l.find((x, i) => i && !(x.s === a.s && x.a <= a.b && x.b >= a.a)), by = a ? a.sure - (b?.sure ?? 0) : 0;
    l.clear = !!a && (a.sure >= 0.8 && by >= 0.06 && h.length >= 20 || a.sure >= 0.7 && by >= 0.15);
    l.sounds = h.length;
    return l;
  };
  let near = null;
  const getWords = async () => near ??= makeWords(await get("recite-words.json").then((r) => r.json()));
  const listener = () => createV6StreamListener(models_v6_default.tiers[0].manifest, backend, { resetOnPauseMs: 400 });
  function follow() {
    const L = listener(), voice = [];
    let heard = "", at = 0, spoke = -1;
    const real = (p) => {
      let n = 0, v = 0;
      for (let i = Math.max(0, p.start * 2 - 2); i <= p.end * 2 + 1 && i < voice.length; i++) {
        v = Math.max(v, voice[i]);
        n++;
      }
      return !n || v > VOICE;
    };
    const take = (list) => {
      for (const c of list) {
        for (let i = 0; i < c.nFrames20ms; i++) {
          const v = c.vadProbs20ms[i * 3 + 1];
          voice.push(v);
          at += 20;
          if (v > 0.5) spoke = at;
        }
        for (const p of c.evidence.phonemes) if (p.p !== "§" && (!"وa".includes(p.p) || real(p))) heard += p.p;
      }
    };
    return { async push(x, rate) {
      take(await L.pushAudio(x, rate));
    }, async end() {
      take(await L.end());
    }, find: () => look(heard), words: () => near(tidy(heard)), get heard() {
      return tidy(heard);
    }, get ms() {
      return at;
    }, get quiet() {
      return spoke < 0 ? 0 : at - spoke;
    }, get spoke() {
      return spoke >= 0;
    } };
  }
  const VIRTUAL = /virtual|\bvad\b|2vad|instashare|vb-?audio|cable (output|input)|voicemeeter|stereo mix|what u hear|loopback|blackhole|soundflower|\bobs\b|\bndi\b|zoomaudio|teams audio|droidcam|wo mic/i, plain = (t) => t.replace(/^(Default|Communications) - /, "");
  function listen(on = () => {
  }, levels = false, wanted = null, word = false) {
    const info = { mic: "", rate: 0, state: "", peak: 0, seconds: 0, sounds: 0 };
    let stopped = false, cancelled = false, wake = () => {
    };
    const stop = () => {
      stopped = true;
      wake();
    }, cancel = () => {
      cancelled = true;
      stop();
    };
    let use = () => {
    };
    const open = (id) => navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: false, noiseSuppression: false, autoGainControl: false, ...id && { deviceId: { exact: id } } } }), nameOf = (s2) => plain(s2.getAudioTracks()[0]?.label ?? "");
    const done = (async () => {
      if (word) await getWords();
      let stream = await open(), mics = [];
      if (wanted !== null) try {
        const seen = /* @__PURE__ */ new Set();
        mics = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === "audioinput" && d.label && !["default", "communications"].includes(d.deviceId)).map((d) => ({ id: d.deviceId, name: plain(d.label), virtual: VIRTUAL.test(d.label) })).filter((d) => !seen.has(d.name) && seen.add(d.name));
        const now = nameOf(stream), better = mics.find((d) => d.name === wanted) ?? (VIRTUAL.test(now) ? mics.find((d) => !d.virtual) : null);
        if (better && better.name !== now) {
          const s2 = await open(better.id).catch(() => null);
          if (s2) {
            stream.getTracks().forEach((t) => t.stop());
            stream = s2;
          }
        }
      } catch {
      }
      const ctx = new AudioContext(), queue = [];
      const track = stream.getAudioTracks()[0];
      info.mic = track?.label ?? "";
      info.muted = !!track?.muted;
      info.rate = ctx.sampleRate;
      try {
        if (cancelled) return null;
        if (ctx.state === "suspended") await Promise.race([ctx.resume(), new Promise((r) => setTimeout(r, 2500))]);
        info.state = ctx.state;
        let src = ctx.createMediaStreamSource(stream);
        const mute = ctx.createGain();
        mute.gain.value = 0;
        mute.connect(ctx.destination);
        const got = (x) => {
          let m = 0;
          for (const v of x) if (v > m) m = v;
          else if (-v > m) m = -v;
          info.peak = Math.max(info.peak, m);
          info.seconds += x.length / ctx.sampleRate;
          if (levels) on({ state: "level", level: m });
          queue.push(x);
          wake();
        };
        let node;
        try {
          await ctx.audioWorklet.addModule(new URL("recite-mic.js", import.meta.url));
          node = new AudioWorkletNode(ctx, "mishkat-mic");
          node.port.onmessage = (e) => got(e.data);
        } catch {
          node = ctx.createScriptProcessor(8192, 1, 1);
          node.onaudioprocess = (e) => got(e.inputBuffer.getChannelData(0).slice());
        }
        src.connect(node);
        node.connect(mute);
        let f = follow(), last = 0, best = [], same = 0, began = performance.now(), change = null;
        info.mics = mics.map((d) => d.name);
        use = (name) => {
          const d = mics.find((x) => x.name === name);
          if (d) {
            change = d;
            wake();
          }
        };
        if (mics.length) on({ state: "mics", mics, now: nameOf(stream) });
        on({ state: "listening" });
        while (!stopped) {
          if (change) {
            const d = change;
            change = null;
            const s2 = await open(d.id).catch(() => null);
            if (s2) {
              src.disconnect();
              stream.getTracks().forEach((t) => t.stop());
              stream = s2;
              src = ctx.createMediaStreamSource(s2);
              src.connect(node);
              queue.length = 0;
              f = follow();
              last = 0;
              best = [];
              same = 0;
              began = performance.now();
              info.mic = nameOf(s2);
              info.peak = info.seconds = 0;
            }
            on({ state: "mics", mics, now: nameOf(stream) });
            continue;
          }
          if (!queue.length) {
            await new Promise((r) => {
              wake = r;
              setTimeout(r, 400);
            });
            if (!queue.length && (performance.now() - began > 45e3 || !info.seconds && performance.now() - began > 6e3)) break;
            continue;
          }
          const n = queue.reduce((a, x) => a + x.length, 0), all = new Float32Array(n);
          let i = 0;
          for (const x of queue.splice(0)) {
            all.set(x, i);
            i += x.length;
          }
          await f.push(all, ctx.sampleRate);
          if (word) {
            if (f.heard.length > last && f.heard.length >= 3) {
              last = f.heard.length;
              best = f.words();
              on({ state: "heard", best });
            }
            if (f.quiet > 1100 && f.heard.length >= 2 || !f.spoke && f.ms > 12e3 || f.ms > 15e3) break;
            continue;
          }
          if (f.heard.length >= last + 4 && f.heard.length >= 10) {
            last = f.heard.length;
            const now = f.find(), a = now[0];
            same = a && best[0]?.s === a.s && best[0]?.a === a.a ? same + 1 : 0;
            best = now;
            on({ state: "heard", best });
            if (now.clear && last >= 24 && same >= 1) break;
          }
          if (f.heard.length >= 8 && f.quiet > (best.clear ? 900 : best[0]?.sure >= 0.8 ? 1500 : 3e3) || (!f.spoke || f.heard.length < 8) && f.ms > 15e3 || f.ms > 3e4) break;
        }
        if (cancelled) return null;
        on({ state: "thinking" });
        for (const x of queue.splice(0)) await f.push(x, ctx.sampleRate);
        await f.end();
        info.sounds = f.heard.length;
        if (word) {
          const l = f.words(), p = f.heard.length >= 11 ? f.find()[0] : null;
          l.phrase = p && p.sure >= 0.66 && p.sure > (l[0]?.sure ?? 0) - 0.05 ? p : null;
          return l;
        }
        return f.heard.length < 6 ? [] : f.find();
      } finally {
        stream.getTracks().forEach((t) => t.stop());
        ctx.close().catch(() => {
        });
      }
    })();
    return { done, stop, cancel, info, use: (name) => use(name) };
  }
  return { listen, follow };
}
export {
  makeEar
};
