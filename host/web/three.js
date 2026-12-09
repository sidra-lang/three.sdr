// Thin WebGPU Browser Host for `three.sdr` (`host/web/three.js`).
//
// Zero 3D math, camera, raycasting, or physics logic in JS — all application logic runs
// in pure Sidra compiled to WasmGC (`--target wasm-gc`).
// Shares a single `GPUDevice` and `GPUBuffer` handle table across `three.sdr` Render/Compute
// passes and `kernel.sdr` WGSL Compute dispatches for true zero-copy GPU interop.

const TEX_FORMATS = ["rgba8unorm", "rgba16float", "r32float", "rgba32float"];
const CULL_MODES = ["none", "back", "front"];
const TOPOLOGIES = ["triangle-list", "line-list"];

function mapBufferUsage(mask) {
  let u = 0;
  if (mask & 1) u |= GPUBufferUsage.VERTEX;
  if (mask & 2) u |= GPUBufferUsage.INDEX;
  if (mask & 4) u |= GPUBufferUsage.UNIFORM;
  if (mask & 8) u |= GPUBufferUsage.STORAGE;
  if (mask & 16) u |= GPUBufferUsage.COPY_DST;
  if (mask & 32) u |= GPUBufferUsage.COPY_SRC;
  return u;
}

function makeBlendState(mode) {
  if (mode === 1) {
    // BlendAlpha
    return {
      color: { srcFactor: "src-alpha", dstFactor: "one-minus-src-alpha", operation: "add" },
      alpha: { srcFactor: "one", dstFactor: "one-minus-src-alpha", operation: "add" },
    };
  }
  if (mode === 2) {
    // BlendPremultiplied
    return {
      color: { srcFactor: "one", dstFactor: "one-minus-src-alpha", operation: "add" },
      alpha: { srcFactor: "one", dstFactor: "one-minus-src-alpha", operation: "add" },
    };
  }
  if (mode === 3) {
    // BlendAdditive
    return {
      color: { srcFactor: "src-alpha", dstFactor: "one", operation: "add" },
      alpha: { srcFactor: "one", dstFactor: "one", operation: "add" },
    };
  }
  return undefined;
}

const STANDARD_VERTEX_LAYOUT = [
  {
    arrayStride: 48,
    attributes: [
      { shaderLocation: 0, offset: 0, format: "float32x3" },  // position
      { shaderLocation: 1, offset: 12, format: "float32x3" }, // normal
      { shaderLocation: 2, offset: 24, format: "float32x2" }, // uv
      { shaderLocation: 3, offset: 32, format: "float32x4" }, // tangent
    ],
  },
];

export class ThreeWebGpuHost {
  constructor(device, context, format, canvas, onUiState = null) {
    this.device = device;
    this.context = context;
    this.format = format;
    this.canvas = canvas;
    this.onUiState = onUiState;
    this.sampleCount = 4;

    this.nextId = 1;
    this.buffers = new Map();
    this.textures = new Map();
    this.samplers = new Map();
    this.renderPipelines = new Map();
    this.computePipelines = new Map();
    this.bindGroups = new Map();

    // Shared `kernel.sdr` WebGPU Compute cache (uses the exact same `this.buffers` handle map!)
    // Per-frame slot ring ensures multiple kernel dispatches inside one CommandEncoder never clobber uniforms!
    this.kernelSigToId = new Map();
    this.kernelSlots = [];
    this.kernelSlotCursor = 0;

    this.msaaTex = null;
    this.depthTex = null;
    this.targetW = 0;
    this.targetH = 0;

    this.encoder = null;
    this.pass = null;
    this.assetInts = null;
    this.assetMeta = null;
    this.assetProxyVerts = null;
    this.assetProxyIdx = null;
    this.assetPoseMeta = null;
    this.assetPoseProxyPos = null;
    this.assetStudioVerts = null;
    this.assetStudioIdx = null;
    this.poseSkinBufId = -1;
    this.poseStockBufId = -1;
    this.pose0SkinPN = null;
    this.pose0StockPN = null;
    this.pose0ProxyPos = null;
    this.assetDims = null;
    this.ensureTargets();
  }

  uploadBufferRaw(typedArray, usage) {
    const byteLen = Math.max(16, Math.ceil(typedArray.byteLength / 4) * 4);
    const buf = this.device.createBuffer({
      size: byteLen,
      usage: usage | GPUBufferUsage.COPY_DST,
    });
    this.device.queue.writeBuffer(buf, 0, typedArray);
    const id = this.allocId();
    this.buffers.set(id, buf);
    return id;
  }

  static async fetchArrayBuffer(url, onProgress = null) {
    const res = await fetch(url);
    if (!res.ok) throw new Error(`Failed to fetch ${url}: HTTP ${res.status}`);
    const total = Number(res.headers.get("content-length") || 0);
    let stream = res.body;
    if (onProgress && stream && total > 0) {
      let loaded = 0;
      const reader = stream.getReader();
      stream = new ReadableStream({
        async pull(ctrl) {
          const { done, value } = await reader.read();
          if (done) { ctrl.close(); return; }
          loaded += value.byteLength;
          onProgress(Math.min(1, loaded / total));
          ctrl.enqueue(value);
        },
      });
    }
    const isGz = url.endsWith(".s3z") || url.endsWith(".gz");
    if (isGz && stream && typeof DecompressionStream !== "undefined") {
      const ds = new DecompressionStream("gzip");
      return new Response(stream.pipeThrough(ds)).arrayBuffer();
    }
    return new Response(stream || await res.arrayBuffer()).arrayBuffer();
  }

  static decodeS3Z1(ab) {
    const dv = new DataView(ab);
    const skinV = dv.getUint32(4, true), skinI = dv.getUint32(8, true);
    const stockV = dv.getUint32(12, true), stockI = dv.getUint32(16, true);
    const studioV = dv.getUint32(20, true), studioI = dv.getUint32(24, true);
    const proxyV = dv.getUint32(28, true), proxyI = dv.getUint32(32, true);
    const poseCount = dv.getUint32(36, true);
    const meta = new Float32Array([dv.getFloat32(52, true), dv.getFloat32(56, true), dv.getFloat32(60, true), 0, 0, 0, 0]);

    let off = 64;
    const decodeQ16 = (n, channels, scale, dst, dstStride, dstOff, addFrom = null, addStride = 0, addOff = 0) => {
      const inv = 1.0 / scale;
      for (let c = 0; c < channels; c++) {
        const src = new Int16Array(ab, off, n);
        off += n * 2;
        let acc = 0;
        if (addFrom) {
          for (let i = 0; i < n; i++) {
            acc = (acc + src[i]) << 16 >> 16;
            dst[i * dstStride + dstOff + c] = addFrom[i * addStride + addOff + c] + acc * inv;
          }
        } else {
          for (let i = 0; i < n; i++) {
            acc = (acc + src[i]) << 16 >> 16;
            dst[i * dstStride + dstOff + c] = acc * inv;
          }
        }
      }
    };
    const decodeU16Idx = (n, signed = false) => {
      const src = new Int16Array(ab, off, n);
      off += n * 2;
      const out = signed ? new Int32Array(n) : new Uint32Array(n);
      let acc = 0;
      for (let i = 0; i < n; i++) {
        acc = (acc + src[i]) & 0xffff;
        out[i] = acc;
      }
      return out;
    };

    const skinVerts = new Float32Array(skinV * 12);
    decodeQ16(skinV, 3, 20000, skinVerts, 12, 0);
    decodeQ16(skinV, 3, 10000, skinVerts, 12, 3);
    decodeQ16(skinV, 2, 16000, skinVerts, 12, 6);
    decodeQ16(skinV, 4, 10000, skinVerts, 12, 8);
    const skinIdx = decodeU16Idx(skinI, false);

    const stockVerts = new Float32Array(stockV * 12);
    decodeQ16(stockV, 3, 20000, stockVerts, 12, 0, skinVerts, 12, 0);
    decodeQ16(stockV, 3, 10000, stockVerts, 12, 3, skinVerts, 12, 3);
    decodeQ16(stockV, 2, 16000, stockVerts, 12, 6);
    decodeQ16(stockV, 4, 10000, stockVerts, 12, 8);
    const stockIdx = decodeU16Idx(stockI, false);
    const stockNbrs = decodeU16Idx(stockV * 4, true);

    const studioVerts = new Float32Array(studioV * 12);
    decodeQ16(studioV, 3, 8000, studioVerts, 12, 0);
    decodeQ16(studioV, 3, 10000, studioVerts, 12, 3);
    decodeQ16(studioV, 2, 6000, studioVerts, 12, 6);
    decodeQ16(studioV, 4, 10000, studioVerts, 12, 8);
    const studioIdx = decodeU16Idx(studioI, false);

    const proxyVerts = new Float32Array(proxyV * 6);
    decodeQ16(proxyV, 3, 20000, proxyVerts, 6, 0);
    decodeQ16(proxyV, 3, 16000, proxyVerts, 6, 3);
    const proxyIdx = decodeU16Idx(proxyI, false);

    const poseMeta = new Float32Array(ab, off, poseCount * 8).slice();
    return {
      skinV, skinI, stockV, stockI, studioV, studioI, proxyV, proxyI, poseCount, meta,
      skinVerts, skinIdx, stockVerts, stockIdx, stockNbrs, studioVerts, studioIdx,
      proxyVerts, proxyIdx, poseMeta,
    };
  }

  installAssetPackFromBuffer(ab) {
    const dv = new DataView(ab);
    const magic = String.fromCharCode(dv.getUint8(0), dv.getUint8(1), dv.getUint8(2), dv.getUint8(3));
    let skinV, skinI, stockV, stockI, studioV, studioI, proxyV, proxyI, poseCount, meta;
    let skinVerts, skinIdx, stockVerts, stockIdx, stockNbrs, studioVerts, studioIdx, proxyVerts, proxyIdx;
    let poseSkinPN = null, poseStockPN = null;

    if (magic === "S3Z1") {
      const dec = ThreeWebGpuHost.decodeS3Z1(ab);
      ({ skinV, skinI, stockV, stockI, studioV, studioI, proxyV, proxyI, poseCount, meta,
         skinVerts, skinIdx, stockVerts, stockIdx, stockNbrs, studioVerts, studioIdx,
         proxyVerts, proxyIdx } = dec);
      this.assetPoseMeta = dec.poseMeta;
      // Extract pose 0 directly from base vertices; poses 1..N-1 stream in right after frame 1!
      const p0Skin = new Float32Array(skinV * 6);
      const p0Stock = new Float32Array(stockV * 6);
      for (let i = 0; i < skinV; i++) {
        const s = i * 12, d = i * 6;
        p0Skin[d] = skinVerts[s]; p0Skin[d + 1] = skinVerts[s + 1]; p0Skin[d + 2] = skinVerts[s + 2];
        p0Skin[d + 3] = skinVerts[s + 3]; p0Skin[d + 4] = skinVerts[s + 4]; p0Skin[d + 5] = skinVerts[s + 5];
      }
      for (let i = 0; i < stockV; i++) {
        const s = i * 12, d = i * 6;
        p0Stock[d] = stockVerts[s]; p0Stock[d + 1] = stockVerts[s + 1]; p0Stock[d + 2] = stockVerts[s + 2];
        p0Stock[d + 3] = stockVerts[s + 3]; p0Stock[d + 4] = stockVerts[s + 4]; p0Stock[d + 5] = stockVerts[s + 5];
      }
      const p0Proxy = new Float32Array(proxyV * 3);
      for (let i = 0; i < proxyV; i++) {
        p0Proxy[i * 3] = proxyVerts[i * 6];
        p0Proxy[i * 3 + 1] = proxyVerts[i * 6 + 1];
        p0Proxy[i * 3 + 2] = proxyVerts[i * 6 + 2];
      }
      this.pose0SkinPN = p0Skin;
      this.pose0StockPN = p0Stock;
      this.pose0ProxyPos = p0Proxy;
      this.assetPoseProxyPos = new Float32Array(poseCount * proxyV * 3);
      for (let pi = 0; pi < poseCount; pi++) this.assetPoseProxyPos.set(p0Proxy, pi * proxyV * 3);

      // Pre-size pose GPU buffers for all `poseCount` poses, filled with Pose 0 until lazy pack arrives
      poseSkinPN = new Float32Array(poseCount * skinV * 6);
      poseStockPN = new Float32Array(poseCount * stockV * 6);
      for (let pi = 0; pi < poseCount; pi++) {
        poseSkinPN.set(p0Skin, pi * skinV * 6);
        poseStockPN.set(p0Stock, pi * stockV * 6);
      }
    } else if (magic === "S3M1" || magic === "S3M2") {
      skinV = dv.getUint32(4, true); skinI = dv.getUint32(8, true);
      stockV = dv.getUint32(12, true); stockI = dv.getUint32(16, true);
      studioV = dv.getUint32(20, true); studioI = dv.getUint32(24, true);
      proxyV = dv.getUint32(28, true); proxyI = dv.getUint32(32, true);
      const isV2 = magic === "S3M2";
      poseCount = isV2 ? dv.getUint32(36, true) : 0;
      meta = new Float32Array(7);
      if (isV2) {
        for (let i = 0; i < 3; i++) meta[i] = dv.getFloat32(52 + i * 4, true);
      } else {
        for (let i = 0; i < 7; i++) meta[i] = dv.getFloat32(36 + i * 4, true);
      }
      let off = 64;
      const takeF32 = (n) => { const a = new Float32Array(ab, off, n); off += n * 4; return a; };
      const takeU32 = (n) => { const a = new Uint32Array(ab, off, n); off += n * 4; return a; };
      const takeI32 = (n) => { const a = new Int32Array(ab, off, n); off += n * 4; return a; };
      skinVerts = takeF32(skinV * 12); skinIdx = takeU32(skinI);
      stockVerts = takeF32(stockV * 12); stockIdx = takeU32(stockI);
      stockNbrs = takeI32(stockV * 4);
      studioVerts = takeF32(studioV * 12); studioIdx = takeU32(studioI);
      proxyVerts = takeF32(proxyV * 6); proxyIdx = takeU32(proxyI);
      if (isV2 && poseCount > 0) {
        this.assetPoseMeta = takeF32(poseCount * 8);
        poseSkinPN = takeF32(poseCount * skinV * 6);
        poseStockPN = takeF32(poseCount * stockV * 6);
        this.assetPoseProxyPos = takeF32(poseCount * proxyV * 3);
      }
    } else {
      throw new Error(`Invalid asset pack magic: ${magic}`);
    }

    const skinVB = this.uploadBufferRaw(skinVerts, GPUBufferUsage.VERTEX | GPUBufferUsage.STORAGE);
    const skinIB = this.uploadBufferRaw(skinIdx, GPUBufferUsage.INDEX);
    const stockVB = this.uploadBufferRaw(stockVerts, GPUBufferUsage.VERTEX | GPUBufferUsage.STORAGE);
    const stockIB = this.uploadBufferRaw(stockIdx, GPUBufferUsage.INDEX);
    const restBuf = this.uploadBufferRaw(stockVerts, GPUBufferUsage.STORAGE);
    const nbrsBuf = this.uploadBufferRaw(stockNbrs, GPUBufferUsage.STORAGE);
    const studioVB = this.uploadBufferRaw(studioVerts, GPUBufferUsage.VERTEX | GPUBufferUsage.STORAGE);
    const studioIB = this.uploadBufferRaw(studioIdx, GPUBufferUsage.INDEX);
    const studioRestBuf = this.uploadBufferRaw(studioVerts, GPUBufferUsage.STORAGE);

    let poseSkinBuf = -1;
    let poseStockBuf = -1;
    if (poseSkinPN && poseStockPN) {
      poseSkinBuf = this.uploadBufferRaw(poseSkinPN, GPUBufferUsage.STORAGE);
      poseStockBuf = this.uploadBufferRaw(poseStockPN, GPUBufferUsage.STORAGE);
    }
    this.poseSkinBufId = poseSkinBuf;
    this.poseStockBufId = poseStockBuf;
    this.assetDims = { skinV, stockV, proxyV, poseCount };

    this.assetInts = new Int32Array([
      skinVB, skinIB, stockVB, stockIB, restBuf, nbrsBuf, studioVB, studioIB,
      skinV, skinI, stockV, stockI, studioV, studioI, proxyV, proxyI,
      poseCount, poseSkinBuf, poseStockBuf, studioRestBuf,
    ]);
    this.assetMeta = meta;
    this.assetProxyVerts = proxyVerts;
    this.assetProxyIdx = proxyIdx;
    this.assetStudioVerts = studioVerts;
    this.assetStudioIdx = studioIdx;
  }

  async loadAssetPack(url, onProgress = null) {
    const ab = await ThreeWebGpuHost.fetchArrayBuffer(url, onProgress);
    this.installAssetPackFromBuffer(ab);
  }

  async loadExtraPoses(url) {
    if (!this.pose0SkinPN || !this.assetDims) return;
    const ab = await ThreeWebGpuHost.fetchArrayBuffer(url);
    const dv = new DataView(ab);
    const magic = String.fromCharCode(dv.getUint8(0), dv.getUint8(1), dv.getUint8(2), dv.getUint8(3));
    if (magic !== "S3P1") throw new Error(`Invalid pose pack magic: ${magic}`);
    const extra = dv.getUint32(4, true);
    const skinV = dv.getUint32(8, true);
    const stockV = dv.getUint32(12, true);
    const proxyV = dv.getUint32(16, true);
    if (extra <= 0) return;

    let off = 32;
    const decodeDelta = (n, channels, scale) => {
      const inv = 1.0 / scale;
      const out = new Float32Array(n * channels);
      for (let c = 0; c < channels; c++) {
        const src = new Int16Array(ab, off, n);
        off += n * 2;
        let acc = 0;
        for (let i = 0; i < n; i++) {
          acc = (acc + src[i]) << 16 >> 16;
          out[i * channels + c] = acc * inv;
        }
      }
      return out;
    };

    const dSkinPos = decodeDelta(extra * skinV, 3, 20000);
    const dSkinNrm = decodeDelta(extra * skinV, 3, 10000);
    const dStockPosExtra = decodeDelta(extra * stockV, 3, 20000);
    const dStockNrmExtra = decodeDelta(extra * stockV, 3, 10000);
    const dProxyPos = decodeDelta(extra * proxyV, 3, 20000);

    const p0Skin = this.pose0SkinPN;
    const p0Stock = this.pose0StockPN;
    const p0Proxy = this.pose0ProxyPos;
    const skinChunk = new Float32Array(extra * skinV * 6);
    const stockChunk = new Float32Array(extra * stockV * 6);

    for (let ep = 0; ep < extra; ep++) {
      for (let i = 0; i < skinV; i++) {
        const idx3 = (ep * skinV + i) * 3;
        const d6 = (ep * skinV + i) * 6;
        const b6 = i * 6;
        skinChunk[d6 + 0] = p0Skin[b6 + 0] + dSkinPos[idx3 + 0];
        skinChunk[d6 + 1] = p0Skin[b6 + 1] + dSkinPos[idx3 + 1];
        skinChunk[d6 + 2] = p0Skin[b6 + 2] + dSkinPos[idx3 + 2];
        skinChunk[d6 + 3] = p0Skin[b6 + 3] + dSkinNrm[idx3 + 0];
        skinChunk[d6 + 4] = p0Skin[b6 + 4] + dSkinNrm[idx3 + 1];
        skinChunk[d6 + 5] = p0Skin[b6 + 5] + dSkinNrm[idx3 + 2];

        stockChunk[d6 + 0] = p0Stock[b6 + 0] + dSkinPos[idx3 + 0] + dStockPosExtra[idx3 + 0];
        stockChunk[d6 + 1] = p0Stock[b6 + 1] + dSkinPos[idx3 + 1] + dStockPosExtra[idx3 + 1];
        stockChunk[d6 + 2] = p0Stock[b6 + 2] + dSkinPos[idx3 + 2] + dStockPosExtra[idx3 + 2];
        stockChunk[d6 + 3] = p0Stock[b6 + 3] + dSkinNrm[idx3 + 0] + dStockNrmExtra[idx3 + 0];
        stockChunk[d6 + 4] = p0Stock[b6 + 4] + dSkinNrm[idx3 + 1] + dStockNrmExtra[idx3 + 1];
        stockChunk[d6 + 5] = p0Stock[b6 + 5] + dSkinNrm[idx3 + 2] + dStockNrmExtra[idx3 + 2];
      }
      for (let i = 0; i < proxyV; i++) {
        const s3 = (ep * proxyV + i) * 3;
        const d3 = ((ep + 1) * proxyV + i) * 3;
        this.assetPoseProxyPos[d3 + 0] = p0Proxy[i * 3 + 0] + dProxyPos[s3 + 0];
        this.assetPoseProxyPos[d3 + 1] = p0Proxy[i * 3 + 1] + dProxyPos[s3 + 1];
        this.assetPoseProxyPos[d3 + 2] = p0Proxy[i * 3 + 2] + dProxyPos[s3 + 2];
      }
    }

    const skinBuf = this.buffers.get(this.poseSkinBufId);
    const stockBuf = this.buffers.get(this.poseStockBufId);
    if (skinBuf) this.device.queue.writeBuffer(skinBuf, skinV * 6 * 4, skinChunk);
    if (stockBuf) this.device.queue.writeBuffer(stockBuf, stockV * 6 * 4, stockChunk);
  }

  ensureTargets() {
    const w = Math.max(1, this.canvas.width | 0);
    const h = Math.max(1, this.canvas.height | 0);
    if (w === this.targetW && h === this.targetH && this.msaaTex && this.depthTex) return;
    if (this.msaaTex) this.msaaTex.destroy();
    if (this.depthTex) this.depthTex.destroy();
    this.targetW = w;
    this.targetH = h;
    this.msaaTex = this.device.createTexture({
      size: [w, h],
      sampleCount: this.sampleCount,
      format: this.format,
      usage: GPUTextureUsage.RENDER_ATTACHMENT,
    });
    this.depthTex = this.device.createTexture({
      size: [w, h],
      sampleCount: this.sampleCount,
      format: "depth24plus",
      usage: GPUTextureUsage.RENDER_ATTACHMENT,
    });
  }

  allocId() {
    return this.nextId++;
  }

  makeEnvImports() {
    const self = this;
    return {
      three_host_create_buffer(byteSize, usage) {
        const sz = Math.max(16, Math.ceil((byteSize | 0) / 4) * 4);
        const buf = self.device.createBuffer({ size: sz, usage: mapBufferUsage(usage | 0) });
        const id = self.allocId();
        self.buffers.set(id, buf);
        return id;
      },

      three_host_write_buffer_f32(id, byteOffset, arr, count) {
        const buf = self.buffers.get(id | 0);
        if (!buf) return;
        const n = Math.min(count | 0, arr.length);
        const view = arr instanceof Float32Array ? arr.subarray(0, n) : new Float32Array(arr.slice(0, n));
        self.device.queue.writeBuffer(buf, byteOffset | 0, view);
      },

      three_host_write_buffer_i32(id, byteOffset, arr, count) {
        const buf = self.buffers.get(id | 0);
        if (!buf) return;
        const n = Math.min(count | 0, arr.length);
        const view = arr instanceof Int32Array ? arr.subarray(0, n) : new Int32Array(arr.slice(0, n));
        self.device.queue.writeBuffer(buf, byteOffset | 0, view);
      },

      three_host_create_texture_2d(width, height, fmtCode, flags) {
        const w = Math.max(1, width | 0);
        const h = Math.max(1, height | 0);
        const fmt = TEX_FORMATS[fmtCode | 0] || "rgba8unorm";
        const f = flags | 0;
        const isStorage = (f & 1) !== 0;
        const mipmapped = (f & 2) !== 0;
        const mipLevelCount = mipmapped ? (Math.floor(Math.log2(Math.max(w, h))) + 1) : 1;
        let usage = GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT;
        if (isStorage) usage |= GPUTextureUsage.STORAGE_BINDING;
        const tex = self.device.createTexture({
          size: [w, h],
          mipLevelCount,
          format: fmt,
          usage,
        });
        const id = self.allocId();
        self.textures.set(id, { tex, view: tex.createView(), width: w, height: h, mipLevelCount });
        return id;
      },

      three_host_write_texture_rgba8(id, width, height, pixelsI32) {
        const entry = self.textures.get(id | 0);
        if (!entry) return;
        const w0 = Math.max(1, width | 0);
        const h0 = Math.max(1, height | 0);
        const srcI32 = pixelsI32 instanceof Int32Array ? pixelsI32 : new Int32Array(pixelsI32);
        let curW = w0;
        let curH = h0;
        let cur = new Uint8Array(srcI32.buffer, srcI32.byteOffset, w0 * h0 * 4);
        for (let level = 0; level < entry.mipLevelCount; level++) {
          self.device.queue.writeTexture(
            { texture: entry.tex, mipLevel: level },
            cur,
            { bytesPerRow: curW * 4, rowsPerImage: curH },
            [curW, curH]
          );
          if (level + 1 >= entry.mipLevelCount) break;
          const nw = Math.max(1, curW >> 1);
          const nh = Math.max(1, curH >> 1);
          const next = new Uint8Array(nw * nh * 4);
          for (let y = 0; y < nh; y++) {
            const sy0 = (y * 2) % curH;
            const sy1 = (sy0 + 1) % curH;
            for (let x = 0; x < nw; x++) {
              const sx0 = (x * 2) % curW;
              const sx1 = (sx0 + 1) % curW;
              const i00 = (sy0 * curW + sx0) * 4;
              const i10 = (sy0 * curW + sx1) * 4;
              const i01 = (sy1 * curW + sx0) * 4;
              const i11 = (sy1 * curW + sx1) * 4;
              const d = (y * nw + x) * 4;
              next[d + 0] = (cur[i00 + 0] + cur[i10 + 0] + cur[i01 + 0] + cur[i11 + 0] + 2) >> 2;
              next[d + 1] = (cur[i00 + 1] + cur[i10 + 1] + cur[i01 + 1] + cur[i11 + 1] + 2) >> 2;
              next[d + 2] = (cur[i00 + 2] + cur[i10 + 2] + cur[i01 + 2] + cur[i11 + 2] + 2) >> 2;
              next[d + 3] = (cur[i00 + 3] + cur[i10 + 3] + cur[i01 + 3] + cur[i11 + 3] + 2) >> 2;
            }
          }
          cur = next;
          curW = nw;
          curH = nh;
        }
      },

      three_host_create_sampler(linearOrAniso, repeat) {
        const mode = repeat ? "repeat" : "clamp-to-edge";
        const lv = linearOrAniso | 0;
        const filter = lv > 0 ? "linear" : "nearest";
        const maxAnisotropy = lv > 1 ? Math.min(16, lv) : 1;
        const smp = self.device.createSampler({
          magFilter: filter,
          minFilter: filter,
          mipmapFilter: filter,
          addressModeU: mode,
          addressModeV: mode,
          maxAnisotropy,
        });
        const id = self.allocId();
        self.samplers.set(id, smp);
        return id;
      },

      three_host_create_render_pipeline(
        label, wgsl, vsEntry, fsEntry,
        blendMode, cullMode, depthTest, depthWrite, topology, vertexLayoutKind
      ) {
        const mod = self.device.createShaderModule({ label, code: wgsl });
        mod.getCompilationInfo?.().then((info) => {
          for (const m of info.messages) {
            if (m.type === "error") console.error(`[three.wgsl:${label}] line ${m.lineNum}: ${m.message}`);
          }
        });
        const pipe = self.device.createRenderPipeline({
          label,
          layout: "auto",
          vertex: {
            module: mod,
            entryPoint: vsEntry || "vs_main",
            buffers: vertexLayoutKind === 1 ? [] : STANDARD_VERTEX_LAYOUT,
          },
          fragment: {
            module: mod,
            entryPoint: fsEntry || "fs_main",
            targets: [{ format: self.format, blend: makeBlendState(blendMode | 0) }],
          },
          primitive: {
            topology: TOPOLOGIES[topology | 0] || "triangle-list",
            cullMode: CULL_MODES[cullMode | 0] || "none",
          },
          depthStencil: {
            format: "depth24plus",
            depthWriteEnabled: Boolean(depthWrite),
            depthCompare: depthTest ? "less-equal" : "always",
          },
          multisample: { count: self.sampleCount },
        });
        const id = self.allocId();
        self.renderPipelines.set(id, pipe);
        return id;
      },

      three_host_create_compute_pipeline(label, wgsl, entry) {
        const mod = self.device.createShaderModule({ label, code: wgsl });
        mod.getCompilationInfo?.().then((info) => {
          for (const m of info.messages) {
            if (m.type === "error") console.error(`[three.compute:${label}] line ${m.lineNum}: ${m.message}`);
          }
        });
        const pipe = self.device.createComputePipeline({
          label,
          layout: "auto",
          compute: { module: mod, entryPoint: entry || "cs_main" },
        });
        const id = self.allocId();
        self.computePipelines.set(id, pipe);
        return id;
      },

      three_host_create_bind_group(isCompute, pipeId, groupIdx, packed, count) {
        const pipe = isCompute
          ? self.computePipelines.get(pipeId | 0)
          : self.renderPipelines.get(pipeId | 0);
        if (!pipe) throw new Error(`[three.js] unknown pipeline ${pipeId}`);
        const entries = [];
        for (let i = 0; i < (count | 0); i++) {
          const binding = packed[i * 3] | 0;
          const kind = packed[i * 3 + 1] | 0;
          const handle = packed[i * 3 + 2] | 0;
          if (kind === 0) {
            entries.push({ binding, resource: { buffer: self.buffers.get(handle) } });
          } else if (kind === 1) {
            entries.push({ binding, resource: self.textures.get(handle).view });
          } else if (kind === 2) {
            entries.push({ binding, resource: self.samplers.get(handle) });
          }
        }
        const bg = self.device.createBindGroup({
          layout: pipe.getBindGroupLayout(groupIdx | 0),
          entries,
        });
        const id = self.allocId();
        self.bindGroups.set(id, bg);
        return id;
      },

      three_host_begin_frame() {
        self.ensureTargets();
        self.kernelSlotCursor = 0;
        self.encoder = self.device.createCommandEncoder();
        self.pass = null;
      },

      three_host_compute_dispatch(pipeId, bgId, wgX, wgY, wgZ) {
        if (!self.encoder) return;
        const pipe = self.computePipelines.get(pipeId | 0);
        const bg = self.bindGroups.get(bgId | 0);
        if (!pipe || !bg) return;
        const cp = self.encoder.beginComputePass();
        cp.setPipeline(pipe);
        cp.setBindGroup(0, bg);
        cp.dispatchWorkgroups(Math.max(1, wgX | 0), Math.max(1, wgY | 0), Math.max(1, wgZ | 0));
        cp.end();
      },

      three_host_kernel_compile(sig, entry, wgsl) {
        const cached = self.kernelSigToId.get(sig);
        if (cached !== undefined) return cached;
        const mod = self.device.createShaderModule({ label: `kernel:${sig.slice(0, 8)}`, code: wgsl });
        mod.getCompilationInfo?.().then((info) => {
          for (const m of info.messages) {
            if (m.type === "error") console.error(`[kernel.wgsl] line ${m.lineNum}: ${m.message}`);
          }
        });
        const pipe = self.device.createComputePipeline({
          layout: "auto",
          compute: { module: mod, entryPoint: entry || "k_main" },
        });
        const id = self.allocId();
        self.computePipelines.set(id, pipe);
        self.kernelSigToId.set(sig, id);
        return id;
      },

      three_host_kernel_dispatch(pipeId, bufIds, scalarBits, gridX, gridY, blockSize, wgX) {
        if (!self.encoder) return;
        const pipe = self.computePipelines.get(pipeId | 0);
        if (!pipe) return;
        const slotIdx = self.kernelSlotCursor++;
        let slot = self.kernelSlots[slotIdx];
        const scLen = Math.max(1, scalarBits.length);
        const scBytes = scLen * 4;
        if (!slot) {
          const cap = Math.max(256, scBytes);
          slot = {
            dimsBuf: self.device.createBuffer({
              size: 16,
              usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
            }),
            scBuf: self.device.createBuffer({
              size: cap,
              usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
            }),
            scCap: cap,
            bgCache: new Map(),
          };
          self.kernelSlots[slotIdx] = slot;
        } else if (scBytes > slot.scCap) {
          slot.scBuf.destroy();
          slot.scCap = Math.max(scBytes, slot.scCap * 2);
          slot.scBuf = self.device.createBuffer({
            size: slot.scCap,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
          });
          slot.bgCache.clear();
        }
        const dimsData = new Uint32Array([gridX >>> 0, blockSize >>> 0, gridY >>> 0, 0]);
        self.device.queue.writeBuffer(slot.dimsBuf, 0, dimsData);
        const scArr = scalarBits instanceof Int32Array ? scalarBits : new Int32Array(scalarBits);
        self.device.queue.writeBuffer(slot.scBuf, 0, scArr);

        let bgKey = `${pipeId | 0}:`;
        for (let i = 0; i < bufIds.length; i++) bgKey += `${bufIds[i] | 0},`;
        let bg = slot.bgCache.get(bgKey);
        if (!bg) {
          const entries = [
            { binding: 0, resource: { buffer: slot.dimsBuf } },
            { binding: 1, resource: { buffer: slot.scBuf } },
          ];
          for (let i = 0; i < bufIds.length; i++) {
            const bid = bufIds[i] | 0;
            if (bid < 0) continue;
            const gb = self.buffers.get(bid);
            if (gb) entries.push({ binding: i + 2, resource: { buffer: gb } });
          }
          bg = self.device.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries });
          slot.bgCache.set(bgKey, bg);
        }
        const cp = self.encoder.beginComputePass();
        cp.setPipeline(pipe);
        cp.setBindGroup(0, bg);
        cp.dispatchWorkgroups(Math.max(1, wgX | 0), Math.max(1, gridY | 0), 1);
        cp.end();
      },

      three_host_begin_render_pass(clearColor, r, g, b, a, clearDepth) {
        if (!self.encoder) return;
        const swapView = self.context.getCurrentTexture().createView();
        self.pass = self.encoder.beginRenderPass({
          colorAttachments: [
            {
              view: self.msaaTex.createView(),
              resolveTarget: swapView,
              clearValue: { r, g, b, a },
              loadOp: clearColor ? "clear" : "load",
              storeOp: "discard",
            },
          ],
          depthStencilAttachment: {
            view: self.depthTex.createView(),
            depthClearValue: 1.0,
            depthLoadOp: clearDepth ? "clear" : "load",
            depthStoreOp: "store",
          },
        });
      },

      three_host_set_pipeline(pipeId) {
        const pipe = self.renderPipelines.get(pipeId | 0);
        if (self.pass && pipe) self.pass.setPipeline(pipe);
      },

      three_host_set_bind_group(groupIdx, bgId) {
        const bg = self.bindGroups.get(bgId | 0);
        if (self.pass && bg) self.pass.setBindGroup(groupIdx | 0, bg);
      },

      three_host_set_vertex_buffer(slot, bufId) {
        const buf = self.buffers.get(bufId | 0);
        if (self.pass && buf) self.pass.setVertexBuffer(slot | 0, buf);
      },

      three_host_set_index_buffer(bufId) {
        const buf = self.buffers.get(bufId | 0);
        if (self.pass && buf) self.pass.setIndexBuffer(buf, "uint32");
      },

      three_host_draw_indexed(indexCount, instanceCount) {
        if (self.pass) self.pass.drawIndexed(indexCount | 0, Math.max(1, instanceCount | 0));
      },

      three_host_draw(vertexCount, instanceCount) {
        if (self.pass) self.pass.draw(vertexCount | 0, Math.max(1, instanceCount | 0));
      },

      three_host_end_render_pass() {
        if (self.pass) {
          self.pass.end();
          self.pass = null;
        }
      },

      three_host_submit_frame() {
        if (self.encoder) {
          self.device.queue.submit([self.encoder.finish()]);
          self.encoder = null;
        }
      },

      three_host_set_ui_state(json) {
        if (self.onUiState) self.onUiState(json);
      },

      three_host_asset_int(slot) {
        if (!self.assetInts) return -1;
        const idx = slot | 0;
        return idx >= 0 && idx < self.assetInts.length ? self.assetInts[idx] : -1;
      },

      three_host_asset_f32(section, index) {
        const s = section | 0;
        const i = index | 0;
        if (s === 0 && self.assetMeta && i >= 0 && i < self.assetMeta.length) return self.assetMeta[i];
        if (s === 1 && self.assetProxyVerts && i >= 0 && i < self.assetProxyVerts.length) return self.assetProxyVerts[i];
        if (s === 2 && self.assetPoseMeta && i >= 0 && i < self.assetPoseMeta.length) return self.assetPoseMeta[i];
        if (s === 3 && self.assetPoseProxyPos && i >= 0 && i < self.assetPoseProxyPos.length) return self.assetPoseProxyPos[i];
        if (s === 4 && self.assetStudioVerts && i >= 0 && i < self.assetStudioVerts.length) return self.assetStudioVerts[i];
        return 0.0;
      },

      three_host_asset_i32(section, index) {
        const s = section | 0;
        const i = index | 0;
        if (s === 0 && self.assetProxyIdx && i >= 0 && i < self.assetProxyIdx.length) return self.assetProxyIdx[i] | 0;
        if (s === 1 && self.assetStudioIdx && i >= 0 && i < self.assetStudioIdx.length) return self.assetStudioIdx[i] | 0;
        return 0;
      },
    };
  }
}

/**
 * Mount a compiled Sidra `three.sdr` WasmGC module onto a `<canvas>` using WebGPU.
 * @param {{ canvas: HTMLCanvasElement, wasmModuleUrl: string, onUiState?: (s: string) => void }} opts
 */
export async function mountThreeWebGpu({
  canvas,
  wasmModuleUrl,
  assetPackUrl = null,
  extraPosesUrl = null,
  onUiState = null,
  onProgress = null,
}) {
  if (!navigator.gpu) {
    throw new Error("WebGPU is not available in this browser. Please use Chrome/Edge/Safari/Firefox with WebGPU enabled.");
  }
  onProgress?.(0.05);

  // Parallel startup: acquire WebGPU device, fetch+decompress base asset pack, and load WasmGC glue simultaneously!
  const gpuPromise = (async () => {
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
    if (!adapter) throw new Error("Failed to acquire a WebGPU adapter.");
    return adapter.requestDevice();
  })();
  const assetPromise = assetPackUrl
    ? ThreeWebGpuHost.fetchArrayBuffer(assetPackUrl, (p) => onProgress?.(0.08 + p * 0.78))
    : Promise.resolve(null);
  const gluePromise = import(wasmModuleUrl);

  const [device, assetAb, glue] = await Promise.all([gpuPromise, assetPromise, gluePromise]);
  onProgress?.(0.90);

  const context = canvas.getContext("webgpu");
  const format = navigator.gpu.getPreferredCanvasFormat();
  context.configure({ device, format, alphaMode: "premultiplied" });

  const host = new ThreeWebGpuHost(device, context, format, canvas, onUiState);
  if (assetAb) {
    host.installAssetPackFromBuffer(assetAb);
  }
  const inst = await glue.instantiate(undefined, { env: host.makeEnvImports() });
  onProgress?.(0.98);
  // Prefer companion `.mjs` wrappers (they marshal JS Strings & TypedArrays for WasmGC!)
  const api = {
    three_init: glue.three_init || inst.exports.three_init,
    three_resize: glue.three_resize || inst.exports.three_resize,
    three_step: glue.three_step || inst.exports.three_step,
    three_pointer_down: glue.three_pointer_down || inst.exports.three_pointer_down,
    three_pointer_move: glue.three_pointer_move || inst.exports.three_pointer_move,
    three_pointer_up: glue.three_pointer_up || inst.exports.three_pointer_up,
    three_wheel: glue.three_wheel || inst.exports.three_wheel,
    three_key_down: glue.three_key_down || inst.exports.three_key_down,
    three_action: glue.three_action || inst.exports.three_action,
  };

  const resize = () => {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const rect = canvas.getBoundingClientRect();
    const cssW = Math.max(1, rect.width || window.innerWidth);
    const cssH = Math.max(1, rect.height || window.innerHeight);
    canvas.width = Math.round(cssW * dpr);
    canvas.height = Math.round(cssH * dpr);
    host.ensureTargets();
    api.three_resize?.(cssW, cssH);
  };

  const rect0 = canvas.getBoundingClientRect();
  const dpr0 = Math.min(window.devicePixelRatio || 1, 2);
  const initW = Math.max(1, rect0.width || window.innerWidth);
  const initH = Math.max(1, rect0.height || window.innerHeight);
  canvas.width = Math.round(initW * dpr0);
  canvas.height = Math.round(initH * dpr0);
  host.ensureTargets();
  api.three_init(initW, initH);

  window.addEventListener("resize", resize);
  canvas.style.touchAction = "none";
  canvas.addEventListener("contextmenu", (e) => e.preventDefault());
  // Prevent Safari iOS pinch-zoom / page bounce on the 3D viewport
  canvas.addEventListener("touchstart", (e) => e.preventDefault(), { passive: false });
  canvas.addEventListener("touchmove", (e) => e.preventDefault(), { passive: false });

  const localPos = (e) => {
    const r = canvas.getBoundingClientRect();
    return [e.clientX - r.left, e.clientY - r.top];
  };

  // Multi-touch aware thin pointer router:
  // - 1 finger / mouse: direct down/move/up (pull stocking or orbit background)
  // - 2 fingers: smoothly release any single-finger pull, then pinch-to-zoom + 2-finger orbit
  const activePointers = new Map();
  let primaryPointerId = null;
  let twoFingerMode = false;
  let lastPinchDist = 0;
  let lastMidX = 0;
  let lastMidY = 0;

  const twoFingerMetrics = () => {
    const pts = Array.from(activePointers.values());
    const a = pts[0], b = pts[1];
    const dx = b.x - a.x, dy = b.y - a.y;
    return {
      dist: Math.hypot(dx, dy),
      mx: (a.x + b.x) * 0.5,
      my: (a.y + b.y) * 0.5,
    };
  };

  canvas.addEventListener("pointerdown", (e) => {
    try { canvas.setPointerCapture(e.pointerId); } catch (_) {}
    const [x, y] = localPos(e);
    activePointers.set(e.pointerId, { x, y, button: e.button | 0 });

    if (activePointers.size === 1) {
      primaryPointerId = e.pointerId;
      twoFingerMode = false;
      api.three_pointer_down?.(x, y, e.button | 0);
    } else if (activePointers.size === 2) {
      // Cancel single-finger pull before entering 2-finger pinch/orbit gesture
      if (primaryPointerId !== null) {
        api.three_pointer_up?.(x, y, 0);
        primaryPointerId = null;
      }
      twoFingerMode = true;
      const m = twoFingerMetrics();
      lastPinchDist = m.dist;
      lastMidX = m.mx;
      lastMidY = m.my;
      // Start right-button orbit anchor at midpoint
      api.three_pointer_down?.(m.mx, m.my, 2);
    }
  });

  canvas.addEventListener("pointermove", (e) => {
    const [x, y] = localPos(e);
    if (activePointers.has(e.pointerId)) {
      activePointers.get(e.pointerId).x = x;
      activePointers.get(e.pointerId).y = y;
    }
    if (twoFingerMode && activePointers.size >= 2) {
      const m = twoFingerMetrics();
      const dd = m.dist - lastPinchDist;
      lastPinchDist = m.dist;
      if (Math.abs(dd) > 0.3) {
        // Pinch out -> zoom in (negative wheel delta)
        api.three_wheel?.(-dd * 3.2);
      }
      api.three_pointer_move?.(m.mx, m.my, 2);
      lastMidX = m.mx;
      lastMidY = m.my;
    } else if (!twoFingerMode && (e.pointerId === primaryPointerId || activePointers.size === 0)) {
      api.three_pointer_move?.(x, y, e.buttons | 0);
    }
  });

  const endPointer = (e) => {
    const [x, y] = localPos(e);
    const wasTracked = activePointers.delete(e.pointerId);
    if (!wasTracked) return;
    if (twoFingerMode) {
      if (activePointers.size < 2) {
        api.three_pointer_up?.(lastMidX, lastMidY, 2);
        twoFingerMode = false;
        primaryPointerId = null;
      }
    } else if (e.pointerId === primaryPointerId) {
      api.three_pointer_up?.(x, y, e.button | 0);
      primaryPointerId = null;
    }
  };
  canvas.addEventListener("pointerup", endPointer);
  canvas.addEventListener("pointercancel", endPointer);

  canvas.addEventListener("wheel", (e) => {
    e.preventDefault();
    api.three_wheel?.(e.deltaY);
  }, { passive: false });
  window.addEventListener("keydown", (e) => {
    api.three_key_down?.(e.key);
  });

  let lastTs = performance.now();
  let rafId = 0;
  let firstFrameDone = false;
  const tick = (ts) => {
    const dt = Math.min(0.05, Math.max(0.001, (ts - lastTs) / 1000));
    lastTs = ts;
    api.three_step?.(dt);
    if (!firstFrameDone) {
      firstFrameDone = true;
      onProgress?.(1.0);
    }
    rafId = requestAnimationFrame(tick);
  };
  // Render frame 0 synchronously so first pixels appear immediately without waiting for next rAF
  api.three_step?.(0.016);
  firstFrameDone = true;
  onProgress?.(1.0);
  rafId = requestAnimationFrame(tick);

  // Lazy-load poses 1..N-1 right after first frame renders (zero blocking on first paint!)
  let posesLoaded = !extraPosesUrl;
  let pendingPoseAction = null;
  if (extraPosesUrl) {
    host.loadExtraPoses(extraPosesUrl).then(() => {
      posesLoaded = true;
      api.three_action?.("poses_ready");
      if (pendingPoseAction) {
        const act = pendingPoseAction;
        pendingPoseAction = null;
        api.three_action?.(act);
      }
    }).catch((err) => console.error("[three.js] lazy pose pack failed:", err));
  }

  return {
    host,
    exports: api,
    action(name) {
      if (!posesLoaded && (name === "pose1" || name === "pose2" || name === "pose3")) {
        pendingPoseAction = name;
        return;
      }
      api.three_action?.(name);
    },
    destroy() {
      cancelAnimationFrame(rafId);
      window.removeEventListener("resize", resize);
    },
  };
}
