// Minimal WebGPU + DOM Bridge for `three.sdr` (`host/web/three.js`).
//
// Strictly unavoidable browser API glue only: WebGPU resource/command calls + raw DOM event
// forwarding. All 3D math, mipmap filtering, multi-touch gesture routing, camera, raycasting,
// and physics run in pure Sidra compiled to WasmGC (`--target wasm-gc`).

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
  if (mode === 1) return {
    color: { srcFactor: "src-alpha", dstFactor: "one-minus-src-alpha", operation: "add" },
    alpha: { srcFactor: "one", dstFactor: "one-minus-src-alpha", operation: "add" },
  };
  if (mode === 2) return {
    color: { srcFactor: "one", dstFactor: "one-minus-src-alpha", operation: "add" },
    alpha: { srcFactor: "one", dstFactor: "one-minus-src-alpha", operation: "add" },
  };
  if (mode === 3) return {
    color: { srcFactor: "src-alpha", dstFactor: "one", operation: "add" },
    alpha: { srcFactor: "one", dstFactor: "one", operation: "add" },
  };
  return undefined;
}

const STANDARD_VERTEX_LAYOUT = [{
  arrayStride: 48,
  attributes: [
    { shaderLocation: 0, offset: 0, format: "float32x3" },
    { shaderLocation: 1, offset: 12, format: "float32x3" },
    { shaderLocation: 2, offset: 24, format: "float32x2" },
    { shaderLocation: 3, offset: 32, format: "float32x4" },
  ],
}];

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
    this.readbacks = new Map();
    this.pendingReadbacks = [];

    // Shared `kernel.sdr` compute pipeline & per-frame uniform slot ring.
    this.kernelSigToId = new Map();
    this.kernelSlots = [];
    this.kernelSlotCursor = 0;

    this.msaaTex = null;
    this.depthTex = null;
    this.targetW = 0;
    this.targetH = 0;
    this.encoder = null;
    this.pass = null;
    this.ensureTargets();
  }

  ensureTargets() {
    const w = Math.max(1, this.canvas.width | 0);
    const h = Math.max(1, this.canvas.height | 0);
    if (w === this.targetW && h === this.targetH && this.msaaTex && this.depthTex) return;
    this.msaaTex?.destroy();
    this.depthTex?.destroy();
    this.targetW = w;
    this.targetH = h;
    this.msaaTex = this.device.createTexture({
      size: [w, h], sampleCount: this.sampleCount, format: this.format,
      usage: GPUTextureUsage.RENDER_ATTACHMENT,
    });
    this.depthTex = this.device.createTexture({
      size: [w, h], sampleCount: this.sampleCount, format: "depth24plus",
      usage: GPUTextureUsage.RENDER_ATTACHMENT,
    });
  }

  allocId() { return this.nextId++; }

  makeEnvImports() {
    const self = this;
    return {
      three_host_create_buffer(byteSize, usage) {
        const sz = Math.max(16, Math.ceil((byteSize | 0) / 4) * 4);
        const id = self.allocId();
        self.buffers.set(id, self.device.createBuffer({ size: sz, usage: mapBufferUsage(usage | 0) }));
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

      three_host_copy_buffer(srcId, srcOff, dstId, dstOff, byteSize) {
        const src = self.buffers.get(srcId | 0);
        const dst = self.buffers.get(dstId | 0);
        const sz = byteSize | 0;
        if (self.encoder && !self.pass && src && dst && sz > 0) {
          self.encoder.copyBufferToBuffer(src, srcOff | 0, dst, dstOff | 0, sz);
        }
      },

      three_host_destroy_buffer(id) {
        const bid = id | 0;
        const buf = self.buffers.get(bid);
        if (buf) { buf.destroy(); self.buffers.delete(bid); }
        const slot = self.readbacks.get(bid);
        if (slot) {
          slot.state = "destroyed";
          slot.staging.destroy();
          self.readbacks.delete(bid);
        }
        for (const ks of self.kernelSlots) ks?.bgCache?.clear();
      },

      three_host_readback_poll_f32(id, byteOffset, count, requestNow) {
        const bid = id | 0;
        const off = byteOffset | 0;
        const n = count | 0;
        const src = self.buffers.get(bid);
        if (!src || n <= 0) return 0;
        const bytes = n * 4;
        let slot = self.readbacks.get(bid);
        if (!slot || slot.bytes !== bytes) {
          if (slot) { slot.state = "destroyed"; slot.staging.destroy(); }
          slot = {
            bytes,
            count: n,
            state: "idle",
            staging: self.device.createBuffer({
              size: Math.max(16, bytes),
              usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
            }),
            cpu: null,
          };
          self.readbacks.set(bid, slot);
        }
        let readyCount = 0;
        if (slot.state === "ready" && slot.cpu) {
          readyCount = slot.count;
          slot.state = "idle";
        }
        if (requestNow && slot.state === "idle" && self.encoder && !self.pass) {
          self.encoder.copyBufferToBuffer(src, off, slot.staging, 0, bytes);
          slot.state = "queued";
          self.pendingReadbacks.push(slot);
        }
        return readyCount;
      },

      three_host_readback_elem_f32(id, idx) {
        const slot = self.readbacks.get(id | 0);
        const i = idx | 0;
        return slot && slot.cpu && i >= 0 && i < slot.cpu.length ? slot.cpu[i] : 0;
      },

      three_host_create_texture_2d(width, height, fmtCode, mipLevels, isStorage) {
        const w = Math.max(1, width | 0);
        const h = Math.max(1, height | 0);
        const fmt = TEX_FORMATS[fmtCode | 0] || "rgba8unorm";
        let usage = GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT;
        if (isStorage) usage |= GPUTextureUsage.STORAGE_BINDING;
        const tex = self.device.createTexture({
          size: [w, h], mipLevelCount: Math.max(1, mipLevels | 0), format: fmt, usage,
        });
        const id = self.allocId();
        self.textures.set(id, { tex, view: tex.createView() });
        return id;
      },

      three_host_write_texture_rgba8(id, mipLevel, width, height, pixelsI32) {
        const entry = self.textures.get(id | 0);
        if (!entry) return;
        const w = Math.max(1, width | 0);
        const h = Math.max(1, height | 0);
        const src = pixelsI32 instanceof Int32Array ? pixelsI32 : new Int32Array(pixelsI32);
        const bytes = new Uint8Array(src.buffer, src.byteOffset, w * h * 4);
        self.device.queue.writeTexture(
          { texture: entry.tex, mipLevel: mipLevel | 0 },
          bytes,
          { bytesPerRow: w * 4, rowsPerImage: h },
          [w, h]
        );
      },

      three_host_create_sampler(linearOrAniso, repeat) {
        const mode = repeat ? "repeat" : "clamp-to-edge";
        const lv = linearOrAniso | 0;
        const filter = lv > 0 ? "linear" : "nearest";
        const id = self.allocId();
        self.samplers.set(id, self.device.createSampler({
          magFilter: filter, minFilter: filter, mipmapFilter: filter,
          addressModeU: mode, addressModeV: mode,
          maxAnisotropy: lv > 1 ? Math.min(16, lv) : 1,
        }));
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
        const id = self.allocId();
        self.renderPipelines.set(id, self.device.createRenderPipeline({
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
        }));
        return id;
      },

      three_host_create_compute_pipeline(label, wgsl, entry) {
        const mod = self.device.createShaderModule({ label, code: wgsl });
        mod.getCompilationInfo?.().then((info) => {
          for (const m of info.messages) {
            if (m.type === "error") console.error(`[three.compute:${label}] line ${m.lineNum}: ${m.message}`);
          }
        });
        const id = self.allocId();
        self.computePipelines.set(id, self.device.createComputePipeline({
          label, layout: "auto", compute: { module: mod, entryPoint: entry || "cs_main" },
        }));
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
          if (kind === 0) entries.push({ binding, resource: { buffer: self.buffers.get(handle) } });
          else if (kind === 1) entries.push({ binding, resource: self.textures.get(handle).view });
          else if (kind === 2) entries.push({ binding, resource: self.samplers.get(handle) });
        }
        const id = self.allocId();
        self.bindGroups.set(id, self.device.createBindGroup({
          layout: pipe.getBindGroupLayout(groupIdx | 0), entries,
        }));
        return id;
      },

      three_host_begin_frame() {
        self.ensureTargets();
        self.kernelSlotCursor = 0;
        self.encoder = self.device.createCommandEncoder();
        self.pass = null;
      },

      three_host_compute_dispatch(pipeId, bgId, wgX, wgY, wgZ) {
        const pipe = self.computePipelines.get(pipeId | 0);
        const bg = self.bindGroups.get(bgId | 0);
        if (!self.encoder || !pipe || !bg) return;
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
        const id = self.allocId();
        self.computePipelines.set(id, self.device.createComputePipeline({
          layout: "auto", compute: { module: mod, entryPoint: entry || "k_main" },
        }));
        self.kernelSigToId.set(sig, id);
        return id;
      },

      three_host_kernel_dispatch(pipeId, bufIds, scalarBits, gridX, gridY, blockSize, wgX) {
        const pipe = self.computePipelines.get(pipeId | 0);
        if (!self.encoder || !pipe) return;
        const slotIdx = self.kernelSlotCursor++;
        let slot = self.kernelSlots[slotIdx];
        const scBytes = Math.max(1, scalarBits.length) * 4;
        if (!slot) {
          const cap = Math.max(256, scBytes);
          slot = {
            dimsBuf: self.device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }),
            scBuf: self.device.createBuffer({ size: cap, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }),
            scCap: cap,
            bgCache: new Map(),
          };
          self.kernelSlots[slotIdx] = slot;
        } else if (scBytes > slot.scCap) {
          slot.scBuf.destroy();
          slot.scCap = Math.max(scBytes, slot.scCap * 2);
          slot.scBuf = self.device.createBuffer({ size: slot.scCap, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
          slot.bgCache.clear();
        }
        self.device.queue.writeBuffer(slot.dimsBuf, 0, new Uint32Array([gridX >>> 0, blockSize >>> 0, gridY >>> 0, 0]));
        self.device.queue.writeBuffer(slot.scBuf, 0, scalarBits instanceof Int32Array ? scalarBits : new Int32Array(scalarBits));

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
            const gb = bid >= 0 ? self.buffers.get(bid) : null;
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
        self.pass = self.encoder.beginRenderPass({
          colorAttachments: [{
            view: self.msaaTex.createView(),
            resolveTarget: self.context.getCurrentTexture().createView(),
            clearValue: { r, g, b, a },
            loadOp: clearColor ? "clear" : "load",
            storeOp: "discard",
          }],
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

      three_host_draw_indexed(indexCount, firstIndex, instanceCount) {
        if (self.pass) {
          self.pass.drawIndexed(indexCount | 0, Math.max(1, instanceCount | 0), firstIndex | 0, 0, 0);
        }
      },

      three_host_draw(vertexCount, instanceCount) {
        if (self.pass) self.pass.draw(vertexCount | 0, Math.max(1, instanceCount | 0));
      },

      three_host_end_render_pass() {
        if (self.pass) { self.pass.end(); self.pass = null; }
      },

      three_host_submit_frame() {
        if (self.encoder) {
          self.device.queue.submit([self.encoder.finish()]);
          self.encoder = null;
          if (self.pendingReadbacks.length > 0) {
            const queued = self.pendingReadbacks;
            self.pendingReadbacks = [];
            for (const slot of queued) {
              if (slot.state !== "queued") continue;
              slot.state = "mapping";
              slot.staging.mapAsync(GPUMapMode.READ).then(() => {
                if (slot.state === "mapping") {
                  slot.cpu = new Float32Array(slot.staging.getMappedRange(0, slot.bytes).slice(0));
                  slot.staging.unmap();
                  slot.state = "ready";
                }
              }).catch(() => {
                if (slot.state === "mapping") slot.state = "idle";
              });
            }
          }
        }
      },

      three_host_set_ui_state(json) {
        self.onUiState?.(json);
      },
    };
  }
}

export async function mountThreeWebGpu({ canvas, wasmModuleUrl, onUiState = null, onProgress = null }) {
  if (!navigator.gpu) throw new Error("WebGPU is not available in this browser.");
  onProgress?.(0.05);

  const [device, glue] = await Promise.all([
    navigator.gpu.requestAdapter({ powerPreference: "high-performance" }).then((a) => {
      if (!a) throw new Error("Failed to acquire a WebGPU adapter.");
      return a.requestDevice();
    }),
    import(wasmModuleUrl),
  ]);
  onProgress?.(0.85);

  const context = canvas.getContext("webgpu");
  const format = navigator.gpu.getPreferredCanvasFormat();
  context.configure({ device, format, alphaMode: "premultiplied" });

  const host = new ThreeWebGpuHost(device, context, format, canvas, onUiState);
  const inst = await glue.instantiate(undefined, { env: host.makeEnvImports() });
  onProgress?.(0.96);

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

  const syncSize = () => {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const rect = canvas.getBoundingClientRect();
    const cssW = Math.max(1, rect.width || window.innerWidth);
    const cssH = Math.max(1, rect.height || window.innerHeight);
    canvas.width = Math.round(cssW * dpr);
    canvas.height = Math.round(cssH * dpr);
    host.ensureTargets();
    return [cssW, cssH];
  };

  const [initW, initH] = syncSize();
  api.three_init(initW, initH);

  const onResize = () => { const [w, h] = syncSize(); api.three_resize?.(w, h); };
  const prevent = (e) => e.preventDefault();
  const pos = (e) => { const r = canvas.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
  const onDown = (e) => {
    try { canvas.setPointerCapture(e.pointerId); } catch (_) {}
    const [x, y] = pos(e);
    api.three_pointer_down?.(e.pointerId | 0, x, y, e.button | 0);
  };
  const onMove = (e) => {
    const [x, y] = pos(e);
    api.three_pointer_move?.(e.pointerId | 0, x, y, e.buttons | 0);
  };
  const onUp = (e) => {
    const [x, y] = pos(e);
    api.three_pointer_up?.(e.pointerId | 0, x, y, e.button | 0);
  };
  const onWheel = (e) => { e.preventDefault(); api.three_wheel?.(e.deltaY); };
  const onKey = (e) => api.three_key_down?.(e.key);

  canvas.style.touchAction = "none";
  window.addEventListener("resize", onResize);
  window.addEventListener("keydown", onKey);
  canvas.addEventListener("contextmenu", prevent);
  canvas.addEventListener("touchstart", prevent, { passive: false });
  canvas.addEventListener("touchmove", prevent, { passive: false });
  canvas.addEventListener("pointerdown", onDown);
  canvas.addEventListener("pointermove", onMove);
  canvas.addEventListener("pointerup", onUp);
  canvas.addEventListener("pointercancel", onUp);
  canvas.addEventListener("wheel", onWheel, { passive: false });

  let lastTs = performance.now();
  let rafId = 0;
  const tick = (ts) => {
    const dt = Math.min(0.05, Math.max(0.001, (ts - lastTs) / 1000));
    lastTs = ts;
    api.three_step?.(dt);
    rafId = requestAnimationFrame(tick);
  };
  api.three_step?.(0.016);
  onProgress?.(1.0);
  rafId = requestAnimationFrame(tick);

  return {
    host,
    exports: api,
    action(name) { api.three_action?.(name); },
    destroy() {
      cancelAnimationFrame(rafId);
      window.removeEventListener("resize", onResize);
      window.removeEventListener("keydown", onKey);
      canvas.removeEventListener("contextmenu", prevent);
      canvas.removeEventListener("touchstart", prevent);
      canvas.removeEventListener("touchmove", prevent);
      canvas.removeEventListener("pointerdown", onDown);
      canvas.removeEventListener("pointermove", onMove);
      canvas.removeEventListener("pointerup", onUp);
      canvas.removeEventListener("pointercancel", onUp);
      canvas.removeEventListener("wheel", onWheel);
    },
  };
}
