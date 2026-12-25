// Minimal WebGPU + DOM Bridge for `three.sdr` (`host/web/three.js`).
//
// Strictly unavoidable browser API glue only: WebGPU resource/command calls + raw DOM event
// forwarding. All 3D math, mipmap filtering, multi-touch gesture routing, camera, raycasting,
// and physics run in pure Sidra compiled to WasmGC (`--target wasm-gc`).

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
  if (mask & 64) u |= GPUBufferUsage.INDIRECT;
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

    // Shared `kernel.sdr` compute pipelines & dynamic-offset uniform/scalar slab ring.
    this.uniformAlign = Math.max(256, device.limits?.minUniformBufferOffsetAlignment || 256);
    this.storageAlign = Math.max(256, device.limits?.minStorageBufferOffsetAlignment || 256);
    this.dimsSlab = this.makeSlab(128 * 1024, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
    this.scSlab = this.makeSlab(512 * 1024, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
    this.retiredSlabs = [];
    this.slabEpoch = 0;
    this.kernelSigToId = new Map();
    this.kernelMeta = new Map();
    this.dynOffsets = [0, 0];
    this.asyncInit = false;
    this.pendingPipelines = [];
    this.pendingBindGroups = [];
    this.inFlight = 0;

    device.addEventListener?.("uncapturederror", (e) => {
      console.error("[three.webgpu]", e?.error?.message || e?.error || e);
    });

    this.msaaTex = null;
    this.msaaView = null;
    this.depthTex = null;
    this.depthView = null;
    this.targetW = 0;
    this.targetH = 0;
    this.encoder = null;
    this.computePass = null;
    this.pass = null;
  }

  makeSlab(cap, usage) {
    const cpu = new Uint8Array(cap);
    return {
      cap,
      usage,
      cursor: 0,
      cpu,
      u32: new Uint32Array(cpu.buffer),
      i32: new Int32Array(cpu.buffer),
      gpu: this.device.createBuffer({ size: cap, usage }),
    };
  }

  allocSlabOff(key, needBytes, align) {
    let slab = this[key];
    const off = Math.ceil(slab.cursor / align) * align;
    const end = off + needBytes;
    if (end <= slab.cap) {
      slab.cursor = end;
      return off;
    }
    if (slab.cursor > 0) {
      this.device.queue.writeBuffer(slab.gpu, 0, slab.cpu, 0, Math.ceil(slab.cursor / 4) * 4);
    }
    this.retiredSlabs.push(slab.gpu);
    const maxBuf = this.device.limits?.maxBufferSize || (256 * 1024 * 1024);
    const nextCap = Math.min(maxBuf, Math.max(slab.cap * 2, Math.ceil(needBytes / align) * align));
    slab = this.makeSlab(nextCap, slab.usage);
    this[key] = slab;
    this.slabEpoch++;
    slab.cursor = needBytes;
    return 0;
  }

  flushSlabs() {
    if (this.dimsSlab.cursor > 0) {
      this.device.queue.writeBuffer(this.dimsSlab.gpu, 0, this.dimsSlab.cpu, 0, Math.ceil(this.dimsSlab.cursor / 4) * 4);
      this.dimsSlab.cursor = 0;
    }
    if (this.scSlab.cursor > 0) {
      this.device.queue.writeBuffer(this.scSlab.gpu, 0, this.scSlab.cpu, 0, Math.ceil(this.scSlab.cursor / 4) * 4);
      this.scSlab.cursor = 0;
    }
  }

  endComputePass() {
    if (this.computePass) {
      this.computePass.end();
      this.computePass = null;
    }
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
    this.msaaView = this.msaaTex.createView();
    this.depthTex = this.device.createTexture({
      size: [w, h], sampleCount: this.sampleCount, format: "depth24plus",
      usage: GPUTextureUsage.RENDER_ATTACHMENT,
    });
    this.depthView = this.depthTex.createView();
  }

  destroy() {
    this.msaaTex?.destroy();
    this.depthTex?.destroy();
    this.dimsSlab?.gpu?.destroy();
    this.scSlab?.gpu?.destroy();
    for (const b of this.retiredSlabs) b.destroy();
    for (const b of this.buffers.values()) b.destroy();
    for (const t of this.textures.values()) if (!t.isView) t.tex.destroy();
    for (const r of this.readbacks.values()) { r.state = "destroyed"; r.staging.destroy(); }
    this.buffers.clear();
    this.textures.clear();
    this.samplers.clear();
    this.renderPipelines.clear();
    this.computePipelines.clear();
    this.bindGroups.clear();
    this.readbacks.clear();
    this.kernelMeta.clear();
    this.kernelSigToId.clear();
    this.retiredSlabs = [];
  }

  retireGpuResource(res) {
    if (!res) return;
    if (this.encoder || this.inFlight > 0) {
      this.retiredSlabs.push(res);
    } else {
      res.destroy();
    }
  }

  async finishAsyncInit(onStep = null) {
    this.asyncInit = false;
    const total = this.pendingPipelines.length;
    if (total > 0) {
      let done = 0;
      const list = this.pendingPipelines;
      this.pendingPipelines = [];
      await Promise.all(list.map((p) => p.then(() => {
        done++;
        onStep?.(done / total);
      })));
    }
    const bgs = this.pendingBindGroups;
    this.pendingBindGroups = [];
    for (const build of bgs) build();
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
        if (n <= 0) return;
        if (arr instanceof Float32Array) {
          self.device.queue.writeBuffer(buf, byteOffset | 0, arr, 0, n);
        } else {
          self.device.queue.writeBuffer(buf, byteOffset | 0, new Float32Array(arr.slice(0, n)));
        }
      },

      three_host_write_buffer_i32(id, byteOffset, arr, count) {
        const buf = self.buffers.get(id | 0);
        if (!buf) return;
        const n = Math.min(count | 0, arr.length);
        if (n <= 0) return;
        if (arr instanceof Int32Array) {
          self.device.queue.writeBuffer(buf, byteOffset | 0, arr, 0, n);
        } else {
          self.device.queue.writeBuffer(buf, byteOffset | 0, new Int32Array(arr.slice(0, n)));
        }
      },

      three_host_copy_buffer(srcId, srcOff, dstId, dstOff, byteSize) {
        const src = self.buffers.get(srcId | 0);
        const dst = self.buffers.get(dstId | 0);
        const sz = byteSize | 0;
        if (self.encoder && !self.pass && src && dst && sz > 0) {
          self.endComputePass();
          self.encoder.copyBufferToBuffer(src, srcOff | 0, dst, dstOff | 0, sz);
        }
      },

      three_host_destroy_buffer(id) {
        const bid = id | 0;
        const buf = self.buffers.get(bid);
        if (buf) { self.retireGpuResource(buf); self.buffers.delete(bid); }
        const slot = self.readbacks.get(bid);
        if (slot) {
          slot.state = "destroyed";
          slot.staging.destroy();
          self.readbacks.delete(bid);
        }
        for (const meta of self.kernelMeta.values()) {
          for (const [key, group] of meta.bgCache) {
            if (group.ids.includes(bid)) meta.bgCache.delete(key);
          }
          if (meta.lastBufIds.includes(bid)) meta.lastBg = null;
        }
      },

      three_host_readback_poll_f32(id, byteOffset, count, requestNow) {
        const bid = id | 0;
        const off = byteOffset | 0;
        const n = count | 0;
        const src = self.buffers.get(bid);
        if (!src || n <= 0) return 0;
        const bytes = n * 4;
        let slot = self.readbacks.get(bid);
        if (!slot || slot.bytes !== bytes || slot.offset !== off) {
          if (slot) { slot.state = "destroyed"; slot.staging.destroy(); }
          slot = {
            bytes, offset: off,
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
          self.endComputePass();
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

      three_host_storage_buffer_limit() { return self.device.limits.maxStorageBuffersPerShaderStage; },
      three_host_readback_elem_i32(id, idx) { return self.readbacks.get(id)?.words?.[idx] ?? 0; },
      three_host_begin_mrt(colors, clears, depth, z) {
        self.endComputePass();
        self.pass = self.encoder.beginRenderPass({
          colorAttachments: Array.from(colors, (id, i) => ({
            view: self.textures.get(id).view, clearValue: clears.slice(i * 4, i * 4 + 4),
            loadOp: "clear", storeOp: "store",
          })),
          depthStencilAttachment: {
            view: self.textures.get(depth).view, depthClearValue: z,
            depthLoadOp: "clear", depthStoreOp: "store",
          },
        });
      },
      three_host_pixel_size(axis) { return axis ? self.canvas.height : self.canvas.width; },
      three_host_destroy_texture(id) {
        const entry = self.textures.get(id);
        if (entry && !entry.isView) self.retireGpuResource(entry.tex);
        self.textures.delete(id);
      },
      three_host_release_group(id) { if (id) self.bindGroups.delete(id | 0); },
      three_host_begin_offscreen(color, depth, resolve, ops, r, g, b, a, z) {
        self.endComputePass();
        self.pass = self.encoder.beginRenderPass({
          colorAttachments: color ? [{
            view: self.textures.get(color).view,
            resolveTarget: resolve ? self.textures.get(resolve).view : undefined,
            clearValue: {r, g, b, a},
            loadOp: ops & 1 ? "load" : "clear", storeOp: ops & 2 ? "store" : "discard",
          }] : [],
          depthStencilAttachment: depth ? {
            view: self.textures.get(depth).view, depthClearValue: z,
            depthLoadOp: ops & 4 ? "load" : "clear", depthStoreOp: ops & 8 ? "store" : "discard",
          } : undefined,
        });
      },

      three_host_create_texture_2d(width, height, fmtCode, mipLevels, _isStorage, sampleCount) {
        const w = Math.max(1, width | 0);
        const h = Math.max(1, height | 0);
        const tex = self.device.createTexture({
          size: [w, h],
          sampleCount, mipLevelCount: Math.max(1, mipLevels | 0),
          format: ["rgba8unorm", "rgba16float", "depth32float"][fmtCode],
          usage: GPUTextureUsage.RENDER_ATTACHMENT | (sampleCount > 1 ? 0 : GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST),
        });
        const id = self.allocId();
        self.textures.set(id, { tex, view: tex.createView() });
        return id;
      },

      three_host_create_texture_view(id, baseMip, mipCount) {
        const entry = self.textures.get(id | 0);
        if (!entry) return 0;
        const vid = self.allocId();
        self.textures.set(vid, {
          tex: entry.tex,
          view: entry.tex.createView({
            dimension: "2d",
            baseMipLevel: baseMip | 0,
            mipLevelCount: Math.max(1, mipCount | 0),
          }),
          isView: true,
        });
        return vid;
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
        blendMode, cullMode, depthTest, depthWrite, topology, vertexLayoutKind, target, bias, slope, targets
      ) {
        const mod = self.device.createShaderModule({ label, code: wgsl });
        mod.getCompilationInfo?.().then((info) => {
          for (const m of info.messages) {
            if (m.type === "error") console.error(`[three.wgsl:${label}] line ${m.lineNum}: ${m.message}`);
          }
        });
        const id = self.allocId();
        const desc = {
          label,
          layout: "auto",
          vertex: {
            module: mod,
            entryPoint: vsEntry || "vs_main",
            buffers: vertexLayoutKind === 1 ? [] : STANDARD_VERTEX_LAYOUT,
          },
          fragment: target === 2 ? undefined : {
            module: mod,
            entryPoint: fsEntry || "fs_main",
            targets: targets.length ? Array.from({ length: targets.length / 2 }, (_, i) => ({
              format: ["rgba8unorm", "rgba16float"][targets[i * 2]],
              blend: makeBlendState(targets[i * 2 + 1]),
            })) : [{ format: target === 7 ? "rgba8unorm" : (target && target !== 5 ? "rgba16float" : self.format), blend: makeBlendState(blendMode | 0) }],
          },
          primitive: {
            topology: TOPOLOGIES[topology | 0] || "triangle-list",
            cullMode: CULL_MODES[cullMode | 0] || "none",
          },
          depthStencil: target === 3 || target === 5 || target === 7 ? undefined : {
            format: target ? "depth32float" : "depth24plus",
            depthBias: bias, depthBiasSlopeScale: slope,
            depthWriteEnabled: Boolean(depthWrite),
            depthCompare: depthTest ? "less-equal" : "always",
          },
          multisample: { count: target === 4 ? 4 : target ? 1 : self.sampleCount },
        };
        if (self.asyncInit && typeof self.device.createRenderPipelineAsync === "function") {
          const p = self.device.createRenderPipelineAsync(desc).then((pipe) => {
            self.renderPipelines.set(id, pipe);
          });
          self.pendingPipelines.push(p);
        } else {
          self.renderPipelines.set(id, self.device.createRenderPipeline(desc));
        }
        return id;
      },

      three_host_create_bind_group(pipeId, groupIdx, packed, count) {
        const n = count | 0;
        // WebGPU spec §10.4: pipelines with zero bindings have no group 0 layout;
        // calling getBindGroupLayout(0) raises a validation error on Safari/WebKit.
        if (n <= 0) return 0;
        const pid = pipeId | 0;
        const gIdx = groupIdx | 0;
        const entries = [];
        for (let i = 0; i < n; i++) {
          const binding = packed[i * 3] | 0;
          const kind = packed[i * 3 + 1] | 0;
          const handle = packed[i * 3 + 2] | 0;
          if (kind === 0) entries.push({ binding, resource: { buffer: self.buffers.get(handle) } });
          else if (kind === 1) entries.push({ binding, resource: self.textures.get(handle).view });
          else if (kind === 2) entries.push({ binding, resource: self.samplers.get(handle) });
        }
        const id = self.allocId();
        const pipe = self.renderPipelines.get(pid);
        if (pipe) {
          self.bindGroups.set(id, self.device.createBindGroup({
            layout: pipe.getBindGroupLayout(gIdx), entries,
          }));
        } else if (self.asyncInit) {
          self.pendingBindGroups.push(() => {
            const resolved = self.renderPipelines.get(pid);
            if (!resolved) throw new Error(`[three.js] unknown pipeline ${pid}`);
            self.bindGroups.set(id, self.device.createBindGroup({
              layout: resolved.getBindGroupLayout(gIdx), entries,
            }));
          });
        } else {
          throw new Error(`[three.js] unknown pipeline ${pid}`);
        }
        return id;
      },

      three_host_begin_frame() {
        self.encoder = self.device.createCommandEncoder();
        self.computePass = null;
        self.pass = null;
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
        const bglEntries = [];
        const storageBindings = [];
        const re = /@group\(0\)\s*@binding\((\d+)\)\s*var<\s*(uniform|storage)(?:\s*,\s*(read_write|read))?\s*>/g;
        let m;
        while ((m = re.exec(wgsl)) !== null) {
          const binding = Number(m[1]);
          const space = m[2];
          const access = m[3] || "read";
          if (binding === 0 && space === "uniform") {
            bglEntries.push({ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: "uniform", hasDynamicOffset: true } });
          } else if (binding === 1 && space === "storage") {
            bglEntries.push({
              binding: 1,
              visibility: GPUShaderStage.COMPUTE,
              buffer: { type: access === "read_write" ? "storage" : "read-only-storage", hasDynamicOffset: true },
            });
          } else if (binding >= 2 && space === "storage") {
            storageBindings.push(binding);
            bglEntries.push({
              binding,
              visibility: GPUShaderStage.COMPUTE,
              buffer: { type: access === "read_write" ? "storage" : "read-only-storage" },
            });
          }
        }
        const bgl = self.device.createBindGroupLayout({ entries: bglEntries });
        const layout = self.device.createPipelineLayout({ bindGroupLayouts: [bgl] });
        const id = self.allocId();
        self.computePipelines.set(id, self.device.createComputePipeline({
          label: `kernel:${sig.slice(0, 8)}`,
          layout,
          compute: { module: mod, entryPoint: entry || "k_main" },
        }));
        self.kernelMeta.set(id, {
          bgl, storageBindings, bgCache: new Map(), epoch: -1,
          lastBg: null, lastScBytes: -1, lastBufIds: new Int32Array(storageBindings.length),
        });
        self.kernelSigToId.set(sig, id);
        return id;
      },

      three_host_kernel_dispatch(pipeId, bufIds, scalarBits, gridX, gridY, blockSize, wgX, indirect, offset) {
        const pid = pipeId | 0;
        const pipe = self.computePipelines.get(pid);
        const meta = self.kernelMeta.get(pid);
        if (!self.encoder || !pipe || !meta) return;

        const scLen = scalarBits.length;
        const scCount = scLen > 0 ? scLen : 1;
        const scBytes = scCount * 4;
        const dimsOff = self.allocSlabOff("dimsSlab", 16, self.uniformAlign);
        const scOff = self.allocSlabOff("scSlab", scBytes, self.storageAlign);

        const dimsU32 = self.dimsSlab.u32;
        const dBase = dimsOff >>> 2;
        dimsU32[dBase] = gridX >>> 0;
        dimsU32[dBase + 1] = blockSize >>> 0;
        dimsU32[dBase + 2] = gridY >>> 0;
        dimsU32[dBase + 3] = 0;

        const scI32 = self.scSlab.i32;
        const sBase = scOff >>> 2;
        if (scLen > 0) scI32.set(scalarBits, sBase);
        else scI32[sBase] = 0;

        if (meta.epoch !== self.slabEpoch) {
          meta.bgCache.clear();
          meta.lastBg = null;
          meta.epoch = self.slabEpoch;
        }

        const sb = meta.storageBindings;
        const sbLen = sb.length;
        const lastIds = meta.lastBufIds;
        let bg = meta.lastBg;
        if (bg !== null && meta.lastScBytes === scBytes) {
          for (let i = 0; i < sbLen; i++) {
            const idx = sb[i] - 2;
            const bid = idx < bufIds.length ? (bufIds[idx] | 0) : -1;
            if (lastIds[i] !== bid) { bg = null; break; }
          }
        } else {
          bg = null;
        }

        if (bg === null) {
          let bgKey = `${scBytes}:`;
          for (let i = 0; i < sbLen; i++) {
            const idx = sb[i] - 2;
            const bid = idx < bufIds.length ? (bufIds[idx] | 0) : -1;
            lastIds[i] = bid;
            bgKey += `${bid},`;
          }
          bg = meta.bgCache.get(bgKey)?.bg || null;
          if (bg === null) {
            const entries = [
              { binding: 0, resource: { buffer: self.dimsSlab.gpu, offset: 0, size: 16 } },
              { binding: 1, resource: { buffer: self.scSlab.gpu, offset: 0, size: scBytes } },
            ];
            for (let i = 0; i < sbLen; i++) {
              const b = sb[i];
              const bid = lastIds[i];
              const gb = bid >= 0 ? self.buffers.get(bid) : null;
              if (gb) entries.push({ binding: b, resource: { buffer: gb } });
            }
            bg = self.device.createBindGroup({ layout: meta.bgl, entries });
            meta.bgCache.set(bgKey, { bg, ids: lastIds.slice() });
          }
          meta.lastBg = bg;
          meta.lastScBytes = scBytes;
        }

        if (!self.computePass) self.computePass = self.encoder.beginComputePass();
        self.computePass.setPipeline(pipe);
        self.dynOffsets[0] = dimsOff;
        self.dynOffsets[1] = scOff;
        self.computePass.setBindGroup(0, bg, self.dynOffsets);
        if (indirect) self.computePass.dispatchWorkgroupsIndirect(self.buffers.get(indirect), offset);
        else self.computePass.dispatchWorkgroups(Math.max(1, wgX | 0), Math.max(1, gridY | 0), 1);
      },

      three_host_begin_render_pass(clearColor, r, g, b, a, clearDepth) {
        if (!self.encoder) return;
        self.endComputePass();
        const canvas = self.context.getCurrentTexture().createView();
        if (clearDepth < 0) {
          self.pass = self.encoder.beginRenderPass({
            colorAttachments: [{ view: canvas, clearValue: {r, g, b, a}, loadOp: "clear", storeOp: "store" }],
          });
          return;
        }
        self.ensureTargets();
        self.pass = self.encoder.beginRenderPass({
          colorAttachments: [{
            view: self.msaaView,
            resolveTarget: canvas,
            clearValue: { r, g, b, a },
            loadOp: clearColor ? "clear" : "load",
            storeOp: "discard",
          }],
          depthStencilAttachment: {
            view: self.depthView,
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
        if (!bgId) return;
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

      three_host_draw_indexed_indirect(id, offset) {
        self.pass.drawIndexedIndirect(self.buffers.get(id), offset);
      },

      three_host_draw_indexed(indexCount, firstIndex, instanceCount) {
        if (self.pass) {
          self.pass.drawIndexed(indexCount | 0, instanceCount | 0, firstIndex | 0, 0, 0);
        }
      },

      three_host_end_render_pass() {
        if (self.pass) { self.pass.end(); self.pass = null; }
      },

      three_host_submit_frame() {
        if (self.encoder) {
          self.endComputePass();
          self.flushSlabs();
          self.device.queue.submit([self.encoder.finish()]);
          self.encoder = null;
          self.inFlight++;
          const toDestroy = self.retiredSlabs.length > 0 ? self.retiredSlabs : null;
          if (toDestroy) self.retiredSlabs = [];
          const done = () => {
            self.inFlight = Math.max(0, self.inFlight - 1);
            if (toDestroy) { for (const r of toDestroy) r.destroy(); }
          };
          self.device.queue.onSubmittedWorkDone().then(done, done);
          if (self.pendingReadbacks.length > 0) {
            const queued = self.pendingReadbacks;
            self.pendingReadbacks = [];
            for (const slot of queued) {
              if (slot.state !== "queued") continue;
              slot.state = "mapping";
              slot.staging.mapAsync(GPUMapMode.READ).then(() => {
                if (slot.state === "mapping") {
                  slot.cpu = new Float32Array(slot.staging.getMappedRange(0, slot.bytes).slice(0));
                  slot.words = new Int32Array(slot.cpu.buffer);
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

async function loadCompiledWasm(wasmUrl, onRatio = null) {
  const res = await fetch(wasmUrl);
  if (!res.ok) throw new Error(`Failed to fetch ${wasmUrl}: ${res.status}`);
  const ct = res.headers.get("content-type") || "";
  const total = Number(res.headers.get("content-length")) || 0;
  const canStream = typeof WebAssembly.compileStreaming === "function" && ct.includes("application/wasm");
  if (onRatio && res.body) {
    const reader = res.body.getReader();
    let loaded = 0;
    const report = () => {
      const ratio = total > 0 ? Math.min(1, loaded / total) : (1 - Math.exp(-loaded / 500000));
      onRatio(ratio);
    };
    if (canStream && typeof ReadableStream === "function") {
      const stream = new ReadableStream({
        async pull(controller) {
          const { done, value } = await reader.read();
          if (done) { onRatio(1); controller.close(); return; }
          loaded += value.byteLength;
          report();
          controller.enqueue(value);
        },
        cancel(reason) { return reader.cancel(reason); },
      });
      return WebAssembly.compileStreaming(new Response(stream, {
        status: 200,
        headers: { "Content-Type": "application/wasm" },
      }));
    }
    const chunks = [];
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      loaded += value.byteLength;
      report();
    }
    onRatio(1);
    const bytes = new Uint8Array(loaded);
    let off = 0;
    for (const c of chunks) { bytes.set(c, off); off += c.byteLength; }
    return WebAssembly.compile(bytes);
  }
  if (canStream) return WebAssembly.compileStreaming(res);
  return WebAssembly.compile(await res.arrayBuffer());
}

const ADAPTER_STRATEGIES = [
  { label: '{ powerPreference: "high-performance" }', options: { powerPreference: "high-performance" } },
  { label: "{}", options: {} },
  { label: '{ powerPreference: "low-power" }', options: { powerPreference: "low-power" } },
  { label: "{ forceFallbackAdapter: true }", options: { forceFallbackAdapter: true } },
];

async function acquireWebGpuDevice(gpu) {
  const attempts = [];
  let sawAdapter = false;
  for (const { label, options } of ADAPTER_STRATEGIES) {
    let adapter = null;
    try {
      adapter = await gpu.requestAdapter(options);
    } catch (err) {
      attempts.push(`${label}: requestAdapter failed (${err?.message || err})`);
      continue;
    }
    if (!adapter) {
      attempts.push(`${label}: returned null`);
      continue;
    }
    sawAdapter = true;
    try {
      // Request default WebGPU limits and no extra features for broad compatibility.
      const device = await adapter.requestDevice();
      const isFallback = Boolean(adapter.info?.isFallbackAdapter ?? adapter.isFallbackAdapter);
      if (label !== ADAPTER_STRATEGIES[0].label || isFallback) {
        console.warn(
          `three.sdr: acquired WebGPU adapter via ${label}${isFallback ? " (software fallback)" : ""}.`
        );
      }
      return device;
    } catch (err) {
      attempts.push(`${label}: requestDevice failed (${err?.message || err})`);
    }
  }
  const headline = sawAdapter
    ? "Failed to acquire a WebGPU device from any available adapter."
    : "Failed to acquire a WebGPU adapter.";
  throw new Error(
    `${headline} Please verify that hardware acceleration is enabled and that your browser's WebGPU backend is supported and active (check chrome://gpu or edge://gpu). `
    + `Tried: ${attempts.join("; ")}.`
  );
}

export async function mountThreeWebGpu({ canvas, wasmModuleUrl, wasmUrl = null, onUiState = null, onProgress = null }) {
  if (!navigator.gpu) throw new Error("WebGPU is not available in this browser.");
  const tStart = performance.now();
  onProgress?.(0.05, "LOADING WEBGPU");

  const resolvedWasmUrl = wasmUrl
    ? new URL(wasmUrl, window.location.href).href
    : new URL(wasmModuleUrl.replace(/\.mjs(\?.*)?$/, ".wasm$1"), window.location.href).href;

  let deviceMs = 0;
  let wasmMs = 0;
  const [device, glue, wasmModule] = await Promise.all([
    acquireWebGpuDevice(navigator.gpu)
      .then((d) => { deviceMs = performance.now() - tStart; return d; }),
    import(wasmModuleUrl),
    loadCompiledWasm(resolvedWasmUrl, (r) => {
      onProgress?.(0.06 + 0.58 * r, "LOADING WASM");
    }).then((m) => { wasmMs = performance.now() - tStart; return m; }),
  ]);
  onProgress?.(0.68, "COMPILING SHADERS");

  const syncCanvasDims = () => {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const rect = canvas.getBoundingClientRect();
    const cssW = Math.max(1, rect.width || window.innerWidth);
    const cssH = Math.max(1, rect.height || window.innerHeight);
    canvas.width = Math.round(cssW * dpr);
    canvas.height = Math.round(cssH * dpr);
    return [cssW, cssH];
  };

  const [initW, initH] = syncCanvasDims();
  const context = canvas.getContext("webgpu");
  const format = navigator.gpu.getPreferredCanvasFormat();
  context.configure({ device, format, alphaMode: "premultiplied" });

  const host = new ThreeWebGpuHost(device, context, format, canvas, onUiState);
  await glue.instantiate(wasmModule, { env: host.makeEnvImports() });
  onProgress?.(0.74, "COMPILING SHADERS");
  // Yield one paint frame so the browser updates the progress bar before synchronous Wasm init.
  await new Promise((r) => requestAnimationFrame(r));

  // Always invoke companion `.mjs` wrappers so WasmGC strings marshal cleanly.
  const api = {
    three_init: glue.three_init,
    three_resize: glue.three_resize,
    three_step: glue.three_step,
    three_pointer_down: glue.three_pointer_down,
    three_pointer_move: glue.three_pointer_move,
    three_pointer_up: glue.three_pointer_up,
    three_wheel: glue.three_wheel,
    three_key_down: glue.three_key_down,
    three_action: glue.three_action,
  };

  const tInit0 = performance.now();
  host.asyncInit = true;
  api.three_init(initW, initH);
  const initCpuMs = performance.now() - tInit0;
  const tPipe0 = performance.now();
  await host.finishAsyncInit((r) => onProgress?.(0.76 + 0.22 * r, "COMPILING SHADERS"));
  const asyncPipeMs = performance.now() - tPipe0;

  const onResize = () => { const [w, h] = syncCanvasDims(); api.three_resize?.(w, h); };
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

  let pending = 0;
  const complete = () => { pending--; };
  let lastTs = -1;
  let lastRaf = performance.now();
  let rafId = 0;
  const advance = ts => {
    if (pending >= 2) return;
    if (lastTs >= 0 && ts <= lastTs) return;
    const dt = lastTs < 0 ? (1 / 60) : Math.min(0.05, (ts - lastTs) / 1000);
    lastTs = ts;
    api.three_step?.(dt);
    pending++;
    device.queue.onSubmittedWorkDone().then(complete, complete);
  };
  const tick = ts => {
    lastRaf = performance.now();
    advance(ts);
    rafId = requestAnimationFrame(tick);
  };
  // An embedded WebView may stop delivering rAF entirely. Never race
  // the display clock in a top-level document, even on a slow GPU.
  const fallback = window.top === window ? null : setInterval(() => {
    const now = performance.now();
    if (now - lastRaf >= 450 && (lastTs < 0 || now - lastTs >= 95)) advance(now);
  }, 100);
  window.__threeStartupStats = {
    deviceMs: +deviceMs.toFixed(1),
    wasmMs: +wasmMs.toFixed(1),
    initCpuMs: +initCpuMs.toFixed(1),
    asyncPipeMs: +asyncPipeMs.toFixed(1),
    totalMs: +(performance.now() - tStart).toFixed(1),
  };
  onProgress?.(1.0, "READY");
  rafId = requestAnimationFrame(tick);

  return {
    host,
    exports: api,
    action(name) { api.three_action?.(name); },
    destroy() {
      cancelAnimationFrame(rafId);
      if (fallback !== null) clearInterval(fallback);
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
      host.destroy();
    },
  };
}
