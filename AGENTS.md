# AGENTS.md — Architecture & Maintenance Rules (`three.sdr`)

Lightweight **L0 + L1 WebGPU 3D Rendering & Fine Shader Library** for Sidra (`wasm-gc` + WebGPU), with zero-copy GPU buffer interop with `kernel.sdr`.

## Architectural Invariants

1. **Zero host FFI in core modules**:
   - All modules except `src/host.sdr` (`math`, `camera`, `geometry`, `gpu`, `app`) must stay 100% pure Sidra so `sidra check` and `sidra test` run headlessly on every OS without a browser.
2. **Thin Host Policy (`host/web/three.js`)**:
   - `host/web/three.js` is strictly a thin WebGPU resource/command adapter and DOM event forwarder.
   - Never put 3D math, camera smoothing, raycasting, mesh generation, or cloth/tear physics into JS — all of that lives in pure Sidra (`src/` and `kernel.webgpu`).
   - Always call companion `.mjs` wrapper functions (e.g. `glue.three_action`) rather than raw `inst.exports` so JS strings marshal cleanly into WasmGC.
   - Keep per-frame `kernel.sdr` compute uniform slots isolated (`kernelSlots` ring reset in `beginFrame`) so multiple `kernel.webgpu` dispatches in the same `GPUCommandEncoder` never clobber each other's uniform/scalar buffers.
3. **L0 + L1 Focus (No Engine Bloat)**:
   - Keep custom WGSL shaders first-class and unconstrained; never force users into an opaque built-in material hierarchy.
   - Compute-to-render interop goes through shared opaque `BufferId` ↔ `kernel.webgpu.WgBuf` handles (`gpuBufferAsWgBuf`, `gpuAsKernelHost`).
4. **Sidra Taste**:
   - Use `cell` / `@` / `<-` and `std.bytes` (never deprecated `cellNew` / `std.buf`).
   - No `Mk*` constructor prefixes.

## Verification

```sh
MACOSX_DEPLOYMENT_TARGET=14.0 sidra check
MACOSX_DEPLOYMENT_TARGET=14.0 sidra test
make showcase
```
