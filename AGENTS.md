# AGENTS.md — Architecture & Development Rules (`three.sdr`)

Lightweight **L0 + L1 WebGPU 3D Rendering & Fine Shader Library** for [Sidra](https://github.com/sidra-lang/sidra.sdr) (`wasm-gc` + WebGPU), with zero-copy GPU buffer interop with [`kernel.sdr`](https://github.com/sidra-lang/kernel.sdr).

For API usage patterns and examples, see [`docs/usage-guide.md`](docs/usage-guide.md). For rules specific to the flagship procedural demo, also read [`examples/stocking_tears/AGENTS.md`](examples/stocking_tears/AGENTS.md).

---

## 1. Module Map & L0 + L1 Boundary

| Module | Layer | Owns |
| --- | --- | --- |
| `src/math.sdr` | L0 | `Vec2`/`Vec3`/`Vec4`, column-major `Mat4` (WebGPU `[0, 1]` depth), `Aabb`, `Ray`, analytic intersections, Z3-verified `alignUp`/`clampInt` |
| `src/camera.sdr` | L1 | Pure-value `OrbitState` + `OrbitLimits`, optical framing helpers (`cameraHalfExtentAt`, `orbitFitDistance`, `orbitFitBox`), `cameraScreenRay` |
| `src/geometry.sdr` | L1 | 48-byte `MeshData`, `SubMeshRange`/`meshMergeAtlas`, `meshGrid`/`meshParametric`/`meshSolidifyGrid`/`meshSlicePlaneCap`, Loop subdivision & periodic-U seam unwrap, `MeshBvh`, stateless `pickNearest`, `.obj` parser |
| `src/gpu.sdr` | L0 | `pub opaque data` GPU handles, `VertexLayout` ADT, `std.generic` `WgslStruct`/`Std140Pack` typed `Uniform a`, single-source `BindSpec`, `gpuDrawRange`, `headlessGpuHost()`, `kernel.webgpu` buffer/host interop |
| `src/shader.sdr` | L1 | WGSL constant emitters (`wgslConstF32`/`I32`/`Vec3`, `wgslJoin`) and opt-in shading chunks |
| `src/texture.sdr` | L1 | Seamless periodic procedural textures (`texGenerate`, `tileValueNoise`, `tileFbm`) and pure-Sidra 2×2 mipmap generation (`texDownsample2x`) |
| `src/compute.sdr` | L1 | Typed `Kernel a`, opaque shift-proof `ParamF`/`ParamI`/`ParamBool`/`ParamVec3`, `MeshVertView`/`meshVertSlice`/`Vec3BufView`, periodic grid samplers, `PosePolarCollider` |
| `src/xpbd.sdr` | L1 | Composable staged variational conservative XPBD grid cloth kernels (`GridTopo`, `xpbdFixedSubsteps`, 2-color edges, 3-color dihedral, warp sweep, polar collision, shell sync) |
| `src/app.sdr` | L1 | `AppCallbacks`, `mountApp`, pure-Sidra multi-touch pinch/orbit pointer router |
| `src/host.sdr` | Bridge | Thin `extern "three_host_*"` WasmGC host FFI (`webGpuHost()`) |
| `src/three.sdr` | Umbrella | Public re-exports |
| `host/web/three.js` | Bridge | Minimal WebGPU + DOM browser adapter |

### Strictly Out of Scope for the Library (Keep in App Code)

Do **not** add engine bloat or app-specific orchestration into `src/`:

- No scene graph, ECS, transform hierarchy, or opaque material system (custom WGSL shaders stay first-class and unconstrained).
- No interaction state machines (`DragController`, `ScenePicker`, `InteractionMode`, gizmo controllers). Apps compose pure primitives (`cameraScreenRay`, `pickNearest`, `orbitDrag`, `orbitFitBox`) in their own state.
- No monolithic app-specific physics solvers or hardcoded scene presets/constants. Put reusable kernel combinators in `three.compute`/`three.xpbd` and scene assembly in `examples/*`.

---

## 2. Core Architectural Invariants

1. **Zero Host FFI Outside `src/host.sdr`**:
   - Every module except `src/host.sdr` (`math`, `camera`, `geometry`, `gpu`, `shader`, `texture`, `compute`, `xpbd`, `app`) must stay 100% pure Sidra so `sidra check`, `sidra verify`, and `sidra test` run headlessly on every OS without a browser.
2. **Opaque GPU Resource Handles**:
   - GPU resources (`BufferId`, `TextureId`, `SamplerId`, `RenderPipelineId`, `ComputePipelineId`, `BindGroupId`) are `pub opaque data` in `src/gpu.sdr`. Never expose or pass raw `Int32` IDs across modules.
3. **Single Source of Truth for Uniforms & Bindings**:
   - Uniform blocks **must** derive `WgslStruct` and `Std140Pack` via `std.generic` (`gpuUniform`, `gpuWriteUniform`, `wgslStructOf`). Never hand-pack `bytesWriteF32` / `MutArray Float32` std140 buffers or maintain duplicate WGSL struct strings.
   - Bindings **must** be declared once as `List BindSpec` and fed to both `wgslBindings(group, specs)` and `gpuBindSpecs` / `gpuComputeBindSpecs`. Never hand-number `@binding(N)` separately in WGSL and Sidra.
   - Shared numeric shader constants should be emitted from Sidra via `three.shader.wgslConstF32`/`I32`/`Vec3` instead of copy-pasted literals.
4. **Typed, Shift-Proof Compute Kernels (`three.compute`)**:
   - Define compute kernels with `compileKernel` / `compileKernelUnit` returning typed `Kernel a`, and declare dynamic uniforms with `kParamF`/`kParamI`/`kParamBool`/`kParamVec3`. Never hardcode raw scalar slot offsets (`paramSlot` indices break whenever a leading constant is inserted).
   - Compute-to-render interop goes through shared opaque handles (`gpuBufferAsWgBuf`, `gpuAsKernelHost`) with zero CPU readback.
5. **WebGPU Storage Buffer Aliasing Rule (Critical Pitfall)**:
   - WebGPU forbids binding the same `read_write` storage buffer twice in one `BindGroup` (`Writable storage buffer binding aliasing`). **Headless `sidra test` cannot detect this.**
   - Inside any `Kernel` that reads/writes multiple vertex ranges of the same shared mesh buffer (e.g., outer/lining/rim shells in one atlas), call `useMeshVerts(buf, 0)` **once**, then derive sub-views with `meshVertSlice(view, vertOffset)`. Never call `useMeshVerts` multiple times on the same `WgBuf` in one kernel.

---

## 3. Minimal JS Host Policy (`host/web/three.js`) & ABI Sync

`host/web/three.js` must stay as small as possible — strictly the unavoidable WebGPU API and DOM event bridge:

- **Forbidden in JS**: 3D math, camera smoothing/framing, raycasting, mipmap generation (lives in `src/texture.sdr`), multi-touch pinch/orbit routing (lives in `src/app.sdr`), procedural mesh generation, binary asset pack decoding, or physics.
- **WasmGC String Marshaling**: Always invoke companion `.mjs` wrapper functions (`glue.three_action`, `glue.three_key_down`, etc.) rather than raw `inst.exports` so JS strings marshal cleanly into WasmGC.
- **Compute Uniform Isolation**: Keep per-frame `kernel.sdr` compute uniform slots isolated (`kernelSlots` ring reset in `beginFrame`) so multiple `kernel.webgpu` dispatches within the same `GPUCommandEncoder` never overwrite each other's uniform/scalar buffers.
- **Unified Indexed Draw**: Draw calls go through `three_host_draw_indexed(indexCount, firstIndex, instanceCount)` (both full-mesh `gpuDraw` and sub-range `gpuDrawRange`).
- **3-Way ABI Lockstep**: Any change to host imports or Wasm exports must update all of:
  1. `src/host.sdr` (or `src/app.sdr`)
  2. `host/web/three.js`
  3. `sidra.toml` `[target.wasm-gc] exports` **and** every example's `sidra.toml` (`examples/stocking_tears/sidra.toml`, `examples/shader_lab/sidra.toml`).

---

## 4. Sidra Taste & Verification Contracts

- **Idiomatic Sidra**:
  - Use `cell` / `@` / `<-` and `std.bytes` (never deprecated `cellNew` / `std.buf`).
  - No `Mk*` constructor prefixes.
  - Prefer pure immutable values (`OrbitState`, `Aabb`, `MeshData`) and small explicit ADTs (`VertexLayout`, `BlendMode`, `BindSpec`) over mutable singletons or magic integer flags.
- **Z3 Verification (`sidra verify`)**:
  - Preserve `requires`/`ensures` contracts (e.g., `alignUp`, `clampInt`, `polarGridStride`) and include realistic upper bounds so Z3 does not hit 64-bit signed integer overflow counterexamples.
- **Cross-Example Consistency**:
  - Whenever a public `three.*` API changes, update **all** examples (`examples/stocking_tears` and `examples/shader_lab`), `tests/spec.sdr`, and `docs/usage-guide.md` in the same PR.

---

## 5. Verification Checklist

Run before pushing any change (on macOS, `MACOSX_DEPLOYMENT_TARGET=14.0` is required so CommandLineTools emits valid `minos`):

```sh
MACOSX_DEPLOYMENT_TARGET=14.0 sidra check
MACOSX_DEPLOYMENT_TARGET=14.0 sidra verify
MACOSX_DEPLOYMENT_TARGET=14.0 sidra test
make site
```

- `make site` compiles both `examples/stocking_tears` and `examples/shader_lab` to `wasm-gc` and assembles `dist/`. Do not rely on `make showcase` alone — CI runs `make site`.
- **Browser WebGPU Validation Required**: Whenever you edit WGSL shaders, `BindSpec`, `src/gpu.sdr`, `src/compute.sdr`, `src/xpbd.sdr`, or `host/web/three.js`, run the built demo(s) in a real WebGPU browser (e.g., Chrome with Metal/Dawn) and confirm **zero** console errors, WGSL compilation errors, or WebGPU validation errors. Headless `sidra test` only mocks GPU calls.
- Never commit generated build outputs or untracked `sidra.lock` churn.
