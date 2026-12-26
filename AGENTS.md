# AGENTS.md — Architecture & Development Rules (`three.sdr`)

Lightweight **Cross-Platform L0 + L1 3D Rendering & Fine Shader Library** for [Sidra](https://github.com/sidra-lang/sidra.sdr) (`wasm-gc` + WebGPU, Zero-C Apple Metal, binary SPIR-V 1.3), with zero-copy GPU buffer interop with [`kernel.sdr`](https://github.com/sidra-lang/kernel.sdr).

For API usage patterns and examples, see [`docs/usage-guide.md`](docs/usage-guide.md). For rules specific to the flagship procedural demo, also read [`examples/stocking_tears/AGENTS.md`](examples/stocking_tears/AGENTS.md).

---

## 1. Module Map & L0 + L1 Boundary

| Module | Layer | Owns |
| --- | --- | --- |
| `src/math.sdr` | L0 | `Vec2`/`Vec3`/`Vec4`, column-major `Mat4` (WebGPU `[0, 1]` depth), `Aabb`, `Ray`, analytic intersections, Z3-verified `alignUp`/`clampInt` |
| `src/camera.sdr` | L1 | Pure-value `OrbitState` + `OrbitLimits`, optical framing helpers (`cameraHalfExtentAt`, `orbitFitDistance`, `orbitFitBox`), `cameraScreenRay` |
| `src/geometry.sdr` | L1 | 48-byte `MeshData`, `SubMeshRange`/`meshMergeAtlas`, `meshGrid`/`meshParametric`/`meshSphere`/`meshPlane`, Loop subdivision (`loopPlanBuild`/`loopSubdivideChannels`), `meshSpatialNearest`, `meshColorTriangles`, `.obj` parser |
| `src/bvh.sdr` | L1 | SAH `MeshBvh`, `meshRaycast`, `bvhRaycast`, stateless `PickCandidate`/`pickNearest` |
| `src/gpu.sdr` | L0 | `pub opaque data` GPU handles, `GpuBackend`, `ShaderSource` (`ShaderIr`/`ShaderWgsl`/`ShaderMsl`), `VertexLayout` ADT, `std.generic` `ShaderStruct` + `Std140Pack` typed `Uniform a`, `BindEntry`/`gpuBindGroup`, `gpuDrawRange`, `headlessGpuHost()`, `kernel.webgpu` buffer interop |
| `src/shader_ir.sdr` | L1 | Pure-Sidra typed render shader eDSL & structured SSA IR (`compileShader`, `ShaderStruct`, Open-Concept `SF`/`S2`/`S3`/`S4`/`SM4`/`SI` ops, lexically-scoped `SVary1..4`, `sSample2D`/`sFwidth`/`sDiscard`, pure shading helpers) |
| `src/codegen_text.sdr` | L1 | Shared parameterized text-shader IR emitter (`TextShaderTarget`, `emitTextStmts`) used by WGSL and MSL backends |
| `src/codegen_wgsl.sdr` | L1 | Lowers `ShaderProgram` IR -> WebGPU WGSL (`vs_main` + `fs_main`) |
| `src/codegen_msl.sdr` | L1 | Lowers `ShaderProgram` IR -> Apple Metal MSL 2.4+ with std140-exact `packed_float3` layout |
| `src/codegen_spirv.sdr` | L1 | Zero-dependency binary SPIR-V 1.3 emitter for `ShaderProgram` (Vertex/Fragment) and `KernelIR` (Compute) |
| `src/texture.sdr` | L1 | Seamless periodic procedural textures (`texGenerate`, `tileValueNoise`, `tileFbm`) and pure-Sidra 2×2 mipmap generation (`texDownsample2x`) |
| `src/compute.sdr` | L1 | Multi-backend typed `Kernel a` (`KernelIR` -> WGSL / MSL / SPIR-V), opaque shift-proof `Param*` handles, Z3-verified `workgroupCount`, `MeshVertView`/`meshVertSlice`/`Vec3BufView` |
| `src/scatter.sdr` | L1 | Sparse row uploads for 32-bit storage buffers, coalesced fallback and staging lifetime |
| `src/spatial.sdr` | L1 | GPU exclusive prefix scans and periodic uniform-grid broad phase over packed 3D AABBs |
| `src/app.sdr` | L1 | `AppCallbacks`, `mountApp`, pure-Sidra multi-touch pinch/orbit pointer router |
| `src/host.sdr` | Bridge | Thin private `extern "three_host_*"` WasmGC WebGPU host FFI (`webGpuHost()`, opt-in) |
| `src/host_metal.sdr` | Bridge | Zero-C ARM64 `objc_msgSend` Apple Metal GPU host shared by macOS & iOS (`metalOffscreenHost`, `metalLayerHost`, `metalSavePpm`, opt-in) |
| `src/host_macos.sdr` | Bridge | Zero-C AppKit `NSWindow` + `CAMetalLayer` 60 FPS runner (`runMacosWindow`, opt-in) |
| `src/host_ios.sdr` | Bridge | Zero-C UIKit `CAMetalLayer` touch/display adapter (`attachIosMetalLayer`, opt-in) |
| `src/three.sdr` | Umbrella | Public pure-Sidra re-exports (never imports `host*` modules) |
| `host/web/three.js` | Bridge | Minimal WebGPU + DOM browser adapter |

### Strictly Out of Scope for the Library (Keep in App Code)

Do **not** add engine bloat or app-specific orchestration into `src/`:

- No scene graph, ECS, transform hierarchy, or opaque material system (typed shaders stay first-class and unconstrained).
- No interaction state machines (`DragController`, `ScenePicker`, `InteractionMode`, gizmo controllers). Apps compose pure primitives (`cameraScreenRay`, `pickNearest`, `orbitDrag`, `orbitFitBox`) in their own state.
- No domain-specific physics solvers (XPBD cloth, membrane fracture, mannequin colliders), shell/garment conventions, or hardcoded scene presets/constants. Keep `src/` strictly L0+L1 graphics/compute primitives and put domain simulation & scene assembly in `examples/*`.

---

## 2. Core Architectural Invariants

1. **Zero Host FFI in Core Modules (`src/three.sdr` Umbrella)**:
   - Every core module (`math`, `camera`, `geometry`, `bvh`, `gpu`, `shader_ir`, `codegen_text`, `codegen_wgsl`, `codegen_msl`, `codegen_spirv`, `texture`, `compute`, `scatter`, `spatial`, `app`) must stay 100% pure Sidra with zero FFI.
   - All platform hosts (`host`, `host_metal`, `host_macos`, `host_ios`) are **opt-in modules never imported by `src/three.sdr`**, so `wasm-gc` never sees `objc_msgSend`, Linux never links Metal, and `sidra check`/`verify`/`test` run headlessly on every OS.
   - Multi-platform apps keep shared logic in `src/` (importing zero `three.host*`) and place thin platform entrypoints in `web/main.sdr` and `native/main_macos.sdr`.
2. **Opaque GPU Resource Handles**:
   - GPU resources (`BufferId`, `TextureId`, `SamplerId`, `RenderPipelineId`, `BindGroupId`) are `pub opaque data` in `src/gpu.sdr`. Never expose or pass raw `Int32` IDs across modules.
3. **Cross-Platform Typed Shader IR First (Single Source of Truth)**:
   - Write render shaders in `three.shader_ir` (`compileShader`, `ShaderStruct`, `renderPipelineIr`) so one pure-Sidra program typechecks under `sidra check` and compiles identically to WGSL (WebGPU), MSL (Apple Metal with std140-exact `packed_float3`), and binary SPIR-V 1.3.
   - Select render and compute compilers at host construction via `compileShaderIr` and `compileKernelIr`. Keep backend selection out of the shared dispatch path so each web bundle reaches only WGSL.
   - Keep `ShaderWgsl`/`ShaderMsl` strictly as opt-in raw escape hatches.
   - Uniform blocks **must** derive `ShaderStruct` and `Std140Pack` via `std.generic` (`gpuUniform`, `gpuWriteUniform`). Never hand-pack std140 buffers.
   - Bindings use `List BindEntry` (`BindBuffer`, `BindTexture`, `BindSampler`) via `gpuBindGroup` matching the binding indices declared in `compileShader` — and MSL/Metal maps vertex buffer to `buffer(0)` and uniform/storage binding `b` to `buffer(b + 1)`.
4. **Typed, Shift-Proof Compute Kernels (`three.compute`)**:
   - Define compute kernels with `compileKernel` / `compileKernelUnit` returning typed `Kernel a`, and declare dynamic uniforms with `kParamF`/`kParamI`/`kParamBool`/`kParamVec3`. Never hardcode raw scalar slot offsets (`paramSlot` indices break whenever a leading constant is inserted).
   - Compute-to-render interop goes through shared opaque handles (`gpuBufferAsWgBuf`) with zero CPU readback.
5. **WebGPU Storage Buffer Aliasing Rule (Critical Pitfall)**:
   - WebGPU forbids binding the same `read_write` storage buffer twice in one `BindGroup` (`Writable storage buffer binding aliasing`). **Headless `sidra test` cannot detect this.**
   - Inside any `Kernel` that reads/writes multiple vertex ranges of the same shared mesh buffer (e.g., outer/lining/rim shells in one atlas), call `useMeshVerts(buf, 0)` **once**, then derive sub-views with `meshVertSlice(view, vertOffset)`. Never call `useMeshVerts` multiple times on the same `WgBuf` in one kernel.

---

## 3. Minimal JS Host Policy (`host/web/three.js`) & ABI Sync

`host/web/three.js` must stay as small as possible — strictly the unavoidable WebGPU API and DOM event bridge:

- **Forbidden in JS**: 3D math, camera smoothing/framing, raycasting, mipmap generation (lives in `src/texture.sdr`), multi-touch pinch/orbit routing (lives in `src/app.sdr`), procedural mesh generation, binary asset pack decoding, or physics.
- **WasmGC String Marshaling**: Always invoke companion `.mjs` wrapper functions (`glue.three_action`, `glue.three_key_down`, etc.) rather than raw `inst.exports` so JS strings marshal cleanly into WasmGC.
- **Compute Uniform Isolation**: Keep per-frame `kernel.sdr` compute uniform slots isolated (`kernelSlots` ring reset in `beginFrame`) so multiple `kernel.webgpu` dispatches within the same `GPUCommandEncoder` never overwrite each other's uniform/scalar buffers.
- **Unified Indexed Draw**: Direct draws go through `three_host_draw_indexed(indexCount, firstIndex, instanceCount)` (full meshes, ranges and instancing). Indirect draws use `three_host_draw_indexed_indirect`.
- **3-Way ABI Lockstep**: Any change to host imports or Wasm exports must update all of:
  1. `src/host.sdr` (or `src/app.sdr`)
  2. `host/web/three.js`
  3. `sidra.toml` `[target.wasm-gc] exports` **and** every example's `sidra.toml` (`examples/stocking_tears/sidra.toml`, `examples/shader_lab/sidra.toml`).

---

## 4. Sidra Taste & Verification Contracts

- **Idiomatic Sidra**:
  - Use `cell` / `@` / `<-` and `std.bytes` (never deprecated `cellNew` / `std.buf`).
  - No `Mk*` constructor prefixes.
  - Prefer pure immutable values (`OrbitState`, `Aabb`, `MeshData`) and small explicit ADTs (`VertexLayout`, `BlendMode`, `BindEntry`) over mutable singletons or magic integer flags.
- **Z3 Verification (`sidra verify`)**:
  - Preserve `requires`/`ensures` contracts (`alignUp`, `clampInt`, `workgroupCount`) and include realistic upper bounds so Z3 does not hit 64-bit signed integer overflow counterexamples.
- **Cross-Example Consistency**:
  - Whenever a public `three.*` API changes, update **all** examples (`examples/stocking_tears` and `examples/shader_lab`), `tests/spec.sdr`, and `docs/usage-guide.md` in the same PR.

---

## 5. Verification Checklist

Run before pushing any change (on macOS, `MACOSX_DEPLOYMENT_TARGET=14.0` is required so CommandLineTools emits valid `minos`):

```sh
MACOSX_DEPLOYMENT_TARGET=14.0 sidra check
MACOSX_DEPLOYMENT_TARGET=14.0 make verify
MACOSX_DEPLOYMENT_TARGET=14.0 sidra test
make site
```

- `make site` compiles both `examples/stocking_tears` and `examples/shader_lab` to `wasm-gc` and assembles `dist/`. Do not rely on `make showcase` alone — CI runs `make site`.
- **Browser WebGPU Validation Required**: Whenever you edit `shader_ir`/codegen, `src/gpu.sdr`, `src/compute.sdr`, or `host/web/three.js`, run the built demo(s) in a real WebGPU browser (e.g., Chrome with Metal/Dawn) and confirm **zero** console errors, WGSL compilation errors, or WebGPU validation errors. Headless `sidra test` only mocks GPU calls.
- Never commit generated build outputs or `sidra.lock` files.

## 纯 Sidra 工程铁律

- **纯 Sidra 铁律**：本仓库业务逻辑一律用纯 Sidra（`.sdr`）编写，只允许最小平台宿主胶水（如系统/Web/Metal/Audio API 桥接）；严禁绕道用 TS/JS/Swift/Python 等写业务逻辑。若 Sidra 语言或标准库对目标平台支持不足，优先补齐 Sidra 自身能力而非在下游绕道。
- **Verify 规范**：可判定不变量优先用 `sidra verify`（`verified def`）覆盖并接入热路径单一事实来源；严禁手写脱离生产迁移函数的独立纸面 `*_protocol.sdr` 模型。
