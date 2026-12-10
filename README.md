# three.sdr

**Live Homepage & Interactive WebGPU Demos:** https://sidra-lang.github.io/three.sdr/

Lightweight **L0 + L1 WebGPU 3D Rendering & Fine Shader Library** for [Sidra](https://github.com/sidra-lang/sidra.sdr), compiling pure `.sdr` 3D apps to **WebAssembly GC (`wasm-gc`) + WebGPU** with **zero-copy GPU buffer interop** with [`kernel.sdr`](https://github.com/sidra-lang/kernel.sdr).

- **Usage Guide (setup, conventions, compute interop, testing):** [`docs/usage-guide.md`](docs/usage-guide.md)
- **Architecture & Agent Development Rules:** [`AGENTS.md`](AGENTS.md)

---

## Architecture

| Module | Responsibility |
| --- | --- |
| `three.math` | Pure-Sidra 3D math (`Vec2`/`Vec3`/`Vec4`, column-major `Mat4` with WebGPU `[0, 1]` depth projection, `Aabb`, `Ray`, Möller–Trumbore triangle/plane/sphere/AABB intersection, Z3-verified `alignUp`/`clampInt`) |
| `three.camera` | Pure-value `OrbitState` + configurable `OrbitLimits`, optical projection helpers (`cameraHalfExtentAt`, `orbitFitDistance`, `orbitFitBox`), and screen-to-world unprojection rays |
| `three.geometry` | Standard 48-byte interleaved `MeshData`, `SubMeshRange`/`meshMergeAtlas`, `meshGrid`/`meshParametric`/`meshSphere`/`meshPlane`, `meshSolidifyGrid`, `meshSlicePlaneCap`, Loop subdivision & periodic-U seam unwrapping, spatial nearest-neighbor matching, Wavefront `.obj` parser, `MeshBvh` raycasting, and stateless `pickNearest` |
| `three.gpu` | `pub opaque data` GPU handles, `VertexLayout` ADT, zero-macro `std.generic` `WgslStruct`/`Std140Pack` typed `Uniform a`, single-source-of-truth `BindSpec` (`wgslBindings` + `gpuBindSpecs`), `gpuDrawRange`, `headlessGpuHost()`, and zero-copy `kernel.webgpu` interop |
| `three.shader` | Lightweight WGSL constant emitters (`wgslConstF32`/`I32`/`Vec3`, `wgslJoin`) and opt-in shading chunks (`chunkStandardVsIn`, `chunkAcesToneMap`, `chunkValueNoise`, `chunkOrenNayar`, `chunkGgxNdf`) |
| `three.texture` | Pure-Sidra seamless periodic procedural texture combinators (`texGenerate`, `tileValueNoise`, `tileFbm`) and pure-Sidra 2×2 mipmap chain generation (`texDownsample2x`) |
| `three.compute` | Typed `Kernel a` & opaque shift-proof `ParamF`/`ParamI`/`ParamBool`/`ParamVec3`, zero-copy `MeshVertView`/`meshVertSlice`/`Vec3BufView`, periodic 2D grid samplers, and GPU-baked `PosePolarCollider` |
| `three.xpbd` | Staged conservative variational small-step XPBD grid cloth combinators (2-color symmetric edges, 3-color signed dihedral bending, inextensible warp sweep + LRA, polar collision + Coulomb friction, synchronized 3D shell normals/lining/rim) |
| `three.host` | Thin `extern "three_host_*"` WasmGC host ABI (`webGpuHost()`) |
| `three.app` | Interactive 3D app lifecycle (`AppCallbacks`, `mountApp`) & pure-Sidra multi-touch pinch/orbit pointer router |
| `host/web/three.js` | Minimal WebGPU + DOM browser bridge (4x MSAA + `depth24plus`, shared `GPUBuffer` table across `three.sdr` & `kernel.sdr`, raw event forwarding; zero 3D math, mipmap filtering, multi-touch math, or asset decoding in JS) |

---

## Quick Start

```sh
# 1. Pure-Sidra typecheck, Z3 formal verification, and headless tests
MACOSX_DEPLOYMENT_TARGET=14.0 sidra check
MACOSX_DEPLOYMENT_TARGET=14.0 sidra verify
MACOSX_DEPLOYMENT_TARGET=14.0 sidra test

# 2. Build & serve individual WebGPU demos
make showcase       # builds examples/stocking_tears/build/web
make serve          # serves stocking_tears on http://127.0.0.1:8742
make shader_lab     # builds examples/shader_lab/build/web

# 3. Build & serve the full showcase site (all demos + dist/)
make site
make serve-site     # serves dist/ on http://127.0.0.1:8743
```

---

## Minimal Pattern (`sidra.toml` + `main.sdr`)

Define uniforms once with `WgslStruct` + `Std140Pack`, declare bindings once with `BindSpec`, and drive frames inside `gpuFrame` / `gpuRenderPass`:

```sidra
use three.math.{Mat4, Vec4, vec3, vec4, mat4Identity}
use three.camera.{OrbitState, orbitStateNew, orbitStep, cameraPosition, cameraViewProjMatrix}
use three.geometry.meshSphere
use three.gpu.{
    WgslStruct, Std140Pack, BindUniform, RenderPipelineDesc, renderPipelineDefaults,
    gpuUniform, gpuWriteUniform, uniformBufId, wgslStructOf, wgslBindings,
    gpuUploadMesh, gpuCreateRenderPipeline, gpuBindSpecs, gpuFrame, gpuRenderPass, gpuDraw
}
use three.shader.{wgslJoin, chunkStandardVsIn}

data FrameUniforms : WgslStruct, Std140Pack {
    vp: Mat4,
    eye: Vec4,
}

// 1. Upload mesh + typed uniform buffer
let mesh = gpuUploadMesh(host, meshSphere(0.8, 48, 24), false);
let initU = FrameUniforms { vp: mat4Identity(), eye: vec4(0.0, 0.0, 3.0, 1.0) };
let uBuf = gpuUniform(host, initU);

// 2. Single source of truth for WGSL @binding(N) and WebGPU BindGroup
let specs = [BindUniform(0, "u", "FrameUniforms", uniformBufId(uBuf))];
let wgsl = wgslJoin([wgslStructOf(initU), wgslBindings(0, specs), chunkStandardVsIn(), myShaderBody]);
let pipe = gpuCreateRenderPipeline(host, renderPipelineDefaults("sphere", wgsl));
let bg = gpuBindSpecs(host, pipe, 0, specs);

// 3. Per-frame render
gpuWriteUniform(host, uBuf, FrameUniforms { vp: cameraViewProjMatrix(cam), eye: ... });
gpuFrame(host, () ->
    gpuRenderPass(host, 0.06, 0.07, 0.09, 1.0, () -> gpuDraw(host, pipe, bg, mesh))
)
```

See [`docs/usage-guide.md`](docs/usage-guide.md) for the complete `sidra.toml`, `index.html`, `mountApp` lifecycle, zero-copy `three.compute` + `kernel.sdr` guide, BVH picking, and headless testing.

---

## Conventions at a Glance

- **Coordinate System**: Right-handed Y-up; WebGPU `[0, 1]` NDC depth; column-major `Mat4` matching WGSL `mat4x4<f32>`.
- **Standard Vertex Format (`StandardMesh`)**: 48 bytes / 12 `f32` per vertex — `pos: vec3<f32>` (`@location(0)`), `nrm: vec3<f32>` (`@location(1)`), `uv: vec2<f32>` (`@location(2)`), `tan: vec4<f32>` (`@location(3)`).
- **Zero-Copy Compute**: Pass `storage = true` to `gpuUploadMesh(host, data, true)` and wrap `mesh.vertexBuf` with `gpuBufferAsWgBuf` to deform vertices in place on the GPU before `gpuRenderPass`.

---

## Examples & Showcase Site

- **`examples/shader_lab/`** — Minimal reference app (~415 LOC): procedural fluted `(3,2)` torus-knot (`meshParametric`), real-time zero-copy `three.compute.Kernel` vertex/normal wave deformation, 4 interactive shader modes, and clean `mountApp` wiring. **Start here when building a new app.**
- **`examples/stocking_tears/`** — Full-scale procedural WebGPU showcase: Loop-subdivided 4-pose articulated mannequin, `SubMeshRange` atlas rendering, GPU-baked `PosePolarCollider`, staged variational small-step (`h = 1/360 s`) `three.xpbd` pleated skirt cloth simulation, and 20D nylon elastic pull/tear compute kernels.
- **`site/`** — Landing page and demo gallery deployed to GitHub Pages via `make site` (`.github/workflows/pages.yml`).
