# three.sdr

**Live Homepage & Interactive WebGPU Demos:** https://sidra-lang.github.io/three.sdr/

Lightweight **Cross-Platform L0 + L1 3D Rendering & Fine Shader Library** for [Sidra](https://github.com/sidra-lang/sidra.sdr), compiling a single pure `.sdr` 3D app (geometry, typed render shaders, GPU compute physics) to **Web (WasmGC + WebGPU)**, **macOS & iOS (Zero-C Native Apple Metal)**, and **Linux / Windows / Android (Binary SPIR-V + Vulkan)** with zero-copy GPU buffer interop with [`kernel.sdr`](https://github.com/sidra-lang/kernel.sdr).

- **Usage Guide (setup, conventions, compute interop, testing):** [`docs/usage-guide.md`](docs/usage-guide.md)
- **Architecture & Agent Development Rules:** [`AGENTS.md`](AGENTS.md)

---

## Architecture

| Module | Responsibility |
| --- | --- |
| `three.math` | Pure-Sidra 3D math (`Vec2`/`Vec3`/`Vec4`, column-major `Mat4` with WebGPU `[0, 1]` depth projection, `Aabb`, `Ray`, Möller–Trumbore triangle/plane/sphere/AABB intersection, Z3-verified `alignUp`/`clampInt`) |
| `three.camera` | Pure-value `OrbitState` + configurable `OrbitLimits`, optical projection helpers (`cameraHalfExtentAt`, `orbitFitDistance`, `orbitFitBox`), and screen-to-world unprojection rays |
| `three.geometry` | Standard 48-byte interleaved `MeshData`, `SubMeshRange`/`meshMergeAtlas`, `meshGrid`/`meshParametric`/`meshSphere`/`meshPlane`, `meshSolidifyGrid`, `meshSlicePlaneCap`, Loop subdivision & periodic-U seam unwrapping, spatial nearest-neighbor matching, Wavefront `.obj` parser, `MeshBvh` raycasting, and stateless `pickNearest` |
| `three.gpu` | `pub opaque data` GPU handles, `GpuBackend`, `ShaderSource` (`ShaderIr`/`ShaderWgsl`/`ShaderMsl`), `VertexLayout` ADT, `std.generic` `WgslStruct`/`Std140Pack` typed `Uniform a`, `BindSpec`, `gpuDrawRange`, `headlessGpuHost()`, `kernel.webgpu` interop |
| `three.shader_ir` | Pure-Sidra typed render shader eDSL & SSA IR (`compileShader`, `ShaderStruct`, Open-Concept `SF`/`S2`/`S3`/`S4`/`SM4` math, typed varyings, `sSample2D`/`sFwidth`/`sDiscard`, pure shading library) |
| `three.codegen_*` | Three zero-dependency pure-Sidra shader backends: `codegen_wgsl` (WebGPU), `codegen_msl` (Apple Metal with std140-exact `packed_float3`), `codegen_spirv` (binary SPIR-V 1.3 Vertex/Fragment/Compute) |
| `three.texture` | Pure-Sidra seamless periodic procedural texture combinators (`texGenerate`, `tileValueNoise`, `tileFbm`) and pure-Sidra 2×2 mipmap chain generation (`texDownsample2x`) |
| `three.compute` | Multi-backend typed `Kernel a` (`KernelIR` -> WGSL / MSL / SPIR-V), shift-proof opaque `Param*` handles, `MeshVertView`/`meshVertSlice`/`Vec3BufView`, and GPU-baked `PosePolarCollider` |
| `three.xpbd` | Staged conservative variational small-step XPBD grid cloth combinators (2-color symmetric edges, 3-color signed dihedral bending, inextensible warp sweep + LRA, polar collision, 3D shell sync) |
| `three.app` | Platform-agnostic `AppCallbacks` / `mountApp` lifecycle & pure-Sidra multi-touch pinch/orbit router |
| `three.host*` | Opt-in platform hosts: `host` + `host/web/three.js` (497-LOC WebGPU), `host_metal` + `host_macos` + `host_ios` (Zero-C Apple Metal), `host_vulkan` (`dlOpen` Vulkan + SPIR-V) |

---

## Quick Start

```sh
# 1. Pure-Sidra typecheck, Z3 formal verification, and headless tests
MACOSX_DEPLOYMENT_TARGET=14.0 sidra check
MACOSX_DEPLOYMENT_TARGET=14.0 sidra verify
MACOSX_DEPLOYMENT_TARGET=14.0 sidra test

# 2. Build & run demos on WebGPU (WasmGC) OR Native macOS Apple Metal (Zero-C)
make showcase           # builds examples/stocking_tears/build/web
make serve              # serves stocking_tears on http://127.0.0.1:8742
make shader_lab         # builds examples/shader_lab/build/web
make shader_lab-metal   # builds native ARM64 macOS Metal app (zero C/WGSL/MSL strings)
make stocking-metal     # builds native ARM64 macOS Metal Stocking Tears app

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
