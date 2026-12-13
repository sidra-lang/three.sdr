# three.sdr

**Live Homepage & Interactive WebGPU Demos:** https://sidra-lang.github.io/three.sdr/

Lightweight **Cross-Platform L0 + L1 3D Rendering & Fine Shader Library** for [Sidra](https://github.com/sidra-lang/sidra.sdr), compiling a single pure `.sdr` 3D app (geometry, typed render shaders, GPU compute physics) to **Web (WasmGC + WebGPU)** and **macOS & iOS (Zero-C Native Apple Metal)**, plus zero-dependency **binary SPIR-V 1.3** codegen, with zero-copy GPU buffer interop with [`kernel.sdr`](https://github.com/sidra-lang/kernel.sdr).

- **Usage Guide (setup, conventions, compute interop, testing):** [`docs/usage-guide.md`](docs/usage-guide.md)
- **Architecture & Agent Development Rules:** [`AGENTS.md`](AGENTS.md)

---

## Architecture

| Module | Responsibility |
| --- | --- |
| `three.math` | Pure-Sidra 3D math (`Vec2`/`Vec3`/`Vec4`, column-major `Mat4` with WebGPU `[0, 1]` depth projection, `Aabb`, `Ray`, analytic triangle/plane/sphere/AABB intersection, Z3-verified `alignUp`/`clampInt`) |
| `three.camera` | Pure-value `OrbitState` + configurable `OrbitLimits`, optical projection helpers (`cameraHalfExtentAt`, `orbitFitDistance`, `orbitFitBox`), and screen-to-world unprojection rays |
| `three.geometry` | Standard 48-byte interleaved `MeshData`, `SubMeshRange`/`meshMergeAtlas`, `meshGrid`/`meshParametric`/`meshSphere`/`meshPlane`, `meshSolidifyGrid`, `meshSlicePlaneCap`, Loop subdivision & periodic-U seam unwrapping, spatial nearest-neighbor matching, triangle graph coloring, and Wavefront `.obj` parser |
| `three.bvh` | Surface-Area-Heuristic `MeshBvh` builder, raycasting (`meshRaycast`, `bvhRaycast`), and stateless tagged `pickNearest` |
| `three.fracture` | Dynamic `FractureMesh` topological vertex splitting, conformal Red-Green local refinement, plane-partition slicing, geodesic Dijkstra isolation, and rim/boundary traction |
| `three.gpu` | `pub opaque data` GPU handles, `GpuBackend`, `ShaderSource` (`ShaderIr`/`ShaderWgsl`/`ShaderMsl`), `VertexLayout` ADT, `std.generic` `ShaderStruct` + `Std140Pack` typed `Uniform a`, `BindEntry`/`gpuBindGroup`, `gpuDrawRange`, `headlessGpuHost()`, and `kernel.webgpu` interop |
| `three.shader_ir` | Pure-Sidra typed render shader eDSL & SSA IR (`compileShader`, `ShaderStruct`, Open-Concept `SF`/`S2`/`S3`/`S4`/`SM4` math, typed varyings, `sSample2D`/`sFwidth`/`sDiscard`, pure shading library) |
| `three.codegen_*` | Shared text emitter (`codegen_text`) + three zero-dependency pure-Sidra shader backends: `codegen_wgsl` (WebGPU), `codegen_msl` (Apple Metal with std140-exact `packed_float3`), and `codegen_spirv` (binary SPIR-V 1.3 Vertex/Fragment/Compute) |
| `three.texture` | Pure-Sidra seamless periodic procedural texture combinators (`texGenerate`, `tileValueNoise`, `tileFbm`) and pure-Sidra 2×2 mipmap chain generation (`texDownsample2x`) |
| `three.compute` | Multi-backend typed `Kernel a` (`KernelIR` -> WGSL / MSL / SPIR-V), shift-proof opaque `Param*` handles, Z3-verified `workgroupCount`, and `MeshVertView`/`meshVertSlice`/`Vec3BufView` |
| `three.xpbd` | Staged conservative variational small-step XPBD grid cloth & seam velocity combinators (2-color symmetric edges, 3-color signed dihedral bending, inextensible warp sweep + LRA, Coulomb friction) |
| `three.app` | Platform-agnostic `AppCallbacks` / `mountApp` lifecycle & pure-Sidra multi-touch pinch/orbit router |
| `three.host*` | Opt-in platform hosts: `host` + `host/web/three.js` (~680-LOC WebGPU bridge), `host_metal` + `host_macos` + `host_ios` (Zero-C Apple Metal) |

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

## Minimal Pattern (`sidra.toml` + `scene.sdr`)

Define uniforms once with `ShaderStruct` + `Std140Pack`, write typed shaders with `three.shader_ir`, bind resources with `gpuBindGroup`, and drive frames inside `gpuFrame` / `gpuRenderPass`:

```sidra
use three.math.{Mat4, Vec4, vec3, vec4, mat4Identity}
use three.camera.{orbitStateNew, orbitStep, cameraPosition, cameraViewProjMatrix}
use three.geometry.meshSphere
use three.gpu.{
    Std140Pack, BindBuffer, renderPipelineIr,
    gpuUniform, gpuWriteUniform, uniformBufId, gpuBindGroup,
    gpuUploadMesh, gpuCreateRenderPipeline, gpuFrame, gpuRenderPass, gpuDraw
}
use three.shader_ir.{
    ShaderStruct, compileShader, sUniform, sStdVertIn, sFieldM4,
    sVary3, sWriteVary3, sReadVary3, sNorm3, s3, sVec4From3F, sAcesToneMap
}

data FrameUniforms : ShaderStruct, Std140Pack {
    vp: Mat4,
    eye: Vec4,
}

// 1. Upload mesh + typed uniform buffer
let mesh = gpuUploadMesh(host, meshSphere(0.8, 48, 24), false);
let initU = FrameUniforms { vp: mat4Identity(), eye: vec4(0.0, 0.0, 3.0, 1.0) };
let uBuf = gpuUniform(host, initU);

// 2. Typed pure-Sidra shader -> compiles identically to WGSL, MSL, and SPIR-V
let prog = compileShader("sphere", () -> {
    let u = sUniform(0, "u", initU);
    let vNrm = sVary3("wNrm");
    (
        () -> {
            let inp = sStdVertIn();
            sWriteVary3(vNrm, inp.nrm);
            sFieldM4(u, "vp") * sVec4From3F(inp.pos, 1.0)
        },
        () -> {
            let n = sNorm3(sReadVary3(vNrm));
            sVec4From3F(sAcesToneMap(n * 0.5 + s3(0.5, 0.5, 0.5)), 1.0)
        }
    )
});
let pipe = gpuCreateRenderPipeline(host, renderPipelineIr("sphere", prog));
let bg = gpuBindGroup(host, pipe, 0, [BindBuffer(0, uniformBufId(uBuf))]);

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

- **`examples/shader_lab/`** — Minimal reference app (~395 LOC): procedural fluted `(3,2)` torus-knot (`meshParametric`), real-time zero-copy `three.compute.Kernel` vertex/normal wave deformation, 4 interactive shader modes, and dual-target WebGPU + Zero-C macOS Metal entrypoints. **Start here when building a new app.**
- **`examples/stocking_tears/`** — Full-scale procedural WebGPU & Metal showcase: Loop-subdivided 4-pose articulated legs/hips, `SubMeshRange` atlas rendering, staged variational small-step (`h = 1/360 s`) `three.xpbd` pleated skirt cloth simulation, and 50D orthotropic knit elastane FEM + topological `three.fracture` tearing.
- **`site/`** — Landing page and demo gallery deployed to GitHub Pages via `make site` (`.github/workflows/pages.yml`).
