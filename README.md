# three.sdr

**Live Homepage & Interactive WebGPU Demos:** https://sidra-lang.github.io/three.sdr/

Lightweight **L0 + L1 WebGPU 3D Rendering & Fine Shader Library** for [Sidra](https://github.com/sidra-lang/sidra.sdr), compiling pure `.sdr` 3D apps to **WebAssembly GC (`wasm-gc`) + WebGPU** with **zero-copy GPU buffer interop** with [`kernel.sdr`](https://github.com/sidra-lang/kernel.sdr).

## Architecture

| Module | Responsibility |
| --- | --- |
| `three.math` | Pure-Sidra 3D math (`Vec2`/`Vec3`/`Vec4`, column-major `Mat4` with WebGPU `[0, 1]` depth projection, `Aabb`, `Ray`, Möller–Trumbore triangle/plane/sphere/AABB intersection, verified `alignUp`/`clampInt`) |
| `three.camera` | Pure-value `OrbitState` + configurable `OrbitLimits`, optical projection helpers (`cameraHalfExtentAt`, `orbitFitBox`), and screen-to-world unprojection rays |
| `three.geometry` | Standard 48-byte interleaved `MeshData`, `SubMeshRange` / `meshMergeAtlas`, `meshGrid`, `meshSolidifyGrid`, `meshSlicePlaneCap`, Loop subdivision & periodic-U seam unwrapping, spatial nearest-neighbor matching, Wavefront `.obj` parser, `MeshBvh` raycasting, and stateless `pickNearest` |
| `three.gpu` | `pub opaque data` GPU handles, `VertexLayout` ADT, zero-macro `std.generic` `WgslStruct`/`Std140Pack` typed `Uniform a`, single-source-of-truth `BindSpec` (`wgslBindings` + `gpuBindSpecs`), `gpuDrawRange`, `headlessGpuHost()`, and zero-copy `kernel.webgpu` interop |
| `three.shader` | Lightweight WGSL constant emitters (`wgslConstF32`/`I32`/`Vec3`, `wgslJoin`) and opt-in shading chunks (ACES, value noise/fBM, Oren-Nayar, GGX) |
| `three.texture` | Pure-Sidra seamless periodic procedural texture combinators (`texGenerate`, `tileValueNoise`, `tileFbm`) and pure-Sidra 2×2 mipmap chain generation (`texDownsample2x`) |
| `three.compute` | Typed `Kernel a` & opaque shift-proof `ParamF`/`ParamI`/`ParamBool`/`ParamVec3`, zero-copy `MeshVertView` / `meshVertSlice` / `Vec3BufView`, periodic 2D grid samplers, and GPU-baked `PosePolarCollider` |
| `three.xpbd` | Staged conservative variational small-step XPBD grid cloth combinators (2-color symmetric edges, 3-color signed dihedral bending, inextensible warp sweep + LRA, polar collision + Coulomb friction, synchronized 3D shell normals/lining/rim) |
| `three.host` | Thin `extern "three_host_*"` WasmGC host ABI (`webGpuHost()`) |
| `three.app` | Interactive 3D app lifecycle & pure-Sidra multi-touch pinch/orbit pointer router |
| `host/web/three.js` | Minimal WebGPU + DOM browser bridge (4x MSAA + `depth24plus`, shared `GPUBuffer` table across `three.sdr` & `kernel.sdr`, raw event forwarding; zero 3D math, mipmap filtering, multi-touch math, or asset decoding in JS) |

## Quick Start

```sh
# Run pure-Sidra typecheck, Z3 verification, and headless tests
MACOSX_DEPLOYMENT_TARGET=14.0 sidra check
MACOSX_DEPLOYMENT_TARGET=14.0 sidra verify
MACOSX_DEPLOYMENT_TARGET=14.0 sidra test

# Build & serve the interactive WebGPU Stocking Tears showcase
make showcase
```

## Showcase (`examples/stocking_tears/`)

Demonstrates the complete `three.sdr` + `kernel.sdr` stack in pure Sidra (`wasm-gc` + WebGPU):
- **Pure-Sidra Procedural Surfaces**: Loop subdivision + periodic-U seam unwrapping (`three.geometry`), 4 articulated poses, solidified knife-pleat skirt + waistband + studio floor + waist cap merged into a `SubMeshRange` atlas.
- **Zero-Copy GPU Physics**: `three.compute.PosePolarCollider` + `three.xpbd` staged variational small-step (`h = 1/360 s`) pleated skirt solver + typed `Kernel a` 20D nylon pull, live 4-neighbor normals/strain, and 256×512 tear/ladder evolution.
- **Single-Source-of-Truth Shaders**: `FrameUniforms : WgslStruct, Std140Pack`, `BindSpec` shared bindings, `three.shader` constant injection, and dedicated per-range pipelines (skin, back/front sheer stocking, tartan wool skirt, studio floor, waist cap, and pull gizmo).
