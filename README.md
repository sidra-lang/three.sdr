# three.sdr

**Live Homepage & Interactive WebGPU Demos:** https://sidra-lang.github.io/three.sdr/

Lightweight **L0 + L1 WebGPU 3D Rendering & Fine Shader Library** for [Sidra](https://github.com/sidra-lang/sidra.sdr), compiling pure `.sdr` 3D apps to **WebAssembly GC (`wasm-gc`) + WebGPU** with **zero-copy GPU buffer interop** with [`kernel.sdr`](https://github.com/sidra-lang/kernel.sdr).

## Architecture

| Module | Responsibility |
| --- | --- |
| `three.math` | Pure-Sidra 3D math (`Vec2`/`Vec3`/`Vec4`, column-major `Mat4` with WebGPU `[0, 1]` depth projection, `Ray`, Möller–Trumbore triangle/plane/sphere intersection) |
| `three.camera` | Smooth frame-rate-independent `OrbitCamera`, view presets, and screen-to-world unprojection rays |
| `three.geometry` | Standard 48-byte interleaved `MeshData` (`pos3`, `nrm3`, `uv2`, `tan4`), parametric surface lofting, sphere/plane/merge, Wavefront `.obj` parser, and exact `meshRaycast` |
| `three.gpu` | Strongly-typed opaque GPU handles (`BufferId`, `TextureId`, `SamplerId`, `RenderPipelineId`, `ComputePipelineId`, `BindGroupId`), multi-pass command encoding, `headlessGpuHost()` for `sidra test`, and **`gpuAsKernelHost` / `gpuBufferAsWgBuf`** for zero-copy `kernel.webgpu` compute interop |
| `three.host` | Thin `extern "three_host_*"` WasmGC host ABI (`webGpuHost()`) |
| `three.app` | Interactive 3D app lifecycle & WasmGC event dispatch (`three_init`, `three_step`, pointer/wheel/keyboard/action hooks) |
| `host/web/three.js` | Thin WebGPU browser adapter (4x MSAA + `depth24plus`, shared `GPUBuffer` table across `three.sdr` & `kernel.sdr`, per-frame compute uniform ring, zero 3D/physics logic in JS) |

## Quick Start

```sh
# Run pure-Sidra headless tests (math, camera, OBJ, raycast, GPU & kernel.webgpu interop)
MACOSX_DEPLOYMENT_TARGET=14.0 sidra check
MACOSX_DEPLOYMENT_TARGET=14.0 sidra test

# Build & serve the interactive WebGPU Stocking Tears showcase
make showcase
```

## Showcase (`examples/stocking_tears/`)

The showcase evaluates fitted subdivision surfaces for the skin and nylon in Sidra at startup.
The same control points produce meshes for four poses and a simplified surface for pointer picking.
The skirt is lofted from control rows. The browser loads the WASM and its web runtime without a separate model pack.

Demonstrates the complete `three.sdr` + `kernel.sdr` stack in a browser:
- **`kernel.webgpu` Compute Kernels** (compiled from pure Sidra `kernel.edsl` + `kernel.linalg.Vec3` to WGSL):
  1. `stocking_cloth_pull`: real-time 3D elastic tent pull, skin non-penetration clamp, and damped spring snap-back writing directly into `three.sdr`'s shared vertex `GPUBuffer` (zero CPU readback).
  2. `tear_field_evolve`: `128x256` per-leg UV tear spreading & vertical ladder propagation driven by pull tension.
- **Fine Custom WGSL Render Passes** (`three.gpu`):
  - Opaque Skin Pass with real-time **raised flesh bulge inside tear openings** that smoothly fades as the stocking lifts off the thigh, plus warm subsurface scattering.
  - Back-to-Front Sheer Stocking Passes with Fresnel optics (Black / White modes), `fwidth`-antialiased micro-knit weave, strain thinning, curled rims, bridging residual threads, and vertical ladders.
