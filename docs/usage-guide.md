# `three.sdr` Usage Guide

This guide covers everything needed to build, compute-accelerate, and test a pure-Sidra WebGPU 3D application on top of `three.sdr` and `kernel.sdr`.

For a concise real-world reference (~415 LOC), read [`examples/shader_lab/src/main.sdr`](../examples/shader_lab/src/main.sdr) alongside this guide.

---

## 1. Project Setup (`sidra.toml` & `index.html`)

### `sidra.toml`

Every `three.sdr` web app compiles to `wasm-gc`, exports the 9 lifecycle/input hooks expected by `host/web/three.js`, and copies `three.js` + `index.html` into its web output directory:

```toml
name = "my_demo"
version = "0.1.0"
entry = "src/main.sdr"
src_dir = "src"

[deps]
three = { git = "github.com/sidra-lang/three.sdr", version = "0.1.0" }
# Optional: only needed when writing custom GPU compute kernels
kernel = { git = "github.com/sidra-lang/kernel.sdr", version = "0.2.0" }

[target.wasm-gc]
owns_main = true
dts = true
exports = [
  "three_init",
  "three_resize",
  "three_step",
  "three_pointer_down",
  "three_pointer_move",
  "three_pointer_up",
  "three_wheel",
  "three_key_down",
  "three_action",
]
web_assets = ["host/web/three.js", "index.html"]
```

*(Inside this repository's `examples/*`, use `three = { path = "../.." }` and `web_assets = ["../../host/web/three.js", "index.html"]`.)*

Build to `build/web/`:

```sh
sidra build --target wasm-gc -o build/web/my_demo.wasm
```

Serve `build/web/` with valid MIME types (`.mjs`/`.js` as `application/javascript`, `.wasm` as `application/wasm`).

### `index.html`

Mount the compiled module with `mountThreeWebGpu` from `./three.js`:

```html
<canvas id="viewport"></canvas>
<script type="module">
  import { mountThreeWebGpu } from "./three.js";

  const app = await mountThreeWebGpu({
    canvas: document.getElementById("viewport"),
    wasmModuleUrl: "./my_demo.mjs",
    onUiState(jsonStr) {
      // Called whenever Sidra invokes host.setUiState(json)
      const state = JSON.parse(jsonStr);
      // Sync HUD buttons/labels here
    },
  });

  // Trigger Sidra's onAction callback from HTML controls
  document.getElementById("btn-reset").onclick = () => app.action("reset");
</script>
```

### App Lifecycle & Multi-Touch Routing (`three.app`)

Wire the 9 exported functions to `mountApp` and `dispatch*` once in `src/main.sdr`:

```sidra
use three.host.webGpuHost
use three.app.{
    AppCallbacks, mountApp,
    dispatchInit, dispatchResize, dispatchStep,
    dispatchPointerDown, dispatchPointerMove, dispatchPointerUp,
    dispatchWheel, dispatchKeyDown, dispatchAction
}

pub def three_init(w: Float32, h: Float32): Void = {
    let host = webGpuHost();
    mountApp(host, AppCallbacks {
        onInit:        (h0, width, height) -> initApp(h0, width, height),
        onResize:      (width, height) -> resizeApp(width, height),
        onStep:        (h0, dt) -> stepApp(h0, dt),
        onPointerDown: (x, y, btn) -> pointerDown(x, y, btn),
        onPointerMove: (x, y, btns) -> pointerMove(x, y, btns),
        onPointerUp:   (x, y, btn) -> pointerUp(x, y, btn),
        onWheel:       (dy) -> wheelApp(dy),
        onKeyDown:     (key) -> keyDown(key),
        onAction:      (act) -> actionApp(act),
    });
    dispatchInit(w, h)
}

pub def three_resize(w: Float32, h: Float32): Void = dispatchResize(w, h)
pub def three_step(dt: Float32): Void = dispatchStep(dt)
pub def three_pointer_down(pid: Int32, x: Float32, y: Float32, btn: Int32): Void = dispatchPointerDown(pid, x, y, btn)
pub def three_pointer_move(pid: Int32, x: Float32, y: Float32, btns: Int32): Void = dispatchPointerMove(pid, x, y, btns)
pub def three_pointer_up(pid: Int32, x: Float32, y: Float32, btn: Int32): Void = dispatchPointerUp(pid, x, y, btn)
pub def three_wheel(dy: Float32): Void = dispatchWheel(dy)
pub def three_key_down(key: String): Void = dispatchKeyDown(key)
pub def three_action(act: String): Void = dispatchAction(act)
pub def main(): Void = ()
```

`three.app` automatically routes multi-touch gestures in pure Sidra: a 2-finger pinch synthesizes `onWheel` deltas plus right-button (`btn == 2`) orbit moves, while single-finger touch drives primary pointer callbacks.

---

## 2. Coordinates, Math & Geometry (`three.math`, `three.geometry`)

### Coordinate & Matrix Conventions

- **Right-handed Y-up** world space (`+X` right, `+Y` up, `+Z` toward viewer).
- **WebGPU clip-space depth**: `[0, 1]` (`mat4Perspective` produces exact `[0, 1]` depth).
- **Column-major `Mat4`**: directly matches WGSL `mat4x4<f32>` with zero transpose.

### Standard 48-Byte `MeshData` Layout

Every `MeshData` stores vertices in a flat `MutArray Float32` with stride **12 floats (48 bytes)**:

| Floats | Field | WGSL Location (`chunkStandardVsIn()`) |
| --- | --- | --- |
| `0..2` | `pos: Vec3` | `@location(0) pos: vec3<f32>` |
| `3..5` | `nrm: Vec3` | `@location(1) nrm: vec3<f32>` |
| `6..7` | `uv: Vec2` | `@location(2) uv: vec2<f32>` |
| `8..11` | `tan: Vec4` (`xyz` tangent, `w` sign / custom channel) | `@location(3) tan: vec4<f32>` |

### Procedural Mesh Builders & Atlases

- Built-in primitives: `meshSphere`, `meshPlane`, `meshParametric`, `meshGrid`, `meshParseObj`.
- Shell & cap utilities:
  - `meshSolidifyGrid(outerMesh, cols, rows, thicknessFn)` generates inner lining + bottom rim meshes from a grid surface.
  - `meshSlicePlaneCap(mesh, yPlane)` builds a clean planar cap along a horizontal cut.
  - `loopPlanBuild` / `loopSubdivideChannels` and `seamUnwrapPlanBuild` / `meshFromCircleUvSamples` support smooth Loop subdivision with periodic-U seam preservation.
- **Single-Buffer Atlases (`SubMeshRange` + `gpuDrawRange`)**:
  Combine multiple static or dynamic sub-meshes into one `GpuMesh` and draw each range with its own pipeline/material:

```sidra
use three.geometry.{meshMergeAtlas, meshRangeAt}
use three.gpu.{gpuUploadMesh, gpuDrawRange}

let atlas = meshMergeAtlas([outerMesh, liningMesh, rimMesh]);
let rOuter = meshRangeAt(atlas, 0);
let rLining = meshRangeAt(atlas, 1);
let gpuAtlas = gpuUploadMesh(host, atlas.mesh, true); // storage = true if compute-deformed

// Inside gpuRenderPass:
gpuDrawRange(host, outerPipe, outerBg, gpuAtlas, rOuter);
gpuDrawRange(host, liningPipe, liningBg, gpuAtlas, rLining);
```

---

## 3. Uniforms, `BindSpec` & Shaders (`three.gpu`, `three.shader`)

### Zero-Macro Derived Uniforms (`WgslStruct` + `Std140Pack`)

Derive both the WGSL struct definition and std140 byte packing directly from a Sidra `data` type:

```sidra
use three.math.{Mat4, Vec3, Vec4}
use three.gpu.{WgslStruct, Std140Pack, gpuUniform, gpuWriteUniform, wgslStructOf}

data FrameUniforms : WgslStruct, Std140Pack {
    viewProj: Mat4,
    eyeTime: Vec4,
    tint: Vec3,
    roughness: Float,
}

let initU = FrameUniforms { ... };
let uBuf = gpuUniform(host, initU);      // allocates uniform GPUBuffer + writes initial value
let uWgsl = wgslStructOf(initU);         // emits exact `struct FrameUniforms { ... };`

// Update each frame:
gpuWriteUniform(host, uBuf, nextUniforms);
```

### Single-Source-of-Truth `BindSpec`

Declare `@group(0)` bindings once as a `List BindSpec` (`BindUniform`, `BindStorageRead`, `BindStorageReadWrite`, `BindTexture2D`, `BindSampler2D`). Pass the same list to `wgslBindings` (for WGSL emission) and `gpuBindSpecs` (for WebGPU `GPUBindGroup` creation):

```sidra
use three.gpu.{
    BindUniform, BindTexture2D, BindSampler2D,
    uniformBufId, wgslBindings, gpuBindSpecs,
    RenderPipelineDesc, renderPipelineDefaults, BlendAlpha, CullBack, StandardMesh,
    gpuCreateRenderPipeline
}
use three.shader.{wgslJoin, wgslConstF32, chunkStandardVsIn, chunkAcesToneMap}

let specs = [
    BindUniform(0, "u", "FrameUniforms", uniformBufId(uBuf)),
    BindTexture2D(1, "albedoTex", texId),
    BindSampler2D(2, "albedoSmp", samplerId),
];

let wgsl = wgslJoin([
    wgslStructOf(initU),
    wgslConstF32("EXPOSURE", 1.15),
    wgslBindings(0, specs),
    chunkStandardVsIn(),
    chunkAcesToneMap(),
    shaderBody,
]);

let pipe = gpuCreateRenderPipeline(host, RenderPipelineDesc {
    ..renderPipelineDefaults("my_pipe", wgsl),
    blend: BlendAlpha,
    cull: CullBack,
    vertexLayout: StandardMesh, // or `Fullscreen` for vertex-less 3-vertex fullscreen triangles
});
let bg = gpuBindSpecs(host, pipe, 0, specs);
```

Available opt-in `three.shader` chunks: `chunkStandardVsIn`, `chunkAcesToneMap`, `chunkValueNoise`, `chunkOrenNayar`, `chunkGgxNdf`.

---

## 4. Procedural Textures & Mipmaps (`three.texture`)

Generate seamless periodic RGBA8 textures and full 2×2 mipmap chains in pure Sidra (the JS host receives each mip level directly via `writeTextureRgba8`):

```sidra
use three.math.vec4
use three.texture.{texGenerate, tileFbm, tileValueNoise, gpuUploadTexImage}
use three.gpu.{SamplerDesc, FilterLinear, WrapRepeat, gpuCreateSamplerDesc}

let img = texGenerate(256, 256, (u, v) -> {
    let base = tileFbm(u, v, 6, 6, 17);
    let fine = tileValueNoise(u, v, 32, 32, 53);
    vec4(base, fine, 0.5, 1.0)
});

let texId = gpuUploadTexImage(host, img, true); // true => generates & uploads all mip levels
let smpId = gpuCreateSamplerDesc(host, SamplerDesc {
    filter: FilterLinear,
    wrap: WrapRepeat,
    anisotropy: 8,
});
```

---

## 5. Pure-Value Orbit Camera & BVH Picking (`three.camera`, `three.geometry`)

### Pure `OrbitState`

`OrbitState` is an immutable value record with exponential damping toward `(goalTarget, goalYaw, goalPitch, goalDistance)` and configurable `OrbitLimits`:

```sidra
use std.control.{(|>)}
use std.option.Some
use three.math.vec3
use three.camera.{
    OrbitLimits, orbitLimitsDefault, orbitStateNew, orbitSetLimits, orbitSetFov,
    orbitFitBox, orbitDrag, orbitZoom, orbitStep, cameraScreenRay
}

let cam0 = orbitStateNew(vec3(0.0, 0.5, 0.0), 0.3, 0.2, 2.5, aspect)
    |> (c -> orbitSetFov(c, 34.0))
    |> (c -> orbitSetLimits(c, OrbitLimits {
        ..orbitLimitsDefault(),
        minPitch: -0.6,
        maxPitch: 0.9,
        minDist: 0.8,
        maxDist: 6.0,
    }));

// Fit an Aabb automatically with 1.15x margin:
let camFramed = orbitFitBox(cam0, meshBounds(myMesh), 1.15);

// Each frame:
let camNow = orbitStep(camFramed, dt);
```

### Stateless BVH Picking (`bvhBuild` + `pickNearest`)

Keep drag/interaction state machines in your application. Use `three.geometry`'s stateless `pickNearest` with your own ADT tag type:

```sidra
use std.option.{Some, None}
use three.camera.cameraScreenRay
use three.geometry.{PickCandidate, bvhBuild, pickNearest}

data PickTarget { HitCloth, HitBody }

let ray = cameraScreenRay(camNow, pointerX, pointerY, viewW, viewH);
match pickNearest(ray, [
    PickCandidate { tag: HitCloth, mesh: clothMesh, bvh: Some(clothBvh), depthBias: -0.002 },
    PickCandidate { tag: HitBody,  mesh: bodyMesh,  bvh: Some(bodyBvh),  depthBias: 0.0 },
]) {
    Some((HitCloth, hit)) -> startClothDrag(hit.point, hit.uv, hit.triIndex),
    Some((HitBody,  hit)) -> startBodyAction(hit.point),
    None                  -> startOrbitDrag(pointerX, pointerY),
}
```

---

## 6. Zero-Copy GPU Compute (`three.compute` + `kernel.sdr`)

`three.sdr` shares its `GPUBuffer` table with `kernel.sdr` (`kernel.webgpu`). A compute kernel can deform a `GpuMesh`'s vertex buffer in place and immediately render it in the same `gpuFrame`:

```sidra
use kernel.edsl.{f32, threadId, kSin}
use kernel.webgpu.WgBuf
use three.gpu.{gpuUploadMesh, gpuCreateBufferF32, gpuBufferAsWgBuf, bufStorage, gpuFrame, gpuRenderPass, gpuDraw}
use three.compute.{
    Kernel, compileKernel, dispatchKernel, kParamF, setParamF,
    useMeshVerts, kVertPos, kSetVertPos, kVertNormal
}

data WaveArgs { time: Float, amp: Float }

def buildWaveKernel(vertCount: Int, liveBuf: WgBuf, restBuf: WgBuf): Kernel WaveArgs =
    compileKernel("wave_deform", vertCount, () -> {
        let live = useMeshVerts(liveBuf, 0);
        let rest = useMeshVerts(restBuf, 0);
        let (pTime, time) = kParamF(0.0);
        let (pAmp,  amp)  = kParamF(1.0);

        let tid = threadId();
        let p = kVertPos(rest, tid);
        let n = kVertNormal(rest, tid);
        kSetVertPos(live, tid, p + n * (amp * f32(0.04) * kSin(p.x * f32(6.0) - time)));

        (k, args: WaveArgs) -> {
            setParamF(k, pTime, args.time);
            setParamF(k, pAmp, args.amp)
        }
    })

// Setup:
let gpuMesh = gpuUploadMesh(host, meshData, true); // storage = true!
let restBuf = gpuCreateBufferF32(host, meshData.verts, bufStorage());
let wgLive = gpuBufferAsWgBuf(gpuMesh.vertexBuf, meshData.vertexCount * 12);
let wgRest = gpuBufferAsWgBuf(restBuf, meshData.vertexCount * 12);
let waveK = buildWaveKernel(meshData.vertexCount, wgLive, wgRest);

// Per frame:
gpuFrame(host, () -> {
    dispatchKernel(host, waveK, WaveArgs { time: tNow, amp: 1.0 });
    gpuRenderPass(host, 0.06, 0.07, 0.09, 1.0, () -> gpuDraw(host, pipe, bg, gpuMesh))
})
```

### Important: Multi-Slice Atlas Buffers & Storage Aliasing

If one kernel accesses multiple vertex regions inside the **same** `WgBuf` (for example, outer cloth + lining + rim stored in one `meshMergeAtlas` buffer), bind the buffer **once** with `useMeshVerts(liveBuf, 0)` and create zero-cost offset views with `meshVertSlice`:

```sidra
let base   = useMeshVerts(liveBuf, 0);
let outer  = meshVertSlice(base, outerOffset);
let lining = meshVertSlice(base, liningOffset);
let rim    = meshVertSlice(base, rimOffset);
```

Calling `useMeshVerts(liveBuf, ...)` more than once in the same kernel binds the same `read_write` buffer to multiple binding slots, which WebGPU rejects with `Writable storage buffer binding aliasing`.

### GPU-Baked Polar Colliders (`PosePolarCollider`)

For fast cloth/hair collision against articulated surfaces, bake polar height/radius tables on the GPU once per pose with `posePolarColliderCreate` + `posePolarColliderBakeAll`, then query inside any compute kernel with `kSamplePosePolarRadius` / `kCollidePosePolar`.

---

## 7. Staged Conservative XPBD Cloth & Membranes (`three.xpbd`)

`three.xpbd` provides composable small-step XPBD kernels for both **structured cloth grids** (`GridTopo`) and **arbitrary unstructured triangle meshes** (`MeshEdgeColoring`):

- **Shared primitives**:
  - `xpbdFixedSubsteps(dt, targetHz, minSub, maxSub)` — deterministic fixed-step substeps `(nSub, hSub)`
  - `kApplyCoulombFriction` — static/kinetic Coulomb surface friction (eDSL helper)
  - `kCollideLocalQuadric` — unilateral surface obstacle using local osculating quadric curvature
- **Structured grid cloth (`GridTopo`)**:
  - `xpbdInitWarpLenKernel` — rest warp column lengths
  - `xpbdEdgePairsKernel` — 2-color symmetric weft/diagonal edge constraints
  - `xpbdDihedralKernel` — 3-color signed dihedral crease bending
  - `xpbdWarpSweepKernel` — symmetric over-relaxed warp sweeps using precomputed rest arc lengths, followed by a unilateral root reach limit
  - `xpbdCollidePolarKernel` — `PosePolarCollider` contact + Coulomb friction
  - `xpbdVelSeamKernel` — velocity update, damping & periodic-U seam closure
  - `xpbdNormalsShellKernel` / `xpbdResetShellKernel` — synchronized 3D shell normal, lining, and rim updates
  - `xpbdHemProfileKernel` / `xpbdInnerBoundKernel` — radial inner/hem bounds
- **Unstructured triangle meshes (`three.geometry.meshColorEdges` / `meshColorTriangles`)**:
  - `meshColorEdges(mesh, seamSources)` / `meshColorTriangles(mesh, seamSources)` — canonicalize across periodic seams and color edges or triangles into strictly vertex-disjoint GPU batches
  - `xpbdMeshEdgeColorsKernel` — race-free pairwise XPBD distance constraints parameterized by custom `restLenFn` and `complianceFn`
  - `xpbdMeshNeoHookean2DKernel` — coupled 2×2 Stable 2D Neo-Hookean Constant-Strain Triangle (CST) XPBD FEM (exact zero residual at rest, isotropic stretch/shear, signed-area `det(F)` anti-inversion barrier, physical Poisson contraction)
  - `xpbdMeshVelSeamKernel` — XPBD velocity derivation + arbitrary `seamSources` mirroring

See [`examples/stocking_tears/src/cloth.sdr`](../examples/stocking_tears/src/cloth.sdr) (structured grid) and [`examples/stocking_tears/src/stocking.sdr`](../examples/stocking_tears/src/stocking.sdr) (unstructured pre-tensioned membrane) for complete assemblies.

---

## 8. Headless Testing & Browser Verification

Use `headlessGpuHost()` in `sidra test` suites to verify math, camera framing, geometry/BVH picking, `WgslStruct`/`Std140Pack`, `BindSpec` WGSL emission, procedural textures, `Kernel a` compilation, and draw-call recording without a browser:

```sidra
use three.gpu.{headlessGpuHost, gpuUploadMesh, gpuFrame, gpuRenderPass, gpuDraw}

let (host, stats) = headlessGpuHost();
let gpuMesh = gpuUploadMesh(host, myMesh, true);
gpuFrame(host, () ->
    gpuRenderPass(host, 0.0, 0.0, 0.0, 1.0, () -> gpuDraw(host, pipe, bg, gpuMesh))
);
// Inspect @(stats.drawCalls), @(stats.kernelDispatches), @(stats.framesSubmitted)
```

Run the full verification pipeline:

```sh
MACOSX_DEPLOYMENT_TARGET=14.0 sidra check
MACOSX_DEPLOYMENT_TARGET=14.0 sidra verify
MACOSX_DEPLOYMENT_TARGET=14.0 sidra test
make site
```

> **Note:** On macOS, always pass `MACOSX_DEPLOYMENT_TARGET=14.0` when invoking `sidra check`/`verify`/`test`. After changing WGSL shaders, `BindSpec`, `three.compute`, `three.xpbd`, or `host/web/three.js`, also open the built page in a real WebGPU browser and verify zero console or WebGPU validation errors.


---

## 9. Cross-Platform Shaders & Native Targets (`three.shader_ir`, Metal, iOS, Vulkan)

To run the exact same app across **Web (WebGPU)**, **macOS / iOS (Zero-C Apple Metal)**, and **Linux / Windows / Android (Binary SPIR-V + Vulkan)** with zero hand-written WGSL or MSL strings:

1. **Derive `ShaderStruct`** on uniform records (`data MyUniforms : ShaderStruct, WgslStruct, Std140Pack { ... }`).
2. **Write shaders with `three.shader_ir.compileShader`** and construct pipelines with `renderPipelineIr("name", prog)` instead of raw WGSL strings:
   - `sUniform` / `sStorageF32` / `sStorageU32` / `sTex2D` / `sSampler2D` declare bindings;
   - `sFieldM4` / `sField4` / `sField3` / `sFieldF` validate field names & types against `ShaderStruct` at trace time;
   - `sVary1`..`sVary4` bind vertex outputs and fragment inputs lexically without manual `@location` numbering;
   - Open-Concept math (`+`, `-`, `*`, `/`, unary `-`) works naturally across `SF`, `S2`, `S3`, `S4`, `SM4`, `SI`, and mixed `Float`/`Int`.
3. **Keep shared app code in `src/` (zero `three.host*` imports)** and add thin platform entrypoints:
   - `web/main.sdr`: calls `three.host.webGpuHost()` (`sidra build --target wasm-gc`)
   - `native/main_macos.sdr`: calls `three.host_macos.runMacosWindow` or `three.host_metal.metalOffscreenHost` (`sidra build --target native`)
   - iOS: calls `three.host_ios.attachIosMetalLayer` on a `UIView`'s `CAMetalLayer` (`sidra build --target ios-app`)
   - Linux / Windows / Android: calls `three.host_vulkan.vulkanHost()` consuming binary SPIR-V 1.3 from `three.codegen_spirv`.

See [`examples/shader_lab/src/scene.sdr`](../examples/shader_lab/src/scene.sdr) and [`examples/shader_lab/native/main_macos.sdr`](../examples/shader_lab/native/main_macos.sdr) for a complete dual-target WebGPU + Zero-C macOS Metal reference.
