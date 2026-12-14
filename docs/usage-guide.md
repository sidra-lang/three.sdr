# `three.sdr` Usage Guide

This guide covers building, compute-accelerating, and testing a pure-Sidra cross-platform 3D application on top of `three.sdr` and `kernel.sdr`.

For a concise real-world reference (~395 LOC), read [`examples/shader_lab/src/scene.sdr`](../examples/shader_lab/src/scene.sdr) alongside this guide.

---

## 1. Project Setup (`sidra.toml` & `index.html`)

### `sidra.toml`

Every `three.sdr` web app compiles to `wasm-gc`, exports the 9 lifecycle/input hooks expected by `host/web/three.js`, and copies `three.js` + `index.html` into its web output directory:

```toml
name = "my_demo"
version = "0.1.0"
entry = "web/main.sdr"
src_dir = "src"

[deps]
three = { git = "github.com/sidra-lang/three.sdr", version = "0.1.0" }
# Optional: only needed when writing custom GPU compute kernels
kernel = { git = "github.com/sidra-lang/kernel.sdr", version = "0.3.0" }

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
      const state = JSON.parse(jsonStr);
      // Sync HUD buttons/labels here
    },
  });

  document.getElementById("btn-reset").onclick = () => app.action("reset");
</script>
```

### App Lifecycle & Multi-Touch Routing (`three.app`)

Keep your shared scene in `src/scene.sdr` (importing zero `three.host*`) and wire the 9 exported hooks once in `web/main.sdr`:

```sidra
use three.host.webGpuHost
use three.app.{
    mountApp, dispatchInit, dispatchResize, dispatchStep,
    dispatchPointerDown, dispatchPointerMove, dispatchPointerUp,
    dispatchWheel, dispatchKeyDown, dispatchAction
}
use scene.myAppCallbacks

pub def three_init(w: Float32, h: Float32): Void = {
    let host = webGpuHost();
    mountApp(host, myAppCallbacks(host));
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
- **Column-major `Mat4`**: directly matches WGSL `mat4x4<f32>` and Metal `float4x4` with zero transpose.

### Standard 48-Byte `MeshData` Layout

Every `MeshData` stores vertices in a flat `MutArray Float32` with stride **12 floats (48 bytes)**:

| Floats | Field | `sStdVertIn()` field |
| --- | --- | --- |
| `0..2` | `pos: Vec3` | `inp.pos` (`@location(0)`) |
| `3..5` | `nrm: Vec3` | `inp.nrm` (`@location(1)`) |
| `6..7` | `uv: Vec2` | `inp.uv` (`@location(2)`) |
| `8..11` | `tan: Vec4` (`xyz` tangent, `w` sign / custom channel) | `inp.tan` (`@location(3)`) |

### Procedural Mesh Builders & Atlases

- Built-in primitives: `meshSphere`, `meshPlane`, `meshParametric`, `meshGrid`, `meshParseObj`.
- Topology & subdivision utilities:
  - `loopPlanBuild` / `loopSubdivideChannels` run smooth Loop subdivision over arbitrary N-channel vertex attributes.
  - `meshSpatialNearest` maps nearest vertices between meshes via a 3D spatial hash grid.
  - `meshColorTriangles` computes vertex-disjoint triangle color buckets for race-free parallel GPU passes.
- **Single-Buffer Atlases (`SubMeshRange` + `gpuDrawRange`)**:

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

## 3. Uniforms, Typed Shaders & Bind Groups (`three.shader_ir`, `three.gpu`)

### Zero-Macro Derived Uniforms (`ShaderStruct` + `Std140Pack`)

Derive both the multi-backend shader struct layout and std140 byte packing directly from one Sidra `data` type:

```sidra
use three.math.{Mat4, Vec3, Vec4}
use three.shader_ir.ShaderStruct
use three.gpu.{Std140Pack, gpuUniform, gpuWriteUniform}

data FrameUniforms : ShaderStruct, Std140Pack {
    viewProj: Mat4,
    eyeTime: Vec4,
    tint: Vec3,
    roughness: Float,
}

let initU = FrameUniforms { ... };
let uBuf = gpuUniform(host, initU);      // allocates uniform buffer + writes initial value

// Update each frame:
gpuWriteUniform(host, uBuf, nextUniforms);
```

### Pure-Sidra Shaders (`compileShader`) & `gpuBindGroup`

Write vertex and fragment stages once in `three.shader_ir` and bind matching `@binding(N)` entries via `gpuBindGroup`:

```sidra
use three.gpu.{
    BindBuffer, BindTexture, BindSampler, uniformBufId, gpuBindGroup,
    RenderPipelineDesc, renderPipelineIr, BlendAlpha, CullBack, StandardMesh,
    gpuCreateRenderPipeline
}
use three.shader_ir.{
    compileShader, sUniform, sTex2D, sSampler2D, sStdVertIn, sFieldM4, sField3,
    sVary2, sVary3, sWriteVary2, sWriteVary3, sReadVary2, sReadVary3,
    sSample2D, sNorm3, sVec4From3F, xyz4, sAcesToneMap
}

let prog = compileShader("my_surface", () -> {
    let u   = sUniform(0, "u", initU);
    let tex = sTex2D(1, "albedoTex");
    let smp = sSampler2D(2, "albedoSmp");
    let vUv  = sVary2("uv");
    let vNrm = sVary3("wNrm");
    (
        () -> {
            let inp = sStdVertIn();
            sWriteVary2(vUv, inp.uv);
            sWriteVary3(vNrm, inp.nrm);
            sFieldM4(u, "viewProj") * sVec4From3F(inp.pos, 1.0)
        },
        () -> {
            let alb = xyz4(sSample2D(tex, smp, sReadVary2(vUv))) * sField3(u, "tint");
            sVec4From3F(sAcesToneMap(alb), 1.0)
        }
    )
});

let pipe = gpuCreateRenderPipeline(host, RenderPipelineDesc {
    ..renderPipelineIr("my_pipe", prog),
    blend: BlendAlpha,
    cull: CullBack,
    vertexLayout: StandardMesh, // or `Fullscreen` for vertex-less 3-vertex fullscreen triangles
});
let bg = gpuBindGroup(host, pipe, 0, [
    BindBuffer(0, uniformBufId(uBuf)),
    BindTexture(1, texId),
    BindSampler(2, samplerId),
]);
```

---

### Reusable render targets and display transforms

`gpuMsaaHdrTarget(host,w,h)` creates an `MsaaHdrTarget` with multisampled color
`ms`, depth `z` and a single-sample HDR image `hdr`. Pass these to
`gpuResolvePass` in that order. Keep the result of
`gpuResizeMsaaHdrTarget(host,target,w,h)`. Equal dimensions reuse the images.
On a size change release any bind groups referencing the old images before
resizing and bind the new images afterwards. Call
`gpuDestroyMsaaHdrTarget(host,target)` after the final submission.

Within `compileShader`, `let (vs,uv) = sFullscreenQuadVs()` maps standard mesh
UVs to the full screen. Use `vs` as the vertex stage and `sReadVary2(uv)`
in the fragment stage. The UV origin is at the upper left. Both
`sAgxToneMap` and `sAcesToneMap` produce display-linear RGB. Apply the scalar
`sSrgbEncode` to each channel only when the destination needs manual encoding.

### Linear offscreen passes and typed sampling

Use one command frame for compute, shadow, linear scene and presentation.
Choose a matching layout on each `RenderPipelineDesc` created with
`..renderPipelineIr(label, program)`. The default `CanvasMsaa` preserves
`gpuRenderPass` and the original 4× display target.

| Pipeline target | Color | Depth | Samples |
|---|---|---|---|
| `CanvasOnly` | canvas | absent | 1 |
| `DepthOnly` | absent, vertex-only pipeline | `TexDepth32Float` | 1 |
| `HdrDepthMsaa` | `TexRgba16Float` | `TexDepth32Float` | 4 |
| `HdrDepth` | `TexRgba16Float` | `TexDepth32Float` | 1 |
| `HdrOnly` | `TexRgba16Float` | absent | 1 |

```sidra
let (w,h) = gpuPixelSize(host);
let hdr = gpuTarget(host,w,h,TexRgba16Float);
let z = gpuTarget(host,w,h,TexDepth32Float);
let shadow = gpuTarget(host,1024,1024,TexDepth32Float);
let pass = PassDesc {
    color: None, depth: clearedTexture(shadow),
    clearColor: vec4(0.0,0.0,0.0,0.0), clearDepth: 1.0,
};
gpuFrame(host, () -> {
    gpuOffscreen(host,pass,drawCasters);
    gpuOffscreen(host,PassDesc {
        ..pass, color: clearedTexture(hdr),
        depth: Some(Attachment { texture: z, load: false, store: false }),
    },drawScene);
    gpuRenderPass(host,0.0,0.0,0.0,1.0,drawDisplay)
})
```

For four-sample geometry, allocate color and depth with `gpuTargetMsaa`
and a matching single-sample HDR texture with `gpuTarget`. Use
`gpuResolvePass(host,color,depth,hdr,clearColor,draw)` with `HdrDepthMsaa`
pipelines. Both transient attachments clear on entry and discard their samples
after resolving linear color into `hdr`. Sample only `hdr` in later passes.

An attachment with `load: true` keeps the previous stored contents. Otherwise
the pass clears it. Set `store: true` for any later read. Use matching physical
dimensions within each pass. Bind sampled attachments only in subsequent
passes. On a pixel-size change, allocate replacements, rebuild the affected
groups, call `gpuReleaseGroup` on obsolete groups and `gpuDestroyTexture`
on obsolete attachments. Reuse pipelines across size changes.

* Set `depthBias` and `slopeBias` on the caster pipeline. Declare
  `sDepth2D(binding,name)` and read depth mip zero with
  `sDepthLoad(map,x,y)` using bounded integer texel coordinates. Compare
  taps explicitly for PCF. For filtered color use `sSampleLevel(tex,sampler,uv,lod)`.
* The single color attachment uses the pipeline blend mode. With
  `BlendPremultiplied`, return the source radiance and opacity
  `1 - transmittance`. Preweight covered-area radiance exactly once.
  Apply exposure, tone mapping and the display transfer function in the
  final screen pass. For a full-screen transfer, pair a depth-free
  `CanvasOnly` pipeline with `gpuPresent(host,draw)`. This avoids allocating
  a second set of multisample targets for the display pass.
* `sGgxNdf(NoH,r)` and `sSmithGgx(NoV,NoL,r)` accept perceptual roughness
  with a 0.045 floor. Smith returns correlated visibility including the
  denominator. Multiply by Fresnel, the NDF and the incident cosine once.

See [pass ownership](../examples/stocking_tears/src/passes.sdr) and
[frame encoding](../examples/stocking_tears/src/scene.sdr). On macOS,
`make test` also dispatches the contact patch on Metal and reads back
a pre-display HDR error probe. With SPIRV-Tools on PATH,
`make test-spirv` validates the showcase stages and compute trial against
Vulkan 1.1 in a temporary directory.

### Instancing, fragment coordinates and multiple render targets

Use `sInstanceId(): SI` in the vertex closure and `sFragCoord(): S4` in
the fragment closure. Pixel centres have half-integer x and y. A loop
`sFor(sI(0), end, i -> ...)` takes two `SI` bounds, runs with unit stride
and excludes `end`. Store accumulators outside its body with `sVarF` or a
vector variable. Keep the iteration limit small and uniform for derivatives.
`sBitAnd`, `sBitOr`, `sBitXor`, `sShl`, `sShr` take two `SI` operands.
Shift counts use the low five bits and right shift extends the sign.
`sF32ToBits` and `sBitsToF32` reinterpret a single 32-bit word.

`compileShaderMrt` takes a fragment closure returning a list of 2–4
`S4` values in location order. Each pipeline entry selects its own format
and blend. The attachment list replaces the single `target` and `blend`
settings. All other state comes from the usual `RenderPipelineDesc`.
Single-color programs keep using `compileShader` and `gpuCreateRenderPipeline`.

```sidra
let program = compileShaderMrt("fields", () -> (
    () -> sVec4From3F(sStdVertIn().pos, 1.0),
    () -> [sFragCoord(), s4(0.25, 0.0, 0.0, 1.0)]
));
let pipe = gpuCreateRenderPipelineMrt(host, renderPipelineIr("fields", program), [
    ColorTarget { format: TexRgba16Float, blend: BlendOpaque },
    ColorTarget { format: TexRgba8Unorm, blend: BlendAdditive }
]);
let a = gpuTarget(host, w, h, TexRgba16Float);
let b = gpuTarget(host, w, h, TexRgba8Unorm);
let z = gpuTarget(host, w, h, TexDepth32Float);
let zero = vec4(0.0, 0.0, 0.0, 0.0);
gpuOffscreenMrt(host, [
    ColorAttachment { texture: a, clear: zero },
    ColorAttachment { texture: b, clear: zero }
], z, 1.0, draw)
```

Encode the pass inside `gpuFrame`. It clears and stores each single-sample
target and depth. Match sizes, formats and output counts across all three
lists. Use distinct textures, bind them for sampling only in later passes
and read depth with `sDepthLoad`. `sDiscard` applies to the entire fragment.
`sReturn4` is a single-color early return and cannot be used for MRT.

## 4. Procedural Textures & Mipmaps (`three.texture`)

Generate seamless periodic RGBA8 textures and full 2×2 mipmap chains in pure Sidra:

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

## 5. Pure-Value Orbit Camera & BVH Picking (`three.camera`, `three.bvh`)

### Pure `OrbitState`

`OrbitState` is an immutable value record with exponential damping toward `(goalTarget, goalYaw, goalPitch, goalDistance)` and configurable `OrbitLimits`:

```sidra
use std.control.{(|>)}
use three.math.vec3
use three.camera.{
    OrbitLimits, orbitLimitsDefault, orbitStateNew, orbitSetLimits, orbitSetFov,
    orbitFitBox, orbitStep
}
use three.geometry.meshBounds

let cam0 = orbitStateNew(vec3(0.0, 0.5, 0.0), 0.3, 0.2, 2.5, aspect)
    |> (c -> orbitSetFov(c, 34.0))
    |> (c -> orbitSetLimits(c, OrbitLimits {
        ..orbitLimitsDefault(),
        minPitch: -0.6,
        maxPitch: 0.9,
        minDist: 0.8,
        maxDist: 6.0,
    }));

let camFramed = orbitFitBox(cam0, meshBounds(myMesh), 1.15);
let camNow = orbitStep(camFramed, dt);
```

### Stateless BVH Picking (`bvhBuild` + `pickNearest`)

Keep drag/interaction state machines in your application. Use `three.bvh`'s stateless `pickNearest` with your own ADT tag type:

```sidra
use std.option.{Some, None}
use three.camera.cameraScreenRay
use three.bvh.{PickCandidate, bvhBuild, pickNearest}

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

`three.sdr` shares its GPU buffer table with `kernel.sdr` (`kernel.webgpu`). A compute kernel can deform a `GpuMesh`'s vertex buffer in place and immediately render it in the same `gpuFrame`:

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

### Block dispatch and GPU-generated commands

`compileBlockKernel(name, nBlocks, blockSize, buildFn)` returns the same typed
`Kernel a` as `compileKernel`. Use `compileBlockKernelUnit` for a body
returning `Void`. Pass a group width of 1–256 and dispatch with
`dispatchBlockKernel(host, k, args)` or
`dispatchBlockKernelCount(host, k, args, nBlocks)`. The count is in groups.
All lanes execute. Predicate only accesses to partial tails, keeping every
barrier and collective in uniform control flow. Use separate dispatches for
cross-group synchronization. Unsupported SPIR-V compute instructions (for
example tile operations) stop code generation with a diagnostic.

* Allocate GPU-written argument records with `bufStorage() | bufIndirect()`.
  Use a separate producer kernel and a four-byte-aligned byte offset.
  `dispatchKernelIndirect(host, k, args, buf, offsetBytes)` consumes three
  u32 workgroup counts. For 1D kernels write `[groups, 1, 1]`.
  The logical grid dimension remains the compiled capacity. Supply a dynamic
  active length as a typed parameter if a partial final group needs masking.
* `gpuDrawInstanced(host, pipe, bg, mesh, instances)` and
  `gpuDrawRangeInstanced(host, pipe, bg, mesh, range, instances)` accept
  an explicit instance count. `gpuDrawIndexedIndirect(host, pipe, bg, mesh,
  buf, offsetBytes)` consumes index count, instance count, first index,
  signed base vertex and first instance in five 32-bit words. Set first
  instance to zero on default WebGPU devices.
* `gpuStorageBufferLimit(host)` reports the stage binding budget. Default
  WebGPU reserves one of eight storage bindings for scalars, leaving seven
  captured buffers. Capture a buffer once with `useWgBufI` or `useWgBufF`
  and derive readers via `readSliceI32(handle, offset)` or
  `readSliceF32(handle, offset)`. The offset is an `ExprI` in words.
  Call the resulting function with an `ExprI` index. Read-only access is
  inferred from operations. Atomic access needs a writable binding.
* For diagnostics, add `bufCopySrc()`, then request
  `gpuReadbackI32(host, buf, byteOffset, dst, n, true)` inside a frame.
  Poll with `false` after submission until the returned count is positive.
  Use the same range throughout a request. Integer and float reads share
  one staging slot per buffer. The algorithms below require no CPU readback.

### Sparse storage buffer updates (`three.scatter`)

Create one `createGpuScatter(host,rows,words)` per independently submitted batch.
The capacities count indices and 32-bit words across all destinations.
For each update, pass a full CPU mirror, a vector of unique dirty row indices
and the number of words per row. The destination needs storage and copy-destination usage.

```sidra
resetGpuScatter(sc);
gpuFrame(host,() -> {
    scatterDirtyI32(host,sc,indexBuf,indices,changedFaces,3);
    scatterDirtyF32(host,sc,positionBuf,positions,changedPoints,3)
})
```

Reset the cursors only after submitting the previous batch. Both element types
use the same bit-preserving copy kernel. Small edits and capacity overflow use
coalesced writes, including the source rows between nearby edits. Avoid
overlapping writes to the same destination in one batch since queue writes
precede encoded dispatches. For contiguous updates use `uploadI32Range` or
`uploadF32Range` with offset and length in elements. `gpuScatterDestroy(host,sc)`
releases the staging buffers and leaves destinations owned by the caller.

For mesh kernels, `kSetVertUv` complements `kVertUv`. Use
`kRotateBetween(from,to,epsilon)` to build a transform between unit directions.
The epsilon bounds the denominator near opposite directions.
`kRotationDelta(from,to,epsilon,v)` gives the displacement of a rotated offset.
CPU picking code can use `pointSegmentDistSq(point,a,b)` on a finite segment.

### Prefix sums and uniform spatial hashing (`three.spatial`)

```sidra
let scan = gpuPrefixScan(host, input, n);
let grid = gpuSpatialGrid(host, boxes, primitiveCount, cellSize, 16, capacity);
gpuFrame(host, () -> {
    dispatchPrefixScan(host, scan);
    dispatchSpatialGrid(host, grid)
})
```

The scan accepts 1–4096 i32 values and writes the exclusive sum to
`scan.output`. It scans blocks of 64, scans their totals in one block,
then adds each block offset. Keep sums within signed 32-bit range.

Pack six finite f32 words per closed AABB, minimum xyz then maximum xyz.
Use a positive cell size and a power-of-two axis length from 1 to 16. Cell
coordinates are `floor(position / cellSize)` and must fit i32 including
one grid period of headroom. `spatialHash(x,y,z,axis)` wraps each axis
independently. Each primitive appears once per covered bucket. Different
cells can hash together and a pair can share several buckets. Deduplicate
pairs and test actual intersections in the consumer.

Read `grid.counts[key]` entries starting at `grid.offsets[key]` in
`grid.entries`. Each entry is an i32 primitive index. Scatter order varies.
Capacity counts entries. For a guaranteed fit use the primitive count
times a proven upper bound on buckets per primitive (at most axis cubed).
Otherwise check `grid.required[0] <= grid.capacity` on the GPU before
reading any segment. Excess writes are suppressed and the grid must be
rebuilt with more space after overflow. Reuse plans with new data in the
same input buffers. Call `destroyPrefixScan` and `destroySpatialGrid`
with the host and plan after their last use. The caller owns the inputs.

---

## 7. Headless Testing & Cross-Platform Targets

Custom `GpuHost` implementations supply `compileShaderIr` and `compileKernelIr`.
The former returns `ShaderText(source)` or `ShaderSpirv(vertexWords,fragmentWords)`.
The latter receives a `KernelIR` and returns the compiled pipeline handle.
The web and Metal hosts select WGSL and MSL respectively. The explicit
`kernelWgsl`, `kernelMsl` and `kernelSpirv` inspection helpers remain available.
For direct drawing use `gpuDraw` or `gpuDrawRange` with a pipeline and bind
group. Low-level pipeline setters and numeric format converters are internal.

Use `headlessGpuHost()` in `sidra test` suites to verify math, camera framing, geometry/BVH, `ShaderStruct`/`Std140Pack`, WGSL/MSL/SPIR-V codegen, textures, `Kernel a` compilation, and draw-call recording without a browser:

```sh
MACOSX_DEPLOYMENT_TARGET=14.0 sidra check
make verify
MACOSX_DEPLOYMENT_TARGET=14.0 make test
make site
```

Run `make test-spirv` with SPIRV-Tools, `make test-metal` on Apple hardware
and `make probe-web` for the WasmGC device test. Serve the repository root
on localhost and open [the test page](../tests/device/web.html) in hardware
WebGPU Chrome. Both device tests run the [same workload](../tests/device/probe.sdr)
and compare scans, candidate pairs, indirect execution and an MRT pixel.

To run the same `src/` natively on **macOS / iOS (Zero-C Apple Metal)** alongside **Web (WebGPU)**:
- `web/main.sdr`: calls `three.host.webGpuHost()` (`sidra build --target wasm-gc`)
- `native/main_macos.sdr`: calls `three.host_macos.runMacosWindow` or `three.host_metal.metalOffscreenHost` (`sidra build --target native`)
- iOS: calls `three.host_ios.attachIosMetalLayer` on a `UIView`'s `CAMetalLayer` (`sidra build --target ios-app`)
- SPIR-V 1.3 binary modules are emitted directly by `three.codegen_spirv` (`emitSpirvVertex`, `emitSpirvFragment`) and `three.compute.kernelSpirv`.

See [`examples/shader_lab/src/scene.sdr`](../examples/shader_lab/src/scene.sdr) and [`examples/shader_lab/native/main_macos.sdr`](../examples/shader_lab/native/main_macos.sdr) for a complete dual-target WebGPU + Zero-C macOS Metal reference.
