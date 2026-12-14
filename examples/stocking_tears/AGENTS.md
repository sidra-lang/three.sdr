# AGENTS.md — `examples/stocking_tears` Rules

Rules specific to the **Stocking Tears & Pleated Skirt** procedural WebGPU & Metal showcase. All rules in the root [`../../AGENTS.md`](../../AGENTS.md) also apply.

---

## 1. Pure-Sidra Procedural Invariant

- **100% Procedural**: All anatomy meshes (4 articulated poses), sheer stocking meshes, solidified knife-pleat skirt, waistband, waist cap, and studio floor are generated in pure Sidra (`src/model_coefficients.sdr`, `src/surface_model.sdr`, `src/studio_model.sdr`, `src/generated_model.sdr`).
- **No External Binary Assets**: Never reintroduce external mesh packs (`legs_pack.bin`, `legs_base.s3z`, `legs_poses.s3z`, `.obj`/`.glb` downloads) or binary asset decoders in `host/web/three.js`.
- **No Showcase Logic in `host/web/three.js`**: Keep all showcase interaction, picking, dragging, camera presets, and simulation inside `examples/stocking_tears/src/`.
- **Clean Lockfiles**: Never commit `sidra.lock` files.

---

## 2. Module Responsibilities

| File | Responsibility |
| --- | --- |
| `src/scene_config.sdr` | Shared physical, rendering and `FrameUniforms` (`ShaderStruct` + `Std140Pack`) definitions |
| `src/model_coefficients.sdr` | Parametric pose, body/nylon surface, and waistband coefficients |
| `src/surface_model.sdr` | Loop subdivision (`three.geometry.LoopPlan`) + demo 6-channel periodic-U seam unwrapping |
| `src/studio_model.sdr` | Knife-pleat skirt (outer/lining/hem rim), waistband, studio floor, waist crop cap, and pull gizmo geometry |
| `src/generated_model.sdr` | 4-pose anatomy and stocking rest mesh assembly |
| `src/garment.sdr` | Chart, pattern family, anisotropic response, gauge, friction, fracture and optical parameters |
| `src/hosiery.sdr` | Style ADT, physical gauges, material coordinates and shared tear limits |
| `src/cuff_mesh.sdr` | Pose-invariant subdivision at welt and skin compression courses |
| `src/fabric.sdr` | Typed shader IR for thickness, ribbed cotton, velvet and welt relief |
| `src/materials.sdr` | Periodic 512² skin and textile fields with linear coverage and slope moments |
| `src/aperture.sdr` | Directional loop aperture, projected pitch and transmission shared by camera and emitter |
| `src/diffusion.sdr`, `src/closeup.sdr` | Desktop skin-only diffusion guide, separable passes and transient targets |
| `src/xpbd.sdr` | Staged variational conservative cloth XPBD combinators (`GridTopo`, 2-color edges, 3-color dihedral, warp sweep, seam velocity) |
| `src/fracture.sdr` | Dynamic `FractureMesh` topological vertex splitting, conformal Red-Green refinement, exact conformal plane splitting, geodesic weights, and rim marking |
| `src/tri_coloring.sdr` | Incremental `O(k_local)` bitmask conflict-free triangle coloring for GPU FEM buckets |
| `src/hinge_coloring.sdr` | Incremental `O(k_local)` canonical oriented hinge pool & bitmask conflict-free coloring for GPU thin-shell bending |
| `src/contact.sdr` | Spatial grid, closest features, contact history, paired impulses and plane limits |
| `src/clearance.sdr` | Shared gauge profile, posed skin grid and one-sided clearance of the subdivided knit |
| `src/volume.sdr` | Tetrahedral skin, deep attachment, local block solve and pose volume guard |
| `src/cloth.sdr` | Knife-pleat skirt XPBD assembly and hem light profile |
| `src/stocking_kernels.sdr` | Orthotropic membrane block assembly, thin-shell bending, directional stress peaks and pose transport |
| `src/stocking.sdr` | Pattern and opaque draw ranges, shared geodesic pinch, dynamic `fracture.FractureMesh` lifecycle, GPU buffer growth, stress-driven Mode-I crack propagation, blade slashing, and 360 Hz stepping |
| `src/ladder.sdr` | Irreversible slip, natural length transfer, persistent anchor pairs and unilateral bridge forces |
| `src/stitches.sdr`, `src/yarn.sdr` | GPU compaction of projected material cells, indirect stitch geometry, instanced rungs and emitter coverage |
| `src/nap.sdr` | Material-space pile tilt, compression, relaxation and directional response |
| `src/layers.sdr`, `src/peel.sdr` | Camera depth intervals, MRT RGB reflection and transmission, weighted tail and screen-space resources |
| `src/knit_surface.sdr` | GPU render subdivision, incident-face normals, UV tangents, and material-frame strain over split FEM indices |
| `src/stance.sdr` | Planted weight-transfer stance skinning, footwork transitions, and cursor local/world transforms |
| `src/lighting.sdr`, `src/photometry.sdr` | Rectangular emitter, rectangular PCSS with per-leg transmission, studio SH, prefiltered octahedron, DFG and diffusion tables |
| `src/passes.sdr` | Offscreen target ownership, resize, bindings and pass descriptors |
| `src/fascia.sdr` | Regional fascia depth, bone packets, anatomical landmarks and tick accumulator |
| `src/tissue.sdr` | Shared solver assembly, contact packing, tetrahedral step bound and world-space output |
| `src/cuff_trial.sdr` | Isolated axisymmetric contact patch and analytic equilibrium reference |
| `src/shaders.sdr` | Surface, depth, transmission and display shaders in pure-Sidra `three.shader_ir` (zero WGSL/MSL strings; lowers to WGSL, MSL, and SPIR-V) |
| `src/scene.sdr` | Platform-agnostic app state, BVH picking (`three.bvh.pickNearest`), drag/tear/pin state machine, camera framing, and `stockingAppCallbacks` |
| `web/main.sdr` | Thin 27-line WebGPU WasmGC entrypoint (`webGpuHost()`) |
| `native/main_macos.sdr` | Thin Zero-C native macOS Apple Metal entrypoint (`metalOffscreenHost` / `runMacosWindow`) |

---

## 3. Pleated Skirt Physics Invariants (`src/cloth.sdr`)

The skirt solver uses **variational conservative small-step XPBD** at fixed substep `h = 1/360 s`, composed from `src/xpbd.sdr` + skirt kernels:

1. 2-color symmetric weft/diagonal edge constraints (`xpbdEdgePairsKernel`)
2. 3-color signed dihedral crease bending (`xpbdDihedralKernel`)
3. Symmetric pleat-layer thickness contact (`buildPleatLayerContactKernel`)
4. Symmetric over-relaxed warp sweeps + unilateral root reach limit (`xpbdWarpSweepKernel`)
5. Shared surface contact and Coulomb friction before skirt and knit velocity updates (`tissue.solveLayer`)
6. Synchronized 3D shell normal, lining, and rim updates (`buildSkirtNormalsShellKernel` using `meshVertSlice` to avoid storage buffer aliasing)

**Forbidden Physics Hacks**:
- Never add non-conservative normal "airbag" inflation forces.
- Never add bidirectional circumferential compression springs.
- Never scale constraint stiffness with variable frame `dt` (always substep at fixed `h`).
- Never add timed post-startup stiffening patches.

---

## 4. Visual & Functional Verification

After any geometry, shader, physics, or interaction edit:

1. Rebuild with `make showcase` (and `make site` before opening a PR).
2. Verify in a real WebGPU browser with **0 console / WGSL / WebGPU validation errors**:
   - All 4 articulated poses (`pose0`..`pose3`) — check skin, stocking fit, skirt drape, and leg/waist silhouette from front, side, back, and 3/4 views.
   - Appearance modes: `tights`, `sheer`, `velvet`, `cotton`, `crew` (keys 5–9), each in `black` and `white`. Check the protected welt, intact-style guards, and both mobile HUD orientations.
   - Interactions: stocking pull & stress fracture, blade cut (`mode_cut`), `sample` / `repair`, `pin`, `wind`, skirt drag, orbit rotation, and two-finger pinch zoom.


### Testing textile changes

- Use `make test` for slip arrest/reload, length conservation, protected materials, LOD coverage and Metal readback of the 2/4-layer recurrence and pile recovery. Include new render and compute variants in `tests/hosiery_test.sdr` for `make test-spirv`.
- Keep camera and light depths independent. The opaque camera blocker, every previous peel depth and the first emitter depth are readable single-sample attachments. The opaque HDR resolve remains 4× MSAA.
- Reproduce a run by cutting below the welt, zooming over that point, pulling beside the tip, releasing, then reloading. Check that the same instance count persists after relaxation. The mesh fan owns the opening even with the macro geometry outside the view.
