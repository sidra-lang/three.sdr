# AGENTS.md — `examples/stocking_tears` Rules

Rules specific to the **Stocking Tears & Pleated Skirt** procedural WebGPU showcase. All rules in the root [`../../AGENTS.md`](../../AGENTS.md) also apply.

---

## 1. Pure-Sidra Procedural Invariant

- **100% Procedural**: All anatomy meshes (4 articulated poses), sheer stocking meshes, solidified knife-pleat skirt, waistband, waist cap, and studio floor are generated in pure Sidra (`src/model_coefficients.sdr`, `src/surface_model.sdr`, `src/studio_model.sdr`, `src/generated_model.sdr`).
- **No External Binary Assets**: Never reintroduce external mesh packs (`legs_pack.bin`, `legs_base.s3z`, `legs_poses.s3z`, `.obj`/`.glb` downloads) or binary asset decoders in `host/web/three.js`.
- **No Showcase Logic in `host/web/three.js`**: Keep all showcase interaction, picking, dragging, camera presets, and simulation inside `examples/stocking_tears/src/`.
- **Clean Lockfiles**: Do not commit unrelated or untracked `sidra.lock` changes.

---

## 2. Module Responsibilities

| File | Responsibility |
| --- | --- |
| `src/scene_config.sdr` | Shared physical, rendering, and pose/camera constants (single source of truth for Sidra & WGSL via `three.shader.wgslConst*`) |
| `src/model_coefficients.sdr` | Parametric pose/surface coefficients |
| `src/surface_model.sdr` | Loop subdivision + periodic-U seam unwrapping (`three.geometry.LoopPlan`, `SeamUnwrapPlan`) |
| `src/studio_model.sdr` | Studio floor, waist cap (`meshSlicePlaneCap`), and pull gizmo geometry |
| `src/generated_model.sdr` | 4-pose anatomy + stocking rest mesh assembly |
| `src/materials.sdr` | Seamless procedural weave/tartan/skin textures via `three.texture` |
| `src/stocking.sdr` | Knit membrane simulation, split topology, stress-driven tears and ladder fields |
| `src/knit_surface.sdr` | GPU render subdivision, incident-face normals, UV tangents and area stretch |
| `src/cloth.sdr` | Knife-pleat skirt topology, rest state, `PosePolarCollider` baking, and XPBD stepping |
| `src/shaders.sdr` | All 6 render shaders in pure-Sidra `three.shader_ir` (zero WGSL/MSL strings; lowers to WGSL, MSL, and SPIR-V) |
| `src/scene.sdr` | Platform-agnostic app state, picking (`three.geometry.pickNearest`), drag/tear/pin state machine, camera framing, and `stockingAppCallbacks` |
| `web/main.sdr` | Thin 20-line WebGPU WasmGC entrypoint (`webGpuHost()`) |
| `native/main_macos.sdr` | Thin Zero-C native macOS Apple Metal entrypoint (`metalOffscreenHost` / `runMacosWindow`) |

---

## 3. Pleated Skirt Physics Invariants (`src/cloth.sdr`)

The skirt solver uses **variational conservative small-step XPBD** at fixed substep `h = 1/360 s`, composed from `three.xpbd` kernels:

1. 2-color symmetric weft/diagonal edge constraints (`xpbdEdgePairsKernel`)
2. 3-color signed dihedral crease bending (`xpbdDihedralKernel`)
3. Symmetric pleat-layer thickness contact & radial inner bound (`xpbdInnerBoundKernel`, `xpbdHemProfileKernel`)
4. Symmetric over-relaxed warp sweeps + unilateral root reach limit (`xpbdWarpSweepKernel`)
5. Polar body collision + Coulomb friction (`xpbdCollidePolarKernel` against `PosePolarCollider`)
6. Synchronized 3D shell normal, lining, and rim updates (`xpbdNormalsShellKernel` using `meshVertSlice` to avoid storage buffer aliasing)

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
   - Material modes: black sheer (`black`), white sheer (`white`), and studio mannequin (`mannequin`).
   - Interactions: stocking pull & tear/ladder formation, skirt drag/pin/release, orbit rotation, and two-finger pinch zoom.
