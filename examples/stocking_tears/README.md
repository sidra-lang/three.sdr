# Woven Elastica

Select tights or thigh-high sheer, cut a short slit below the reinforced courses, then switch to pull. Zoom over the slit and pull on the fabric beside one end. Release it, wait for the aperture to settle, then increase the load. The two banks can close over the rungs while they remain mechanically connected. Right-drag or use two fingers to inspect the opening from another direction. Use **I** for the underlying deformed surface.

## Mechanics

`garment.sdr` separates the surface response, directional fracture work and optional stitch law. The fitted triangle mesh carries elastic energy, bending and contact at a fixed 360 Hz. Direct cutting is an imposed separation. Stress rupture compares the area under a triangular traction–opening law with the course/wale mixture of critical work per metre. Multiplying each by the same reference crack length makes the criterion independent of the chosen edge length. The preset values are synthetic.

`ladder.sdr` and `stocking.sdr` keep a sparse list of unsupported loops. A tip consumes the latest local course and wale forces from the asynchronous stress reduction. The reduced withdrawal coordinate integrates inertia, drag, bending and friction per tick. Each completed withdrawal transfers the loop's rest length to a tensile strand and the two neighbours. The added slack reduces the driving tension. Entering a new support edge separates the triangle fans once. Further rows on that edge have independent anchors interpolated along its two sides. A unilateral constraint transmits opposite impulses with the transpose interpolation weights. The shell supplies no cross-gap membrane stiffness.

This is a reduced model. The free-end curl and slack arc are reconstructed from the solved endpoints. The model does not integrate torsional modes of every filament. The active network holds up to 4,096 rungs, then stops adding rows until repair. The intact micro-knit follows the shell.

## Subdivision clearance

After both meshes have been posed, `clearance.sdr` builds a grid of the displaced skin points. The local normal is a weighted average over the same leg. The highest nearby projection along that normal bounds both the original knit controls and their subdivided edge samples. This accounts for skin peaks between individually feasible controls, including a fold with inward-facing relief. The kernel preserves tangential motion, split topology, material coordinates and lifted gaps. It runs once per frame before camera, emitter and yarn draws. Contact reactions still come from the mechanical surface at 360 Hz. A local surface bound cannot prove non-intersection for every possible gesture.

## Optics

The opaque scene retains a linear 4× MSAA resolve. On desktop a separate camera depth bounds the interval of visible fabric. The two front layers (four in macro) each write radiance and RGB throughput to MRT. The remainder accumulates opacity-weighted colour and optical depth. Resolve starts at the background and walks toward the camera, applying `L + T * behind` before the single display transform. The tail approximates order. The desktop emitter has two depth-tested sheets per leg. It uses scalar interception, with the geometric rungs also present in the foreground light pass.

On a narrow viewport (width below 620 or height below 510 CSS pixels), silk and instanced rungs blend directly into the linear MSAA pass. The back faces draw first, then the front faces and rungs. This approximates order and colour transmission in overlapping folds. Narrow launches use one 512² emitter tile per leg, a shorter rectangular visibility filter and eight skin specular samples. Desktop keeps 24. The mesh and lighting allocations follow launch dimensions so rotation preserves a live tear. Camera layers and frame budgets follow the current viewport. A stationary narrow view can present the last resolved film until input or a camera change.

At high projected pitch, `stitches.sdr` compacts the material lattice into an indirect draw of curved yarn strips. The central 54 mm radius detail region fades to integrated coverage. Radius, projection, grazing angle and rim weight control the transition. The visible cell buffer is bounded at 65,536 entries. Narrow views skip gathering below 1.8 projected pixels per millimetre at the target and limit close-ups to 32,768 cells. Fracture rungs use their own draw at every distance. The coverage estimate uses a mean projected length per cell. Cotton uses relief, raised stitches and sparse flyaway fibres. Velvet stores two tilt components and compression on the draw mesh. The transfer constants and dye parameters have no measured swatch calibration.

Only diffuse skin irradiance passes through the half-resolution separable filter. Its unfiltered visibility channel feeds the full-resolution, two-lobe oil response. The tissue embedding transports the skin tangent with the local deformation gradient.

## Checks

From the repository root, run `make check verify test test-spirv site`. On macOS also run `make stocking-metal shader_lab-metal`. The macOS portion of `make test` uses real Metal when available. It draws unsorted translucent planes against a depth blocker, compares the channels to a front-to-back reference, and reads back the response of a brushed and released patch. The portable tests check length accounting, stopping and resuming, intact styles, protected courses and the mean projected LOD estimate. The LOD estimate is a cell integral, separate from camera captures of moving cloth.
