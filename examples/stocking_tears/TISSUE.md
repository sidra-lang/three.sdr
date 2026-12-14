# Garment and body contact

Use the pull tool to lift the welt. Press **I** to inspect the underlying geometry while the simulation continues. This view shades the deformed skin from the geometric normal alone and hides the garment and handle. Press **I** again to restore the studio materials. Pull a cotton binding straight down to gather the sock. An oblique gesture grabs a local patch.

## Material and time

`garment.sdr` declares the chart, panel family, anisotropic stretch, locking and bending response, mass, thickness, friction, fracture scale and optical parameters. `hosiery.sdr` maps the five HUD styles to these values. A new yarn using an existing pattern can reuse its topology and kernels. A different sewing pattern, such as a trouser leg with an open ankle, needs a panel builder and a new draw range. The current contact assembly has three ranges for skin, an outer pleated grid and a split-capable fitted shell.

The membrane reads its reference positions from pose zero through the fracture origin map. They occupy the simulation tangent slot. A split copies the reference and a new midpoint interpolates it. The rendered tangent is reconstructed independently. A level set of V defines the course in each reference triangle, with a material-edge fallback at chart singularities. `Dm^-1` includes the fitted-to-natural length ratios. Heel and toe corrections vary the metric along V. They approximate shaping and do not encode discrete changes in needle count.

A new fitting resets displacement, contact history and velocity, starts slightly expanded and ramps the natural metric over 16 fixed steps. The initial fitting uses 32 steps, or 64 for the multi-tear preset. The waist supports tights. The toe and arch are free. The initialization assumes a fitted procedural mesh and does not prove that the starting shell has no intersections.

The scene carries fractional ticks. Each tick is 1/360 second. The WebGPU host uses display callbacks, with a visible-tab timer fallback for gaps over 50 ms. It tracks elapsed wall time, including excess over one update. Hidden time is excluded. The host can submit frames more often than the compositor presents them.

## Solve order

1. Move the pose targets and transport offsets and velocities in the moving frames. During articulation, a cubic determinant test in Bernstein form bounds a common scale for the transported tissue displacement. This conservative fallback can reduce deformation elsewhere on the same body.
2. Advance the pleated grid with colored edges, rest dihedrals, a warp sweep and paired pleat constraints. Assemble a membrane gradient and a symmetric positive tangent at each knit vertex with the conflict-free triangle buckets. Solve a local 3 by 3 block against inertia, gravity and the grip. The alternating hinge pass retains free-edge curl.
3. Each skin triangle has a fascia-supported fourth point. The outer nodes move in three dimensions. The synthetic depth field varies over the hips, thighs, knees, tibial crest, calf and foot. The tetrahedral energy uses a compressible Neo-Hookean shear term, a logarithmic determinant barrier and quadratic volume penalty. A fixed-bottom gradient models the deep wedge. Solve one damped local block per vertex. The model does not form a conforming multi-layer volume mesh.
4. Pack the previous and trial positions, inverse mass, thickness and frame in a shared stance frame. Hash expanded triangle AABBs. Eight lanes per vertex visit disjoint bucket entries and reduce the closest skin and nonlocal garment features. On capacity overflow the search traverses every active face. A cached interior skin feature is reusable only under compressive motion, away from moving grips and cut edges. High-curvature skin vertices also test shell interiors.
5. Project the relative normal gap and transport the tangential history. Clip to the static or sliding friction cone. A positive gap clears both multipliers. Scatter opposing barycentric corrections in fixed point. Plane limits and a determinant bound reduce step fractions with ordered integer atomic minima. Commit the corrected step before deriving velocities. Only contact transmits garment loads to the body.
6. Recompute posed skin normals and draw vertices. Cotton re-grips use asynchronous samples of the live mesh and map a barycentric hit back to its material address. No sample feeds back into the integrator.

## Numerical scope

This is a finite-iteration, split solve. The active feature cache accelerates the local support search. It does not perform exact elimination of every normal degree of freedom. The vertex–triangle manifold retains one closest support of each kind. Adjacent faces and short material offsets are filtered for self contact. The plane bounds apply to those retained features. Edge–edge continuous collision detection, a guarantee for simultaneous contacts on many layers and a certified clearance envelope for render subdivision remain open. A mesh can still catch or interpenetrate at tight folds. The substep limiter can introduce dissipation on oblique steps.

## Optical paths

The translucent mesh computes stretch and shear from incident faces before subdivision. It uses pose zero through the fracture origin map, keeping the reference fixed through pose changes. A 64 × 64 table integrates projected filament widths over loop inclination. Its two channels encode the open fractions of crossing yarn families. Both light and eye sample them using the projected pitches. Two cylinder lobes and a small forward term share the covered fraction. The high-sample reference tests the approximation to this geometric model. It does not establish transmission for a particular measured fabric.

The four 512² maps use linear mips. The silk red channel averages open area. Skin and knit store mean slopes and the trace of the second moment. The wool map stores height and a transverse slope moment. Skin pigment and blood variation use a reduced two-depth absorption model.

Both viewport sizes bound receiver-plane bias and search the rectangular emitter footprint. Filter width follows the weighted inverse-depth difference with a continuous bilinear contact limit. Two tiles hold the nearest sheer sheet of each leg. Skin and sheer use the same product of visibility and opposite-leg transmission per tap. Skin additionally integrates its own sheet with a contact tent widening under lift. Overlapping layers on one leg remain a nearest-sheet approximation. For a projected 0.45 mm radius of at least one pixel on desktop, a signed linear depth and normal guide separates legs and masks opaque knit. The diffuse prepass feeds two nine-tap RGB filters before skin specular and sheer composition. Three extra RGBA16F targets cost 24 bytes per pixel while active. Their lifetimes follow the viewport and zoom.

## Reproduction

Run `make test` and `make test-spirv` from the repository root. On macOS, the native suite reads real Metal buffers. The material test rotates a strained triangle through 256 orientations. The contact test checks 64 analytic planes, reaction balance, free slip and separation. The ring trial compares a separate axisymmetric patch to a static reference. The knit test reads the active shell, support multipliers and actual outer tetrahedra. It reports the minimum determinant ratio and total volume error at sampled configurations, including a pose round trip. The outfit suite exercises 160 pose, camera, material and color combinations.

The impulse sums in the knit test use solver units. The patch test alone reports calibrated pressure in pascals. Inspect the images separately for visual issues and use GPU timestamps for performance measurements.
