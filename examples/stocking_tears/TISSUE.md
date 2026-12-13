# Shallow leg layer

In pull mode, drag the upper band of a high sheer, high cotton or crew sock along the leg. A short stroke on sheer fabric below the band shears the knit. A longer stroke lifts it. Cutting still works in the original material coordinates and respects the protected courses.

## Coordinates and time

The four authored targets represent equilibria under gravity. The deep boundary follows the posed last. Each 1/360 s tick uses the difference between successive bone increments to drive the layer. Applying gravity again would sag the resting targets twice. The clock keeps fractional ticks and caps a frame at 50 ms after an interruption. It advances the skirt and awake knit on the same grid, with persistent parity for the alternate-tick hinge solve.

The skirt and membrane retain their local rest metrics. During a step the membrane transports its offset and velocity with the moving last. The full membrane contact solve resumes after transport. The leg layer and pressure band continue throughout. Skin, toe cover and the split render surface each have a separate world-space destination. The camera, shadow and transmission passes use these destinations directly. The skirt retains its own local-to-world transform.

## Model and numerical limits

* Each leg has 24 periodic sectors and 100 courses at 0.006 V spacing. Atlas points use barycentric interpolation of the four pose meshes. Fixed material samples keep the original detail as a residual when embedding the displacement. The tangent frame includes derivatives of the displacement. The magnitude of the skin tangent's fourth component carries the inverse fabric slide for skin texture lookup. Its sign still identifies the leg.
* Each 24 mm column uses the reduced deformation gradient `F = I + u ⊗ n / d`, so `J = 1 + dot(u,n)/d`. The deep face is kinematic. The shear modulus is 650 Pa divided by regional compliance and the reference density is 1,000 kg/m³. A linearized compliant projection integrates the Neo-Hookean column energy with damping and neighbour shear. Ten adjacent equal-reference-area columns share a volume multiplier. A 9 mm displacement limit bounds compression even on abrupt pose changes. Volume and J in tests refer to this reduced model. They do not measure volumes of arbitrary tetrahedra in the visible mesh.
* A sector measures the moving circumference and a reference circumference on the neutral atlas. Tension follows extension over the shortened free length. Pressure follows the mean-curvature approximation `p = Nθ/r`. Six courses share the positional impulse with denominator `w_band + Σ b² w_skin`. Tangential sticking has a slowly relaxing anchor and a kinetic Coulomb limit. Axial sleeve stiffness and handle compliance are condensed into tangential mobility.
* A unique subset of original membrane vertices exchanges impulses with the tissue before envelope projection. New tear vertices continue to use the existing envelope. A separated point receives zero traction. Normal and shear reactions are transported back to the local membrane frame. The band has one writer per angular sector. Needle sites have one owner per original vertex. The predictor, contact and regional projection run in separate dispatches with at most seven storage buffers.
* Opposed leg samples use a bounded ring search and signed tangent-plane projection with compliance sharing. This discrete approximation can miss a contact between samples. The proxy used for initial picking follows bones without GPU readback.

## Intact stockings

Pull a cotton band down about 24 mm, let go and switch to the feet view. Pull the displaced band up to remove the extra length. The velvet tights have no free upper band. All three opaque styles use a separate 24 × 100 shell per leg, with two passes each tick. The first gathers immutable neighbours, the second projects contact and writes both the shell and the predicted tissue at the same chart address. No intact garment enters the fracture solver.

The shell stores two in-plane displacements and outward clearance in metres. It uses distinct course and wale stiffness, transverse shear, a fourth-difference bending term, projected gravity and damped tick increments. Wale springs use the posed edge lengths and a neutral reference near the ankle. Compression admits transverse buckling. A small loop imperfection breaks symmetry. Long-range sleeve extension is condensed into a sliding axial mode that fades into the fitted foot. The backing has a bounded frictional displacement history. A second drag starts at the arrested course.

There is one visible envelope over the anatomical chart. UV advection transports material, while the simulated gap and its derivatives displace the outer boundary and turn its normal. The shader adds the wall gauge and rounded lip. Clearance is constrained to 0–8 mm. The fitted toe cover spans the digit gaps. This model represents attached hosiery and local folds. It cannot represent overhanging rolls, an inside-out sock or a freely hanging toe.

## Optical paths

The translucent mesh computes stretch and shear from incident faces before subdivision. It uses pose zero through the fracture origin map, keeping the reference fixed through pose changes. A 64 × 64 table integrates projected filament widths over loop inclination. Its two channels encode the open fractions of crossing yarn families. Both light and eye sample them using the projected pitches. Two cylinder lobes and a small forward term share the covered fraction. The high-sample reference tests the approximation to this geometric model. It does not establish transmission for a particular measured fabric.

The four 512² maps use linear mips. The silk red channel averages open area. Skin and knit store mean slopes and the trace of the second moment. The wool map stores height and a transverse slope moment. Skin pigment and blood variation use a reduced two-depth absorption model.

Desktop shadows search for blockers in light space and scale the PCF footprint with linear blocker distance. Small viewports use fixed PCF. For a projected 0.45 mm radius of at least one pixel on desktop, a signed linear depth and normal guide separates legs and masks opaque knit. The diffuse prepass feeds two nine-tap RGB filters before skin specular and sheer composition. Three extra RGBA16F targets cost 24 bytes per pixel while active. Their lifetimes follow the viewport and zoom.

## Reproduction

Run `make test` and `make test-spirv` from the repository root. On macOS the former includes Metal readback. The test drives a 10 mm handle ramp, release and a crossing step at three frame rates. It compares 90 common timestamps, measures all 4,800 nodes against the pre-drag reference and bins positive post-projection penetration depths at 0.01 mm resolution. A separate controlled membrane sample checks the shared impulse and separation. The browser demo has no tissue readback in its frame loop.

The aperture test compares quantised, bilinearly filtered samples with 128 inclinations and 256 rays per family, checks a cosine-weighted hemispherical bound and tests mip moments. Metal measures the actual table at equal-area orthogonal stretches. The tissue test drives both cotton lengths through two pull/release cycles and reads ankle clearance. The Metal outfit test checks 160 combinations for a black/white response and measures adjacent-frame display luma RMS inside a moving leg. It also exercises close-up entry and exit. Inspect screenshots separately for local fit and seam defects.
