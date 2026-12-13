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
* Opposed leg samples use a bounded ring search and signed tangent-plane projection with compliance sharing. This discrete approximation can miss a contact between samples. The proxy used for initial picking follows bones without GPU readback. Cotton uses an embedded surface and a moving band. Free-standing cotton folds would require additional cloth degrees of freedom.

## Reproduction

Run `make test` and `make test-spirv` from the repository root. On macOS the former includes Metal readback. The test drives a 10 mm handle ramp, release and a crossing step at three frame rates. It compares 90 common timestamps, measures all 4,800 nodes against the pre-drag reference and bins positive post-projection penetration depths at 0.01 mm resolution. A separate controlled membrane sample checks the shared impulse and separation. The browser demo has no tissue readback in its frame loop.
