# Third-Party 3D Asset Attribution

The control surfaces in `src/model_coefficients.sdr` were fitted to the earlier mesh, which used these references:

1. **Blender Studio Human Base Meshes Bundle (v1.4.1)** (`GEO-body_female_realistic`) — **CC0 1.0 Universal (Public Domain Dedication)**:
   - Source: <https://www.blender.org/download/demo-files/#assets> (`human-base-meshes-bundle-v1.4.1.zip`)
   - License: CC0-1.0 (<https://creativecommons.org/publicdomain/zero/1.0/>)
   - Used for the lower-body topology, ankle bones, arch, instep and five individual toes. The skin retains the interdigital spaces. A separate continuous stocking surface spans the toe pads, and the picking proxy follows the same outer shape. One shared neutral leg defines the thigh, knee, calf, ankle and foot on both sides. Its proportions follow the supplied footage. The skin, toe envelope and picking proxy are mirrored before posing.
   - Dan Ulrich's separate `Foot - Realistic` mesh from the same bundle supplied cross-sections for the heel, ankle, and forefoot and landmarks for the toe row.
2. **MakeHuman Community Adult Female Base Mesh** — **CC0 1.0 Universal (Public Domain Dedication)**:
   - Source: <https://github.com/makehumancommunity/makehuman> (`base.obj` and the `asian-female-young.target` shape).
   - License: <https://github.com/makehumancommunity/makehuman/blob/master/LICENSE.md#c-the-license-for-the-bundled-assets>.
   - Toe landmarks from the shaped mesh guided the spacing and length of the demo's toes. The original mesh topology carries the updated shape through all four demo poses.
3. **Parametric Anatomical Proportions & Pleated Skirt Surface**:
   - Leg, knee, thigh, pelvis, cropped waist/navel, and 18-pleat double-stripe mini-skirt contours modeled parametrically after the user-supplied reference (`play.liyue.io/filament/`).
   - Fitted to four articulated GPU-morphable poses (`并拢`, `前后`, `内八`, `踮脚`), back-seam stocking UVs, an offset nylon shell, and four-neighbor topology for `kernel.sdr` GPU normal updates during stretching.
