# Third-Party 3D Asset Attribution

`assets/legs_pack.bin` (binary `S3M2` multi-pose mesh pack) combines:

1. **Blender Studio Human Base Meshes Bundle (v1.4.1)** (`GEO-body_female_stylized`) — **CC0 1.0 Universal (Public Domain Dedication)**:
   - Source: <https://www.blender.org/download/demo-files/#assets> (`human-base-meshes-bundle-v1.4.1.zip`)
   - License: CC0-1.0 (<https://creativecommons.org/publicdomain/zero/1.0/>)
   - Used for the lower-body quad topology and foot geometry. The forefoot was remodeled as a continuous rounded toe box for close-fitting hosiery, with the instep, arch and heel retained and refined.
2. **Parametric Anatomical Proportions & Pleated Skirt Surface**:
   - Leg, knee, thigh, pelvis, cropped waist/navel, and 18-pleat double-stripe mini-skirt contours modeled parametrically after the user-supplied reference (`play.liyue.io/filament/`).
   - Baked with 4 articulated GPU-morphable poses (`并拢`, `前后`, `内八`, `踮脚`), back-seam stocking UVs, an offset nylon shell, and four-neighbor topology for `kernel.sdr` GPU normal updates during stretching.
