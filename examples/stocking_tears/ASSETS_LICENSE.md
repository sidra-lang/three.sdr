# Third-Party 3D Asset Attribution

`assets/legs_pack.bin` (binary `S3M2` multi-pose mesh pack) combines:

1. **Blender Studio Human Base Meshes Bundle (v1.4.1)** (`GEO-body_female_realistic`) — **CC0 1.0 Universal (Public Domain Dedication)**:
   - Source: <https://www.blender.org/download/demo-files/#assets> (`human-base-meshes-bundle-v1.4.1.zip`)
   - License: CC0-1.0 (<https://creativecommons.org/publicdomain/zero/1.0/>)
   - Used for the watertight quad topology and sculpted 5-toe foot geometry (1-level exact Catmull-Clark quad subdivision, gentle toe alignment, and seamless ankle blend).
2. **Parametric Anatomical Proportions & Pleated Skirt Surface**:
   - Leg, knee, thigh, pelvis, cropped waist/navel, and 18-pleat double-stripe mini-skirt contours modeled parametrically after the user-supplied reference (`play.liyue.io/filament/`).
   - Baked with 4 articulated GPU-morphable poses (`并拢`, `前后`, `内八`, `踮脚`), back-seam cylindrical stocking UVs, sheer nylon shell with gentle inter-toe bridging, and 4-neighbor quad topology for `kernel.sdr` GPU live normal recomputation.
