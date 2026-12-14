.PHONY: check verify test test-spirv showcase shader_lab shader_lab-metal stocking-metal site serve serve-site

check:
	MACOSX_DEPLOYMENT_TARGET=14.0 sidra check

verify:
	MACOSX_DEPLOYMENT_TARGET=14.0 sidra verify --timeout 30000

test:
	MACOSX_DEPLOYMENT_TARGET=14.0 sidra test
	cd examples/stocking_tears && MACOSX_DEPLOYMENT_TARGET=14.0 sidra test
	if [ "$$(uname -s)" = Darwin ]; then cd examples/stocking_tears/native && MACOSX_DEPLOYMENT_TARGET=14.0 sidra test; fi

test-spirv:
	@set -e; tmp=$$(mktemp -d); trap 'rm -rf "$$tmp"' EXIT; \
	MACOSX_DEPLOYMENT_TARGET=14.0 THREE_SPIRV_TEST_DIR="$$tmp" sidra test; \
	(cd examples/stocking_tears && MACOSX_DEPLOYMENT_TARGET=14.0 THREE_SPIRV_TEST_DIR="$$tmp" sidra test); \
	for shader in "$$tmp"/*; do echo "Validating $$shader"; spirv-val --target-env vulkan1.1 "$$shader"; done

showcase:
	cd examples/stocking_tears && sidra build --target wasm-gc -o build/web/stocking_tears.wasm

shader_lab:
	cd examples/shader_lab && sidra build --target wasm-gc -o build/web/shader_lab.wasm

shader_lab-metal:
	cd examples/shader_lab/native && MACOSX_DEPLOYMENT_TARGET=14.0 sidra build --target native -o ../build/shader_lab_metal

stocking-metal:
	cd examples/stocking_tears/native && MACOSX_DEPLOYMENT_TARGET=14.0 sidra build --target native -o ../build/stocking_tears_metal

site: showcase shader_lab
	rm -rf dist
	mkdir -p dist/demos/woven_elastica dist/demos/shader_lab
	cp -R site/. dist/
	cp examples/stocking_tears/build/web/stocking_tears.wasm examples/stocking_tears/build/web/stocking_tears.mjs examples/stocking_tears/build/web/three.js examples/stocking_tears/build/web/index.html dist/demos/woven_elastica/
	cp examples/shader_lab/build/web/shader_lab.wasm examples/shader_lab/build/web/shader_lab.mjs examples/shader_lab/build/web/three.js examples/shader_lab/build/web/index.html dist/demos/shader_lab/
	touch dist/.nojekyll

serve: showcase
	cd examples/stocking_tears/build/web && python3 -m http.server 8742 --bind 127.0.0.1

serve-site: site
	cd dist && python3 -m http.server 8743 --bind 127.0.0.1

.PHONY: test-metal probe-web
# Keep test dependencies in sync with the library without a separate version pin.
test-metal probe-web:
	mkdir -p build/$@
	{ echo 'name = "probe_device"'; echo 'src_dir = "../../tests/device"'; \
	  echo 'entry = "../../tests/device/$(if $(filter test-metal,$@),metal,web).sdr"'; \
	  echo '[deps]'; echo 'three = { path = "../.." }'; grep '^kernel =' sidra.toml; \
	  echo '[target.wasm-gc]'; echo 'owns_main = true'; echo 'exports = ["probe_submit", "probe_verify"]'; \
	} > build/$@/sidra.toml
	cd build/$@ && MACOSX_DEPLOYMENT_TARGET=14.0 $(if $(filter test-metal,$@),sidra run,sidra build --target wasm-gc -o probe.wasm)
