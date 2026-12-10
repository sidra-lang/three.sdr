.PHONY: check verify test showcase shader_lab shader_lab-metal stocking-metal site serve serve-site

check:
	MACOSX_DEPLOYMENT_TARGET=14.0 sidra check

verify:
	MACOSX_DEPLOYMENT_TARGET=14.0 sidra verify

test:
	MACOSX_DEPLOYMENT_TARGET=14.0 sidra test

showcase:
	cd examples/stocking_tears && sidra build --target wasm-gc -o build/web/stocking_tears.wasm
	cd examples/stocking_tears/build/web && rm -f legs_pack.bin legs_base.s3z legs_poses.s3z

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
	cp -R examples/stocking_tears/build/web/. dist/demos/woven_elastica/
	cp -R examples/shader_lab/build/web/. dist/demos/shader_lab/
	touch dist/.nojekyll

serve: showcase
	cd examples/stocking_tears/build/web && python3 -m http.server 8742 --bind 127.0.0.1

serve-site: site
	cd dist && python3 -m http.server 8743 --bind 127.0.0.1
