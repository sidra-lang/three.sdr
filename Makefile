.PHONY: check test showcase shader_lab site serve serve-site

check:
	MACOSX_DEPLOYMENT_TARGET=14.0 sidra check

test:
	MACOSX_DEPLOYMENT_TARGET=14.0 sidra test

showcase:
	cd examples/stocking_tears && sidra build --target wasm-gc -o build/web/stocking_tears.wasm
	cd examples/stocking_tears/build/web && rm -f legs_pack.bin legs_base.s3z legs_poses.s3z

shader_lab:
	cd examples/shader_lab && sidra build --target wasm-gc -o build/web/shader_lab.wasm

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
