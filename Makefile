.PHONY: check test showcase serve

check:
	MACOSX_DEPLOYMENT_TARGET=14.0 sidra check

test:
	MACOSX_DEPLOYMENT_TARGET=14.0 sidra test

showcase:
	cd examples/stocking_tears && sidra build --target wasm-gc -o build/web/stocking_tears.wasm
	cd examples/stocking_tears/build/web && rm -f legs_pack.bin legs_base.s3z legs_poses.s3z

serve: showcase
	cd examples/stocking_tears/build/web && python3 -m http.server 8742 --bind 127.0.0.1
