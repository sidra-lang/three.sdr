.PHONY: check test showcase serve

check:
	MACOSX_DEPLOYMENT_TARGET=14.0 sidra check

test:
	MACOSX_DEPLOYMENT_TARGET=14.0 sidra test

showcase:
	cd examples/stocking_tears && sidra build --target wasm-gc -o build/web/stocking_tears.wasm
	MACOSX_DEPLOYMENT_TARGET=14.0 sidra run --no-project examples/stocking_tears/scripts/pack_asset.sdr examples/stocking_tears/assets/legs_pack.bin examples/stocking_tears/build/web
	rm -f examples/stocking_tears/build/web/legs_pack.bin

serve: showcase
	cd examples/stocking_tears/build/web && python3 -m http.server 8742 --bind 127.0.0.1
