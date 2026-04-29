.PHONY: help build info clean

SCHEME         := gigaamkit
DERIVED        := .xcode-derived
CONFIGURATION  := Release
ARCH           := arm64

MLX_BUNDLE_SRC := $(DERIVED)/Build/Products/$(CONFIGURATION)/mlx-swift_Cmlx.bundle
MLX_BUNDLE_DST := .build/arm64-apple-macosx/release/mlx-swift_Cmlx.bundle
CLI            := .build/arm64-apple-macosx/release/gigaamkit

help:
	@echo ""
	@echo "GigaAM v3 MLX"
	@echo ""
	@echo "  make build       build CLI (xcodebuild + copy metallib)"
	@echo "  make info        run CLI --info"
	@echo "  make clean       remove .build and .xcode-derived"
	@echo ""

build:
	@echo "── Step 1: xcodebuild (generates MLX metallib) ──────────"
	xcodebuild \
	  -scheme $(SCHEME) \
	  -destination 'platform=macOS,arch=$(ARCH)' \
	  -derivedDataPath $(DERIVED) \
	  -configuration $(CONFIGURATION) \
	  SWIFT_COMPILATION_MODE=wholemodule \
	  SWIFT_ENABLE_INCREMENTAL_COMPILATION=NO \
	  COMPILER_INDEX_STORE_ENABLE=NO \
	  build 2>&1 | grep -E "^(Build|error:|warning:|note:)" || true

	@echo ""
	@echo "── Step 2: swift build -c release ───────────────────────"
	swift build -c release

	@echo ""
	@echo "── Step 3: copy MLX metallib bundle ─────────────────────"
	@if [ ! -d "$(MLX_BUNDLE_SRC)" ]; then \
	  echo "ERROR: MLX bundle not found at $(MLX_BUNDLE_SRC)"; \
	  exit 1; \
	fi
	@rm -rf "$(MLX_BUNDLE_DST)"
	@cp -R "$(MLX_BUNDLE_SRC)" "$(MLX_BUNDLE_DST)"
	@echo "Copied: $(MLX_BUNDLE_SRC)"
	@echo "    ->  $(MLX_BUNDLE_DST)"

	@echo ""
	@echo "── Done ─────────────────────────────────────────────────"
	@echo "Binary: $(CLI)"
	@echo ""

info: build
	$(CLI) --model-dir Models/GigaAM-v3-MLX --info

clean:
	rm -rf .build .xcode-derived