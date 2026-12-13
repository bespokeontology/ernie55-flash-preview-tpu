# SPDX-License-Identifier: Apache-2.0
# Pure-C++17 build system for ERNIE-5.5-Flash-Preview WHT128-HLUT4 Google Cloud TPU companion tools.

CXX        ?= g++
PREFIX_MAP := -ffile-prefix-map=$(CURDIR)=. -fmacro-prefix-map=$(CURDIR)=.
CXXFLAGS   := -std=c++17 -O3 -march=native -Wall -Wextra -Werror $(PREFIX_MAP)

.PHONY: all verify-cpu verify-sanitize clean

all: tools/ernie55_hf_pull tools/tpu_sanitize_verifier tpu/libernie55_cpu_avx512_hlut4.so tpu/test_cpu_hlut4

tools/ernie55_hf_pull: tools/ernie55_hf_pull.cpp include/ernie55_json.hpp
	$(CXX) $(CXXFLAGS) -pthread -Iinclude $< -o $@

tools/tpu_sanitize_verifier: tools/tpu_sanitize_verifier.cpp
	$(CXX) $(CXXFLAGS) $< -o $@

tpu/libernie55_cpu_avx512_hlut4.so: tpu/ernie55_cpu_avx512_hlut4.cpp
	$(CXX) $(CXXFLAGS) -fopenmp -shared -fPIC $< -o $@

tpu/test_cpu_hlut4: tpu/ernie55_cpu_avx512_hlut4.cpp
	$(CXX) $(CXXFLAGS) -fopenmp -DERNIE55_CPU_HLUT4_MAIN $< -o $@

verify-cpu: tpu/test_cpu_hlut4
	./tpu/test_cpu_hlut4

verify-sanitize: tools/tpu_sanitize_verifier
	./tools/tpu_sanitize_verifier .

clean:
	rm -f tools/ernie55_hf_pull tools/tpu_sanitize_verifier tpu/libernie55_cpu_avx512_hlut4.so tpu/test_cpu_hlut4

# ============================================================================
# Unified ISO/IEC 27001:2022, ISO/IEC 42001:2023, IEC 62304 4-SOUP,
# Hash-Only NIST FIPS 205 (SLH-DSA), Kolmogorov-Cramer-Dumitrescu &
# Stage-14 California Statutory + 22-Standard ISO/FDA/NIST Conformity Gate
# ============================================================================
ISO_CXX      ?= g++
ISO_CXXFLAGS := -std=c++17 -O3 -Wall -Wextra -Werror -fPIE -pie -Wl,-z,relro,-z,now -Wl,-z,noexecstack -ffile-prefix-map="$(CURDIR)"=.
ISO_PACK_DIR := iso-audit-pack
ISO_REC_DIR  := $(ISO_PACK_DIR)/receipts
ISO_ART_DIR  := $(ISO_PACK_DIR)/artifacts
DAEMON_ELFS  ?= --elf bin/iso_evidence_verifier --elf bin/kolmogorov_dumitrescu_metrology_verifier --elf bin/iso_conformance_pdf --elf bin/california_statutory_verifier

.PHONY: iso-tools california-audit iso-evidence iso-clean

bin/california_statutory_verifier: tools/california_statutory_verifier.cpp
	@mkdir -p bin
	$(ISO_CXX) $(ISO_CXXFLAGS) tools/california_statutory_verifier.cpp -o bin/california_statutory_verifier

iso-tools: bin/california_statutory_verifier
	@mkdir -p bin $(ISO_REC_DIR) $(ISO_ART_DIR)
	$(ISO_CXX) $(ISO_CXXFLAGS) tools/iso_evidence_verifier.cpp -o bin/iso_evidence_verifier
	$(ISO_CXX) $(ISO_CXXFLAGS) tools/kolmogorov_dumitrescu_metrology_verifier.cpp -o bin/kolmogorov_dumitrescu_metrology_verifier
	$(ISO_CXX) $(ISO_CXXFLAGS) tools/iso_conformance_pdf.cpp -o bin/iso_conformance_pdf
	$(ISO_CXX) $(ISO_CXXFLAGS) tools/iso_svg_plates.cpp -o bin/iso_svg_plates

california-audit: bin/california_statutory_verifier
	@mkdir -p $(ISO_REC_DIR)
	./bin/california_statutory_verifier \
		--doc $(ISO_PACK_DIR)/CALIFORNIA_STATUTORY_CONFORMITY.md \
		--iso-receipt $(ISO_REC_DIR)/iso_technical_evidence_receipt.json \
		--json $(ISO_REC_DIR)/california_statutory_conformity_receipt.json

iso-evidence: iso-tools
	@BIND_ARG=""; \
	if [ -f "$(ISO_REC_DIR)/locked_silicon_binding.json" ]; then \
		BIND_ARG="--binding-file $(ISO_REC_DIR)/locked_silicon_binding.json"; \
	fi; \
	./bin/kolmogorov_dumitrescu_metrology_verifier --self-test $$BIND_ARG \
		--json $(ISO_REC_DIR)/kolmogorov_dumitrescu_metrology_receipt.json
	./bin/iso_conformance_pdf --self-test --pages 4 --verify-zero-pii \
		--out $(ISO_ART_DIR)/iso_conformance_dossier_4page.pdf
	./bin/iso_svg_plates --out-dir $(ISO_ART_DIR)
	@for svg in $(ISO_ART_DIR)/*.svg; do \
		[ -f "$$svg" ] || continue; \
		./bin/california_statutory_verifier \
			--stamp-sb942-svg "$$svg" \
			--system "bespoke-ontology-iso-plate" \
			--version "v1.0.3-iso-california" \
			--timestamp "2026-12-09T00:00:00Z"; \
		./bin/california_statutory_verifier --verify-sb942 "$$svg"; \
	done
	./bin/iso_evidence_verifier --self-test \
		$(DAEMON_ELFS) \
		--hash-file $(ISO_PACK_DIR)/CALIFORNIA_STATUTORY_CONFORMITY.md \
		--hash-file tools/california_statutory_verifier.cpp \
		--ssh-conf $(ISO_PACK_DIR)/ssh/99-pq-only.conf \
		--sbom $(ISO_REC_DIR)/cyclonedx_1_5_minimal_soup.json \
		--json $(ISO_REC_DIR)/iso_technical_evidence_receipt.json \
		--sha512sums $(ISO_REC_DIR)/SHA512SUMS.txt \
		--slhdsa-out $(ISO_REC_DIR)/SHA512SUMS.txt.slhdsa
	$(MAKE) california-audit
	@EXTRA_HASH=""; \
	for f in \
		$(ISO_REC_DIR)/locked_silicon_binding.json \
		$(ISO_REC_DIR)/production_daemon_elf_audit_receipt.json \
		$(ISO_REC_DIR)/production_daemon_cyclonedx_1_5_sbom.json \
		$(ISO_ART_DIR)/plate_iso_01_zero_egress_boundary.svg \
		$(ISO_ART_DIR)/plate_iso_02_dumitrescu_kolmogorov.svg; do \
		if [ -f "$$f" ]; then EXTRA_HASH="$$EXTRA_HASH --hash-file $$f"; fi; \
	done; \
	./bin/iso_evidence_verifier --self-test \
		$(DAEMON_ELFS) \
		--hash-file $(ISO_REC_DIR)/kolmogorov_dumitrescu_metrology_receipt.json \
		--hash-file $(ISO_REC_DIR)/california_statutory_conformity_receipt.json \
		--hash-file $(ISO_ART_DIR)/iso_conformance_dossier_4page.pdf \
		--hash-file $(ISO_PACK_DIR)/SOA_ISO27001_42001_IEC62304.md \
		--hash-file $(ISO_PACK_DIR)/CALIFORNIA_STATUTORY_CONFORMITY.md \
		--hash-file $(ISO_PACK_DIR)/README_ISO_KOLMOGOROV_DUMITRESCU_CALLOUT.md \
		--hash-file tools/california_statutory_verifier.cpp \
		--hash-file GEMINI.md \
		--hash-file NEON_OVERNIGHT_MASTER_WORK_ORDER_ISO_KOLMOGOROV_DUMITRESCU.md \
		$$EXTRA_HASH \
		--ssh-conf $(ISO_PACK_DIR)/ssh/99-pq-only.conf \
		--sbom $(ISO_REC_DIR)/cyclonedx_1_5_minimal_soup.json \
		--json $(ISO_REC_DIR)/iso_technical_evidence_receipt.json \
		--sha512sums $(ISO_REC_DIR)/SHA512SUMS.txt \
		--slhdsa-out $(ISO_REC_DIR)/SHA512SUMS.txt.slhdsa
	@TMPCHK=$$(mktemp -d); \
	cp -f $(ISO_REC_DIR)/* "$$TMPCHK/"; \
	cp -f $(ISO_ART_DIR)/iso_conformance_dossier_4page.pdf "$$TMPCHK/"; \
	for svg in $(ISO_ART_DIR)/*.svg; do [ -f "$$svg" ] && cp -f "$$svg" "$$TMPCHK/"; done; \
	cp -f $(ISO_PACK_DIR)/SOA_ISO27001_42001_IEC62304.md \
	      $(ISO_PACK_DIR)/CALIFORNIA_STATUTORY_CONFORMITY.md \
	      $(ISO_PACK_DIR)/README_ISO_KOLMOGOROV_DUMITRESCU_CALLOUT.md \
	      tools/california_statutory_verifier.cpp \
	      GEMINI.md \
	      NEON_OVERNIGHT_MASTER_WORK_ORDER_ISO_KOLMOGOROV_DUMITRESCU.md "$$TMPCHK/"; \
	for tok in $(DAEMON_ELFS); do [ "$$tok" = "--elf" ] && continue; [ -f "$$tok" ] && cp -f "$$tok" "$$TMPCHK/"; done; \
	(cd "$$TMPCHK" && sha512sum -c SHA512SUMS.txt); \
	rm -rf "$$TMPCHK"
	./bin/iso_evidence_verifier --verify-slhdsa $(ISO_REC_DIR)/SHA512SUMS.txt $(ISO_REC_DIR)/SHA512SUMS.txt.slhdsa

iso-clean:
	rm -f bin/iso_evidence_verifier bin/kolmogorov_dumitrescu_metrology_verifier bin/iso_conformance_pdf bin/iso_svg_plates bin/california_statutory_verifier
