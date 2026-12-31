ROOT := $(abspath ../..)
# Bind fixed kernel-open/nvidia and target/codegen outputs to their canonical
# receipt directory so command-line or environment overrides cannot decouple
# outputs from the receipts that track their configuration.
override RUST_RECEIPT_DIR := $(ROOT)/target/build-product
override RUST_BUILD_PRODUCT_RECEIPT := $(RUST_RECEIPT_DIR)/config.json
override RUST_CALL_PADDING_RECEIPT := $(RUST_RECEIPT_DIR)/call-padding.txt
override RUST_FLAGS_RECEIPT := $(RUST_RECEIPT_DIR)/rust-flags.txt
override RUST_BINUTILS_RECEIPT := $(RUST_RECEIPT_DIR)/binutils.txt
include $(ROOT)/utils.mk
# The recipes treat RUSTC as one executable path, including spaces.
# Fail before reusing cached artifacts, but permit compiler-free clean.
ifneq ($(MAKECMDGOALS),clean)
# GNU Make before 4.4 does not export command-line PATH to $(shell).
ifneq ($(shell compiler=$$($(if $(filter undefined,$(origin PATH)),,PATH=$(call nv_rs_shell_quote,$(PATH))) command -v -- $(call nv_rs_shell_quote,$(RUSTC)) 2>/dev/null) && test -f "$$compiler" && test -x "$$compiler" && printf ok),ok)
$(error rustc not found (set RUSTC to an executable compiler or add rustc to PATH))
endif
endif
RUST_COMMON := $(filter-out --crate-type=lib --emit=obj,$(RUST_KERNEL_FLAGS)) -C embed-bitcode=yes $(RUST_KERNEL_EXTRA_FLAGS)
OUT := $(ROOT)/kernel-open/nvidia
RLIB_DIR := $(RUST_KERNEL_RLIB_DIR)
ABI_SRC := $(ROOT)/src/common/abi/src/lib.rs
CORE_SRC := $(shell find src -name '*.rs' -o -name '*.bin')
KERNEL_SRC := $(shell find kernel -name '*.rs')
# The final Rust object must pass both the linker and objcopy before a later
# build can reuse it.
.DELETE_ON_ERROR:
.PHONY: all rlibs clean
all: $(OUT)/nv-rust.o_binary
rlibs: $(RLIB_DIR)/libnv_rs_abi.rlib $(RLIB_DIR)/libnv_rs_core.rlib
$(RLIB_DIR)/libnv_rs_abi.rlib: $(ABI_SRC) Makefile $(ROOT)/utils.mk $(NV_RS_ARM_SYSROOT_READY)
	$(nv_rs_rustc_jobs)@mkdir -p $(RLIB_DIR); \
	tmp="$@.tmp.$$$$"; \
	"$(RUSTC)" $(RUST_COMMON) --crate-name nv_rs_abi --crate-type=rlib $< -o "$$tmp" && mv -f "$$tmp" "$@" || { rc=$$?; rm -f "$$tmp"; exit $$rc; }
$(RLIB_DIR)/libnv_rs_core.rlib: src/lib.rs $(CORE_SRC) $(RLIB_DIR)/libnv_rs_abi.rlib Makefile
	$(nv_rs_rustc_jobs)@mkdir -p $(RLIB_DIR); \
	tmp="$@.tmp.$$$$"; \
	"$(RUSTC)" $(RUST_COMMON) --crate-name nv_rs_core --crate-type=rlib $< --extern nv_rs_abi=$(RLIB_DIR)/libnv_rs_abi.rlib -o "$$tmp" && mv -f "$$tmp" "$@" || { rc=$$?; rm -f "$$tmp"; exit $$rc; }
$(OUT)/libnv_rs_abi.rlib: $(RLIB_DIR)/libnv_rs_abi.rlib
	@tmp="$@.tmp.$$$$"; cp "$<" "$$tmp" && mv -f "$$tmp" "$@" || { rc=$$?; rm -f "$$tmp"; exit $$rc; }
$(OUT)/libnv_rs_core.rlib: $(RLIB_DIR)/libnv_rs_core.rlib
	@tmp="$@.tmp.$$$$"; cp "$<" "$$tmp" && mv -f "$$tmp" "$@" || { rc=$$?; rm -f "$$tmp"; exit $$rc; }
$(OUT)/libnv_rs_kernel.a: kernel/lib.rs $(KERNEL_SRC) $(RLIB_DIR)/libnv_rs_core.rlib $(RLIB_DIR)/libnv_rs_abi.rlib $(ROOT)/rust-toolchain.toml
	$(nv_rs_rustc_jobs)"$(RUSTC)" $(RUST_COMMON) --crate-type=staticlib -C lto=fat --crate-name nv_rs_kernel $< --extern nv_rs_abi=$(RLIB_DIR)/libnv_rs_abi.rlib --extern nv_rs_core=$(RLIB_DIR)/libnv_rs_core.rlib -L dependency=$(RLIB_DIR) -o $@
# Keep precompiled compiler_builtins strlen out of the kernel link: it was not
# compiled with this kernel's return-thunk/IBT flags. Linux exports strlen.
# Emit sorted `-u nv_rs_*` linker keeps from the archive's defined exports so
# Rust `#[unsafe(no_mangle)]` definitions are the single source of truth.
$(OUT)/libnv_rs_kernel.kernel.a: $(OUT)/libnv_rs_kernel.a $(ROOT)/tools/prepare_kernel_archive.py Makefile
	python3 $(ROOT)/tools/prepare_kernel_archive.py $< $@ --ar "$(AR)" --nm "$(NM)" --exports-out $(OUT)/nv-rust.exports.rsp
# Keep local STT_FUNC symbols on x86_64 for CONFIG_CALL_PADDING/IBT checks;
# on ARM64, --strip-unneeded drops unreachable local symbols before modpost.
OBJCOPY_STRIP_FLAGS := $(if $(filter arm64 aarch64,$(NV_RS_ARCH)),--strip-unneeded,)
$(OUT)/nv-rust.o_binary: $(OUT)/libnv_rs_kernel.kernel.a
	@test -s $(OUT)/nv-rust.exports.rsp || { echo "missing or empty $(OUT)/nv-rust.exports.rsp" >&2; exit 1; }
	$(LD) -r --gc-sections --whole-archive $< --no-whole-archive @$(OUT)/nv-rust.exports.rsp -o $@
	$(OBJCOPY) $(OBJCOPY_STRIP_FLAGS) --remove-section=.llvmbc --remove-section=.llvmcmd --remove-section=.eh_frame --remove-section=.eh_frame_hdr --remove-section=.gcc_except_table $@
clean:
	$(RM) $(OUT)/libnv_rs_kernel.kernel.a $(OUT)/libnv_rs_kernel.a $(OUT)/nv-rust.exports.rsp $(OUT)/nv-rust.o_binary $(OUT)/libnv_rs_abi.rlib $(OUT)/libnv_rs_core.rlib
	$(RM) -r $(ROOT)/target/kernel-rlib

AUDIT_DIR := $(ROOT)/target/codegen
AUDIT_CFG_DIR := $(AUDIT_DIR)/$(RUST_CONFIG_KEY)-$(RUST_BINUTILS_KEY)
.PHONY: audit-codegen
audit-codegen: $(AUDIT_CFG_DIR)/audit.o
	@if ! cmp -s "$<" "$(AUDIT_DIR)/audit.o" 2>/dev/null; then \
		tmp="$(AUDIT_DIR)/audit.o.tmp.$$$$"; \
		cp "$<" "$$tmp" && mv -f "$$tmp" "$(AUDIT_DIR)/audit.o" || { rc=$$?; rm -f "$$tmp"; exit $$rc; }; \
	fi
$(AUDIT_CFG_DIR)/audit-rustc.a: kernel/lib.rs $(KERNEL_SRC) $(RLIB_DIR)/libnv_rs_core.rlib $(RLIB_DIR)/libnv_rs_abi.rlib $(ROOT)/rust-toolchain.toml Makefile $(ROOT)/utils.mk
	@mkdir -p $(AUDIT_CFG_DIR)
	$(nv_rs_rustc_jobs)@tmp="$@.tmp.$$$$"; \
	"$(RUSTC)" $(RUST_COMMON) --cfg 'feature="codegen_audit"' --crate-type=staticlib -C lto=fat --crate-name nv_rs_codegen_audit $< --extern nv_rs_abi=$(RLIB_DIR)/libnv_rs_abi.rlib --extern nv_rs_core=$(RLIB_DIR)/libnv_rs_core.rlib -L dependency=$(RLIB_DIR) -o "$$tmp" && mv -f "$$tmp" "$@" || { rc=$$?; rm -f "$$tmp"; exit $$rc; }
$(AUDIT_CFG_DIR)/audit.a: $(AUDIT_CFG_DIR)/audit-rustc.a $(ROOT)/tools/prepare_kernel_archive.py Makefile
	@tmp="$@.tmp.$$$$"; \
	python3 $(ROOT)/tools/prepare_kernel_archive.py $< "$$tmp" --ar "$(AR)" --nm "$(NM)" && mv -f "$$tmp" "$@" || { rc=$$?; rm -f "$$tmp"; exit $$rc; }
$(AUDIT_CFG_DIR)/audit.o: $(AUDIT_CFG_DIR)/audit.a Makefile
	@tmp="$@.tmp.$$$$"; \
	$(LD) -r --gc-sections --whole-archive $< --no-whole-archive $(foreach name,SMALL_VM_PREPARE SMALL_VM_FREEZE SMALL_VM_CLOSE NATIVE_POPULATE VRAM_PREPARE VRAM_CLOSE VRAM_CREATE VRAM_ALLOCATE VRAM_MAP VRAM_COPY VRAM_UNMAP VRAM_RELEASE VRAM_READ VRAM_READ_LOCKED VRAM_COPY_LOCKED FIRMWARE_UNPACK FIRMWARE_CLOSE NATIVE_WPR_POLICY_READ NATIVE_WPR_POLICY_CLOSE NATIVE_WPR_GATHER COLD_PCI_IRQ_POLICY GV100_STALL_PROGRAM GV100_NONSTALL_SERVICE GV100_TIMER_ACK GV100_FIFO_DEADLINE GV100_FIFO_NAMESPACE GV100_FIFO_PTIMER GV100_FIFO_ROTATION GV100_FIFO_WEIGHTED GV100_RUNLIST_PREEMPT GV100_FIFO_SWITCH GV100_FIFO_CONTEXT GV100_FIFO_CONTEXT_WRAPPER GV100_FIFO_LPWR GV100_PMU_MUTEX_ACQUIRE GV100_PMU_MUTEX_RELEASE GV100_LPWR_ENGINE GV100_PMU_COMMAND_MEMORY GV100_PMU_INIT GV100_PMU_WAIT GV100_PMU_STARTUP GV100_PMU_STAGE_COMMAND GV100_PMU_PUBLISH_COMMAND GV100_PMU_SUBMIT_COMMAND GV100_PMU_SUBMIT_SYNC GV100_PMU_STALL_SCOPE GV100_PMU_DEFERRED GV100_PMU_DEFERRED_WORKER GV100_STALL_PENDING GV100_ENGINE_DISCOVER GV100_STALL_FROM_FIFO LSF_IMAGE_PREPARE LSF_IMAGE_CLOSE LSF_ENTRY_HEADERS LSF_BOOT_DESCRIPTOR SHARED_BAR2_PREPARE SHARED_BAR2_CLOSE SHARED_BAR2_FREEZE SHARED_BAR2_BIND SHARED_BAR2_RETIRE SHARED_BAR2_REFERENCE SHARED_BAR2_INSERT SHARED_BAR2_REMOVE FAULT_PREPARE_DEFAULT FAULT_CLOSE FAULT_RETIRE DEVICE_SOFTWARE_PREPARE TIMEOUT_FIELDS TIMEOUT_COMMIT TIMEOUT_INTERNAL_COMMIT REGISTRY_DWORD_BASE REGISTRY_DWORD_COMPLETE QMD CONSTANTS PUSHBUFFER GA10X_KCHAN_BUILD GA10X_KCHAN_RELEASE GA10X_KCHAN_RELEASE_IDLE GA10X_KCHAN_PICK_CE,-u NV_RS_AUDIT_$(name)) -o "$$tmp" \
		&& $(OBJCOPY) --remove-section=.llvmbc --remove-section=.llvmcmd --remove-section=.eh_frame --remove-section=.eh_frame_hdr --remove-section=.gcc_except_table "$$tmp" \
		&& mv -f "$$tmp" "$@" \
		|| { rc=$$?; rm -f "$$tmp"; exit $$rc; }

# Compile the exact OS-event exercise under production flags, independently of
# the legacy guest image's memcpy/memset lowering overrides. Never load this object.
.PHONY: audit-os-event
audit-os-event: $(RLIB_DIR)/libnv_rs_core.rlib $(RLIB_DIR)/libnv_rs_abi.rlib
	@mkdir -p $(ROOT)/target/codegen
	$(nv_rs_rustc_jobs)"$(RUSTC)" $(RUST_COMMON) --crate-type=staticlib -C lto=fat --crate-name nv_rs_os_event_audit $(ROOT)/tests/vm/rust_backing.rs --extern nv_rs_abi=$(RLIB_DIR)/libnv_rs_abi.rlib --extern nv_rs_core=$(RLIB_DIR)/libnv_rs_core.rlib -L dependency=$(RLIB_DIR) -o $(ROOT)/target/codegen/os-event-production-rustc.a
	python3 $(ROOT)/tools/prepare_kernel_archive.py $(ROOT)/target/codegen/os-event-production-rustc.a $(ROOT)/target/codegen/os-event-production.a --ar "$(AR)" --nm "$(NM)"
	$(LD) -r --gc-sections --whole-archive $(ROOT)/target/codegen/os-event-production.a --no-whole-archive -u vm_os_event -o $(ROOT)/target/codegen/os-event-production.o
	$(OBJCOPY) --remove-section=.llvmbc --remove-section=.llvmcmd --remove-section=.eh_frame --remove-section=.eh_frame_hdr --remove-section=.gcc_except_table $(ROOT)/target/codegen/os-event-production.o
	cd $(ROOT) && python3 tools/check_native_codegen.py --object target/codegen/os-event-production.o --report reports/timer-os-event-production-codegen.json --entrypoint vm_os_event --scope 'Compile-only real Linux OS-event wrapper exercise with the QEMU one-event test dispatch under unchanged utils.mk production flags; no guest memcpy/memset lowering overrides. This tests one concrete OS-only callback type, not an RM list/dispatch provider or GPU readiness. Per-function stack is not a call-chain bound. Object never loaded.'

# The OsMemory provider of the RM API nodes is a submodule file of kernel/rmapi_node.rs.
$(OUT)/libnv_rs_kernel.a: kernel/rmapi_memory.rs
