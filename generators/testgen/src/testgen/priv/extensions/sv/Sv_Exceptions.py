##################################
# priv/extensions/sv/Sv_Exceptions.py
#
# Virtual-memory exception test generation for the Sv suite's Exceptions groups.
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: Apache-2.0
##################################

"""Generate S-mode, U-mode and M-mode (MPRV) virtual-memory exception tests."""

from dataclasses import dataclass

from testgen.asm.helpers import lrsc_retry_loop, write_sigupd
from testgen.data.state import TestData
from testgen.data.test_chunk import TestChunk, trap_sigupd_count
from testgen.priv.extensions.sv.access import add_rwx_test, mode_switch, virtual_address
from testgen.priv.extensions.sv.assembly import DATA_REGION
from testgen.priv.extensions.sv.generate import SvRegs, begin_sv_test, end_sv_test, sv_data
from testgen.priv.extensions.sv.page_tables import PTE_SETUP_ADDR_REG, SV32, SV39, PteFlags, SvMode, create_page_mapping
from testgen.priv.extensions.sv.Sv import mprv_cleanup, mstatus_setup
from testgen.priv.registry import add_priv_test_generator

# medeleg[9] would delegate the S-mode ecall that T-SBI uses to enter M-mode.
_MEDELEG_VALUES = (*(1 << bit for bit in range(9)), 1 << 12, 1 << 13, 1 << 15, 0xB1FF)
_INVALID_VA = {"sv32": "0x90807000", "sv39": "0x1c0802000"}
# DATA_REGION with a first word whose upper halfword is c.nop, so that on a Zca hart the misaligned fetch at
# rvtest_data_1 + 2 runs a valid instruction and then the addi at rvtest_data_1 + 4, as the aligned fetch does.
# .insn keeps the assembler from compressing the mv; its rs1 = sp makes the upper halfword 0x0001 for any rd.
_DATA_REGION = DATA_REGION.replace(
    "rvtest_data_1:\nnop\n", "rvtest_data_1:\n.insn i 0x13, 0, {result}, x2, 0 # mv {result}, sp\n", 1
)
# A physical address of None selects the access-fault address for each access type
_BASE_CASES = (
    (True, "rvtest_data_1", False),
    (True, "rvtest_data_1", True),
    (True, None, False),
    (True, None, True),
    (False, "rvtest_data_1", False),
    (False, "rvtest_data_1", True),
    (False, None, False),
    (False, None, True),
)
# The RVMODEL_ACCESS_FAULT_ADDRESS_* macro for each operation, and the add_rwx_test operations it covers
_FAULT_ADDRESSES = {
    "rwx": (
        ("RVMODEL_ACCESS_FAULT_ADDRESS_STORE", ("store",)),
        ("RVMODEL_ACCESS_FAULT_ADDRESS_LOAD", ("load",)),
        ("RVMODEL_ACCESS_FAULT_ADDRESS_FETCH", ("exec",)),
    ),
    "Zaamo": (("RVMODEL_ACCESS_FAULT_ADDRESS_AMO", None),),
    "Zalrsc": (("RVMODEL_ACCESS_FAULT_ADDRESS_LRSC", None),),
}
# The access must be performed in parts, each translated separately, for the two pages to be observed separately
_MISALIGNED_PARAMS = ["MISALIGNED_LDST: true", "MISALIGNED_SPLIT_STRATEGY: sequential_bytes"]
# The two pages of the straddle test.  The word loaded from rvtest_data_1 + 0xFFE consists of the last halfword of
# the first page and the first halfword of the second page, so its value proves that both pages were read.
_STRADDLE_DATA = """\
.p2align 12
rvtest_data_1:
.skip 4096 - 4
.4byte 0x5a5a5a5a
rvtest_data_2:
.4byte 0x3c3c3c3c"""


@dataclass(frozen=True)
class _Target:
    """Where one exception test runs its accesses.

    ``mode`` executes the accesses. When it is M-mode, mstatus.MPRV makes them use ``effective_mode``.
    """

    group: str
    operation: str
    mode: str
    effective_mode: str
    driver_mode: str

    @property
    def mprv(self) -> bool:
        return self.mode == "Mmode"

    def setup(self, scratch: int) -> tuple[str, ...]:
        return mstatus_setup(f"mprv_{self.effective_mode[0].lower()}", scratch) if self.mprv else ()

    def coverpoints(self, *, medeleg: bool, misaligned: bool) -> dict[str, str]:
        suffix = self.mode[0].lower()
        if self.operation != "rwx":
            coverpoint = f"cp_medeleg_{suffix}" if medeleg else f"cp_misaligned_priority_{suffix}"
            operations = ("amoadd",) if self.operation == "Zaamo" else ("lr", "sc")
            return dict.fromkeys(operations, coverpoint)
        if medeleg:
            return {
                "store": f"cp_medeleg_{suffix}",
                "load": f"cp_medeleg_{suffix}",
                "exec": f"cp_medeleg_fetch_{suffix}",
            }
        if misaligned:
            return {
                "store": f"cp_misaligned_priority_store_{suffix}",
                "load": f"cp_misaligned_priority_load_{suffix}",
                "exec": f"cp_misaligned_priority_fetch_{suffix}",
            }
        return {
            "store": f"cp_store_page_fault_{suffix}",
            "load": f"cp_load_page_fault_{suffix}",
            "exec": f"cp_instr_page_fault_{suffix}",
        }


def _atomic_access(
    test_data: TestData,
    regs: SvRegs,
    target: _Target,
    name: str,
    address: list[str],
    coverpoints: dict[str, str],
    *,
    faults: bool,
) -> list[str]:
    covergroup = f"Sv_{target.group}_cg"
    labels = {
        op: test_data.add_testcase(f"{name}_{op}", coverpoint, covergroup).removesuffix(":")
        for op, coverpoint in coverpoints.items()
    }
    enter, leave = mode_switch(target.mode, target.driver_mode)
    setup = target.setup(regs.scratch)
    value, addr, load = (f"x{reg}" for reg in (regs.value, regs.addr, regs.load))
    lines = [*address, *enter, *setup, f"addi {value}, {value}, 1", ""]
    if target.operation == "Zaamo":
        lines.extend([f"{labels['amoadd']}:", f"amoadd.w {load}, {value}, ({addr})", "nop"])
        results = ((regs.load, labels["amoadd"]),)
    else:
        lr = [f"{labels['lr']}:", f"lr.w {load}, ({addr})", "nop"]
        sc = [f"{labels['sc']}:", f"sc.w x{regs.result}, {value}, ({addr})"]
        if faults:
            # A trap taken in M-mode changes mstatus.MPP, so set up MPRV again before the SC.
            lines.extend([*lr, *setup, *sc])
        else:
            # regs.scratch is free here: the MPRV setup above and the cleanup below only use it as a temporary.
            retry_start, retry_end = lrsc_retry_loop(labels["sc"], regs.scratch, regs.result)
            lines.extend([*retry_start, *lr, *sc, *retry_end])
        lines.append("nop")
        results = ((regs.load, labels["lr"]), (regs.result, labels["sc"]))
    if target.mprv:
        lines.extend(["", *mprv_cleanup(regs.scratch)])
    lines.extend(["", *leave, "", *(write_sigupd(reg, test_data, label=label) for reg, label in results)])
    return lines


def _add_access(
    test_data: TestData,
    sv: SvMode,
    regs: SvRegs,
    target: _Target,
    number: int,
    *,
    va: str = "va_data",
    valid: bool = True,
    physical_address: str = "rvtest_data_1",
    misaligned: bool = False,
    medeleg: bool = False,
    operations: tuple[str, ...] | None = None,
) -> list[str]:
    level = sv.levels - 1
    permissions = PteFlags(user=target.effective_mode == "Umode", valid=valid)
    address = virtual_address(
        sv,
        va,
        level,
        destination=regs.addr,
        scratch=regs.scratch,
        physical_address=physical_address,
        physical_address_is_label=physical_address == "rvtest_data_1",
    )
    if misaligned:
        address.append(f"addi x{regs.addr}, x{regs.addr}, 2")
    coverpoints = target.coverpoints(medeleg=medeleg, misaligned=misaligned)
    if target.operation == "rwx":
        access = add_rwx_test(
            test_data,
            sv,
            regs,
            target.mode,
            va,
            level,
            f"test{number}",
            driver_mode=target.driver_mode,
            address=address,
            setup=target.setup(regs.scratch),
            cleanup=mprv_cleanup(regs.scratch) if target.mprv else (),
            repeat_setup=target.mprv,
            physical_fetch=target.mprv,
            operations=operations,
            coverpoints=coverpoints,
            covergroup=f"Sv_{target.group}_cg",
        )
    else:
        faults = not valid or misaligned or physical_address != "rvtest_data_1"
        access = _atomic_access(test_data, regs, target, f"test{number}", address, coverpoints, faults=faults)
    return [
        *create_page_mapping(
            sv, virtual_address=va, physical_address=physical_address, leaf_level=level, leaf_flags=permissions
        ),
        "sfence.vma",
        "",
        *access,
        "",
    ]


def _straddle_case(
    test_data: TestData,
    sv: SvMode,
    regs: SvRegs,
    mode: str,
    operation: str,
    name: str,
    coverpoint: str,
    first: tuple[PteFlags | str, str],
    second: tuple[PteFlags | str, str],
) -> list[str]:
    """Map the two pages of one straddle case, then make the access at offset 0xFFE.

    ``first`` and ``second`` are the leaf flags and physical address of the first and second page.
    """
    first_flags, first_pa = first
    second_flags, second_pa = second
    return [
        *create_page_mapping(
            sv, virtual_address="va_data", physical_address=first_pa, leaf_level=0, leaf_flags=first_flags
        ),
        *create_page_mapping(
            sv, virtual_address="(va_data + 0x1000)", physical_address=second_pa, leaf_level=0, leaf_flags=second_flags
        ),
        "sfence.vma",
        "",
        # add_rwx_test accesses at 20(addr), so 0xFFE - 20 is the last halfword of the page
        *add_rwx_test(
            test_data,
            sv,
            regs,
            mode,
            "va_data",
            0,
            name,
            driver_mode="Smode",
            address=[f"LI(x{regs.addr}, va_data + 0xfea)"],
            operations=(operation,),
            coverpoints={operation: coverpoint},
            covergroup="Sv_Exceptions_cg",
        ),
    ]


def _make_straddle_test(test_data: TestData, sv: SvMode, mode: str) -> TestChunk:
    """Access the word two bytes below the end of a page with one page at an access-fault address.

    A hart that performs a misaligned access byte by byte translates and performs each part separately, so the fault
    is reported when the part in the faulting page is accessed.  stval is that part's virtual address, or 0 on a hart
    that does not report a virtual address in stval.

    The ACT contract guarantees an access fault only in the 128 bytes at the macro address, and translation preserves
    the low 12 bits of an address.  The faulting part is at page base + 0xFFE for a fault in the first page and at
    page base for a fault in the second, so each case is assembled only when that address is in the guaranteed region.
    """
    regs = SvRegs.allocate(test_data)
    suffix = mode[0].lower()
    chunk = begin_sv_test(
        test_data,
        regs,
        sv,
        mode,
        f"Exceptions_{sv.name}_straddle_{mode}",
        coverpoint=f"cp_misaligned_load_af_{suffix}, cp_misaligned_store_af_{suffix}",
    )
    permissions = PteFlags(user=mode == "Umode")
    # RSW[0] marks the second page.  Hardware ignores the RSW bits, and coverage reads the faulting page's PTE to
    # tell which part faulted, because stval may be 0.
    second_permissions = PteFlags(user=mode == "Umode", extra=("0x100",))
    for operation in ("load", "store"):
        fault_address = f"RVMODEL_ACCESS_FAULT_ADDRESS_{operation.upper()}"
        offset = f"(({fault_address}) & 0xFFF)"
        coverpoint = f"cp_misaligned_{operation}_af_{suffix}"
        # With f = F & 0xFFF, the faulting part is at F - f + 0xFFE for a fault in the first page and at F - f for
        # a fault in the second.  It is in the guaranteed 128 bytes at F when f is in [0xF7F, 0xFFE] for the first
        # page, and when f is 0 for the second.  For f in [0xF81, 0xFFF], mapping the second page to the next
        # physical page (F + 0x1000) puts the fault at F - f + 0x1000, in the same region.
        for name, condition, first, second in (
            (
                "af_first",
                f"defined({fault_address}) && {offset} >= 0xF7F && {offset} <= 0xFFE",
                (permissions, fault_address),
                (second_permissions, "rvtest_data_2"),
            ),
            (
                "af_second",
                f"defined({fault_address}) && {offset} == 0",
                (permissions, "rvtest_data_1"),
                (second_permissions, fault_address),
            ),
            (
                "af_second_high",
                f"defined({fault_address}) && {offset} >= 0xF81",
                (permissions, "rvtest_data_1"),
                (second_permissions, f"({fault_address} + 0x1000)"),
            ),
        ):
            lines = _straddle_case(test_data, sv, regs, mode, operation, name, coverpoint, first, second)
            lines.append("")
            chunk.code.extend([f"#if {condition}", *lines, "#endif", ""])
    chunk.raw_data.extend(sv_data(sv, regs, data_region_body=_STRADDLE_DATA))
    chunk.trap_sigupd_count = trap_sigupd_count(200)
    return end_sv_test(test_data, regs)


def _make_mode_test(
    test_data: TestData, sv: SvMode, target: _Target, *, base_cases: bool, medeleg_cases: bool
) -> TestChunk:
    operation_name = "" if target.operation == "rwx" else f"_{target.operation}"
    mode_name = f"mprv_{target.effective_mode[0]}_Mmode" if target.mprv else target.mode
    topic = "exceptions" if base_cases else "medeleg"

    setup_asm: tuple[str, ...] = ()
    saved_medeleg = 0
    if medeleg_cases:
        # Allocated before the chunk's registers so it is never x6, which the page-table macros clobber.
        saved_medeleg = test_data.int_regs.get_register(exclude_regs=[0, PTE_SETUP_ADDR_REG])
        setup_asm = (f"csrr x{saved_medeleg}, medeleg",)
    regs = SvRegs.allocate(test_data)
    if target.mprv and target.operation == "rwx":
        # MPRV does not affect instruction fetches. If it did, fetching the target routine
        # through its invalid identity PTE would fault.
        identity = PteFlags(valid=False, user=target.effective_mode == "Umode")
        level = sv.levels - 1
        # regs.value is free here: begin_sv_test initializes it after setup_asm.
        pa, perms, temp, table, va = (
            f"x{reg}" for reg in (regs.addr, regs.load, regs.value, regs.result, regs.scratch)
        )
        setup_asm = (
            *setup_asm,
            f"LA({pa}, rvtest_data_1)",
            f"LI({perms}, {identity})",
            f"LA({table}, {sv.page_table_label(level)})",
            f"LA({va}, rvtest_data_1)",
            f"PTE_SETUP_COMMON({pa}, {perms}, {temp}, {table}, {va}, LEVEL{level})",
        )
        setup_asm = (*setup_asm, "sfence.vma")

    suffix = target.mode[0].lower()
    if not base_cases:
        banner = f"cp_medeleg_{suffix}"
    elif target.operation == "rwx":
        banner = f"cp_instr_page_fault_{suffix}"
    else:
        banner = f"cp_misaligned_priority_{suffix}"
    chunk = begin_sv_test(
        test_data,
        regs,
        sv,
        target.effective_mode,
        f"{target.group}_{sv.name}_{topic}{operation_name}_{mode_name}",
        coverpoint=banner,
        va_defs=(("va_data", sv.data_va), ("va_data_invalid", _INVALID_VA[sv.name])),
        setup_asm=setup_asm,
    )

    number = 1
    if base_cases:
        for valid, physical_address, misaligned in _BASE_CASES:
            if physical_address is not None:
                chunk.code.extend(
                    _add_access(
                        test_data,
                        sv,
                        regs,
                        target,
                        number,
                        valid=valid,
                        physical_address=physical_address,
                        misaligned=misaligned,
                    )
                )
            else:
                for fault_address, operations in _FAULT_ADDRESSES[target.operation]:
                    access = _add_access(
                        test_data,
                        sv,
                        regs,
                        target,
                        number,
                        valid=valid,
                        physical_address=fault_address,
                        misaligned=misaligned,
                        operations=operations,
                    )
                    chunk.code.extend([f"#ifdef {fault_address}", *access, "#endif", ""])
            number += 1

    if medeleg_cases:
        for medeleg in _MEDELEG_VALUES:
            chunk.code.extend(
                [
                    f"LI(x{regs.scratch}, {medeleg:#x})",
                    f"csrw medeleg, x{regs.scratch}",
                    *_add_access(test_data, sv, regs, target, number, medeleg=True),
                    *_add_access(
                        test_data, sv, regs, target, number + 1, va="va_data_invalid", valid=False, medeleg=True
                    ),
                ]
            )
            number += 2
        chunk.code.append(f"csrw medeleg, x{saved_medeleg}")

    chunk.raw_data.extend(sv_data(sv, regs, data_region_body=_DATA_REGION))
    chunk.trap_sigupd_count = trap_sigupd_count(200)
    tc = end_sv_test(test_data, regs)
    if medeleg_cases:
        test_data.int_regs.return_register(saved_medeleg)
    return tc


def make_exception_suite(
    test_data: TestData, sv: SvMode, *, group: str, operation: str, machine_state: bool
) -> list[TestChunk]:
    """Generate the virtual-memory exception tests for one group of the Sv suite.

    Groups without ``machine_state`` run the base cases from S-mode and U-mode. Groups with it add the medeleg
    walk to each mode and run the base cases in M-mode with mstatus.MPRV set.
    """
    if not machine_state:
        return [
            _make_mode_test(
                test_data, sv, _Target(group, operation, mode, mode, "Smode"), base_cases=True, medeleg_cases=False
            )
            for mode in ("Smode", "Umode")
        ]
    modes = [("Smode", "Smode", False), ("Umode", "Umode", False), ("Mmode", "Smode", True)]
    if operation == "rwx":
        modes.append(("Mmode", "Umode", True))
    return [
        _make_mode_test(
            test_data,
            sv,
            _Target(group, operation, mode, effective_mode, "Mmode"),
            base_cases=base_cases,
            medeleg_cases=True,
        )
        for mode, effective_mode, base_cases in modes
    ]


@add_priv_test_generator(
    "Sv",
    required_extensions=["Sv32"],
    march_extensions=[],
    extra_defines=["#define BOOT_TO_SMODE"],
)
def make_exceptions_sv32(test_data: TestData) -> list[TestChunk]:
    return make_exception_suite(test_data, SV32, group="Exceptions", operation="rwx", machine_state=False)


@add_priv_test_generator(
    "Sv",
    required_extensions=["Sv39"],
    march_extensions=[],
    extra_defines=["#define BOOT_TO_SMODE"],
)
def make_exceptions_sv39(test_data: TestData) -> list[TestChunk]:
    return make_exception_suite(test_data, SV39, group="Exceptions", operation="rwx", machine_state=False)


@add_priv_test_generator(
    "Sv",
    required_extensions=["Sv32"],
    march_extensions=[],
    extra_defines=["#define BOOT_TO_SMODE"],
    params=_MISALIGNED_PARAMS,
)
def make_straddle_sv32(test_data: TestData) -> list[TestChunk]:
    return [_make_straddle_test(test_data, SV32, mode) for mode in ("Smode", "Umode")]


@add_priv_test_generator(
    "Sv",
    required_extensions=["Sv39"],
    march_extensions=[],
    extra_defines=["#define BOOT_TO_SMODE"],
    params=_MISALIGNED_PARAMS,
)
def make_straddle_sv39(test_data: TestData) -> list[TestChunk]:
    return [_make_straddle_test(test_data, SV39, mode) for mode in ("Smode", "Umode")]


@add_priv_test_generator(
    "Sv",
    required_extensions=["Sm", "Sv32"],
    march_extensions=[],
    extra_defines=["#define BOOT_TO_MMODE"],
)
def make_exceptions_svsm32(test_data: TestData) -> list[TestChunk]:
    return make_exception_suite(test_data, SV32, group="ExceptionsSm", operation="rwx", machine_state=True)


@add_priv_test_generator(
    "Sv",
    required_extensions=["Sm", "Sv39"],
    march_extensions=[],
    extra_defines=["#define BOOT_TO_MMODE"],
)
def make_exceptions_svsm39(test_data: TestData) -> list[TestChunk]:
    return make_exception_suite(test_data, SV39, group="ExceptionsSm", operation="rwx", machine_state=True)


@add_priv_test_generator(
    "Sv",
    required_extensions=["Sv32", "Zaamo"],
    march_extensions=["Zaamo"],
    extra_defines=["#define BOOT_TO_SMODE"],
)
def make_exceptions_svzaamo32(test_data: TestData) -> list[TestChunk]:
    return make_exception_suite(test_data, SV32, group="ExceptionsZaamo", operation="Zaamo", machine_state=False)


@add_priv_test_generator(
    "Sv",
    required_extensions=["Sv39", "Zaamo"],
    march_extensions=["Zaamo"],
    extra_defines=["#define BOOT_TO_SMODE"],
)
def make_exceptions_svzaamo39(test_data: TestData) -> list[TestChunk]:
    return make_exception_suite(test_data, SV39, group="ExceptionsZaamo", operation="Zaamo", machine_state=False)


@add_priv_test_generator(
    "Sv",
    required_extensions=["Sm", "Sv32", "Zaamo"],
    march_extensions=["Zaamo"],
    extra_defines=["#define BOOT_TO_MMODE"],
)
def make_exceptions_svzaamosm32(test_data: TestData) -> list[TestChunk]:
    return make_exception_suite(test_data, SV32, group="ExceptionsZaamoSm", operation="Zaamo", machine_state=True)


@add_priv_test_generator(
    "Sv",
    required_extensions=["Sm", "Sv39", "Zaamo"],
    march_extensions=["Zaamo"],
    extra_defines=["#define BOOT_TO_MMODE"],
)
def make_exceptions_svzaamosm39(test_data: TestData) -> list[TestChunk]:
    return make_exception_suite(test_data, SV39, group="ExceptionsZaamoSm", operation="Zaamo", machine_state=True)


@add_priv_test_generator(
    "Sv",
    required_extensions=["Sv32", "Zalrsc"],
    march_extensions=["Zalrsc"],
    extra_defines=["#define BOOT_TO_SMODE"],
)
def make_exceptions_svzalrsc32(test_data: TestData) -> list[TestChunk]:
    return make_exception_suite(test_data, SV32, group="ExceptionsZalrsc", operation="Zalrsc", machine_state=False)


@add_priv_test_generator(
    "Sv",
    required_extensions=["Sv39", "Zalrsc"],
    march_extensions=["Zalrsc"],
    extra_defines=["#define BOOT_TO_SMODE"],
)
def make_exceptions_svzalrsc39(test_data: TestData) -> list[TestChunk]:
    return make_exception_suite(test_data, SV39, group="ExceptionsZalrsc", operation="Zalrsc", machine_state=False)


@add_priv_test_generator(
    "Sv",
    required_extensions=["Sm", "Sv32", "Zalrsc"],
    march_extensions=["Zalrsc"],
    extra_defines=["#define BOOT_TO_MMODE"],
)
def make_exceptions_svzalrscsm32(test_data: TestData) -> list[TestChunk]:
    return make_exception_suite(test_data, SV32, group="ExceptionsZalrscSm", operation="Zalrsc", machine_state=True)


@add_priv_test_generator(
    "Sv",
    required_extensions=["Sm", "Sv39", "Zalrsc"],
    march_extensions=["Zalrsc"],
    extra_defines=["#define BOOT_TO_MMODE"],
)
def make_exceptions_svzalrscsm39(test_data: TestData) -> list[TestChunk]:
    return make_exception_suite(test_data, SV39, group="ExceptionsZalrscSm", operation="Zalrsc", machine_state=True)
