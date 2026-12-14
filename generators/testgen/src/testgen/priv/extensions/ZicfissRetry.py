# SPDX-License-Identifier: Apache-2.0

"""Retry shadow-stack swaps at the faulting PC after repairing translation or PMP permissions."""

from typing import Literal

from testgen.asm.helpers import write_sigupd
from testgen.asm.tsbi import tsbi_call
from testgen.data.state import TestData
from testgen.data.test_chunk import TestChunk, trap_sigupd_count
from testgen.priv.extensions.Zicfiss import (
    _SATP_OFF,
    SATP_OFF,
    SSAMOSWAP_WIDTHS,
    _smode_prologue,
    _umode_prologue,
    page_table_data_section,
    ssamoswap_only,
    vm_section,
)
from testgen.priv.registry import add_priv_test_generator


def _physical_access(op: str, data: int, address: int) -> list[str]:
    return [
        "#if __riscv_xlen == 64",
        tsbi_call(f"{op}d x{data}, 0(x{address})"),
        "#else",
        tsbi_call(f"{op}w x{data}, 0(x{address})"),
        "#endif",
    ]


def _leaf_address(reg: int) -> str:
    return f"LA(x{reg}, rvtest_slvl0_pg_tbl + (((ZICFISS_VA_SS >> 12) & ZICFISS_VPN_MASK) << ZICFISS_PTE_LOG2))"


def _pmp_setup(pointer: int, scratch: int, mode: str, readable: bool) -> list[str]:
    lines = ["RVTEST_TSBI_GOTO_MMODE", f"LA(x{pointer}, rvtest_zicfiss_retry_pmp)"]
    for index, csr in enumerate(("pmpcfg0", "pmpaddr0", "pmpaddr1")):
        lines.extend([f"csrr x{scratch}, {csr}", f"SREG x{scratch}, {index} * REGWIDTH(x{pointer})"])
    lines.extend(
        [
            "csrw pmpcfg0, x0",
            f"LA(x{scratch}, rvtest_zicfiss_ss_page)",
            f"srli x{scratch}, x{scratch}, 2",
            f"ori x{scratch}, x{scratch}, 0x1FF",
            f"csrw pmpaddr0, x{scratch}",
            f"LI(x{scratch}, -1)",
            f"csrw pmpaddr1, x{scratch}",
            f"LI(x{scratch}, {hex(0x1F18 | int(readable))})",
            f"csrw pmpcfg0, x{scratch}",
            "sfence.vma",
            f"RVTEST_TSBI_GOTO_{mode}MODE",
        ]
    )
    return lines


def _pmp_restore(pointer: int, scratch: int, mode: str) -> list[str]:
    lines = ["RVTEST_TSBI_GOTO_MMODE", "csrw pmpcfg0, x0", f"LA(x{pointer}, rvtest_zicfiss_retry_pmp)"]
    for index, csr in ((1, "pmpaddr0"), (2, "pmpaddr1"), (0, "pmpcfg0")):
        lines.extend([f"LREG x{scratch}, {index} * REGWIDTH(x{pointer})", f"csrw {csr}, x{scratch}"])
    lines.extend(["sfence.vma", f"RVTEST_TSBI_GOTO_{mode}MODE"])
    return lines


def _retry_cases(test_data: TestData, mode: Literal["S", "U"]) -> list[str]:
    prologue = _smode_prologue if mode == "S" else _umode_prologue
    lines = prologue(test_data)
    address, source, result, phase, pointer, scratch = test_data.int_regs.get_registers(6)
    coverpoint = "cp_ssamoswap_retry"
    cg = f"Zicfiss_{mode}_cg"

    for kind, offset in (("invalid", 0x100), ("readonly", 0x200), ("pmp_none", 0x300), ("pmp_read", 0x400)):
        is_pmp = kind.startswith("pmp_")
        for width in SSAMOSWAP_WIDTHS:
            label = test_data.add_testcase(f"{width}_{kind}", coverpoint, cg)
            name = test_data.current_testcase_label
            case = [
                f"LI(x{address}, ZICFISS_VA_SS + {offset})",
                f"LI(x{scratch}, ZICFISS_VA_SS + 0x800)",
                f"csrw ssp, x{scratch}",
            ]
            for delta, value in ((-4, 0xDEADC0DE), (0, 0x77665544), (4, 0x88776655), (8, 0xC001C0DE)):
                case.extend(
                    [
                        f"addi x{pointer}, x{address}, {delta}",
                        f"LI(x{scratch}, {hex(value)})",
                        f"ssamoswap.w x0, x{scratch}, (x{pointer})",
                    ]
                )
            if is_pmp:
                case.extend(_pmp_setup(pointer, scratch, mode, kind == "pmp_read"))
            else:
                case.extend(
                    [
                        _leaf_address(pointer),
                        *_physical_access("l", scratch, pointer),
                        f"andi x{scratch}, x{scratch}, {-2 if kind == 'invalid' else -15}",
                        *([f"ori x{scratch}, x{scratch}, PTE_R"] if kind == "readonly" else []),
                        *_physical_access("s", scratch, pointer),
                        tsbi_call("sfence.vma") if mode == "U" else "sfence.vma",
                    ]
                )
            case.extend(
                [
                    f"LI(x{source}, 0x12345678)",
                    f"LI(x{result}, 0x0DDBA11)",
                    f"LI(x{phase}, 0)",
                    label,
                    f"ssamoswap.{width} x{result}, x{source}, (x{address})",
                ]
            )
            assert test_data.test_chunk is not None
            before = test_data.test_chunk.sigupd_count
            case.extend(write_sigupd(reg, test_data) for reg in (result, source, address))
            case.extend([f"csrr x{scratch}, ssp", write_sigupd(scratch, test_data)])
            for delta in (-4, 0, 4, 8):
                case.extend(
                    [
                        f"LA(x{pointer}, rvtest_zicfiss_ss_page + {offset + delta})",
                        tsbi_call(f"lw x{scratch}, 0(x{pointer})"),
                        write_sigupd(scratch, test_data),
                    ]
                )
            # The same observation block executes once after the fault and once after the retry.
            test_data.test_chunk.sigupd_count += test_data.test_chunk.sigupd_count - before
            case.append(f"bnez x{phase}, {name}_done")
            if is_pmp:
                case.extend(
                    [
                        "RVTEST_TSBI_GOTO_MMODE",
                        f"LI(x{scratch}, 0x1F1B)",
                        f"csrw pmpcfg0, x{scratch}",
                        f"RVTEST_TSBI_GOTO_{mode}MODE",
                    ]
                )
            else:
                case.extend(
                    [
                        _leaf_address(pointer),
                        *_physical_access("l", scratch, pointer),
                        f"andi x{scratch}, x{scratch}, -15",
                        f"ori x{scratch}, x{scratch}, PTE_W | PTE_V",
                        *_physical_access("s", scratch, pointer),
                    ]
                )
            case.extend(
                [
                    tsbi_call("sfence.vma") if mode == "U" else "sfence.vma",
                    f"LI(x{phase}, 1)",
                    # Revisit this PC exactly once to test restart, retaining the original operands.
                    f"j {name}",
                    f"{name}_done:",
                ]
            )
            if is_pmp:
                case.extend(_pmp_restore(pointer, scratch, mode))
                case = [
                    "#if defined(UDB_PMP_NAPOT_SUPPORTED) && UDB_PMP_GRANULARITY <= 12 && UDB_NUM_USABLE_PMP_ENTRIES >= 2",
                    *case,
                    "#endif",
                ]
            lines.extend(ssamoswap_only(width, case))
    lines.extend(SATP_OFF if mode == "S" else _SATP_OFF)
    test_data.int_regs.return_registers([address, source, result, phase, pointer, scratch])
    return vm_section(coverpoint, "Repair SSAMOSWAP permissions and retry at the faulting PC", lines)


def _retry_chunk(test_data: TestData, mode: Literal["S", "U"]) -> list[TestChunk]:
    tc = test_data.begin_test_chunk(f"{mode}_swap_retry")
    tc.code.extend(page_table_data_section())
    tc.code.extend(
        [
            ".pushsection .data",
            ".p2align 3",
            "rvtest_zicfiss_retry_pmp: .zero 3 * 8",
            ".popsection",
            *_retry_cases(test_data, mode),
        ]
    )
    tc.trap_sigupd_count = trap_sigupd_count(8)
    return [test_data.end_test_chunk()]


@add_priv_test_generator(
    "Zicfiss",
    required_extensions=["S", "Zicfiss"],
    march_extensions=["Zicfiss", "Zimop", "Zaamo"],
    extra_defines=["#define BOOT_TO_SMODE"],
)
def make_zicfiss_retry_s(test_data: TestData) -> list[TestChunk]:
    return _retry_chunk(test_data, "S")


@add_priv_test_generator(
    "Zicfiss",
    required_extensions=["S", "Zicfiss"],
    march_extensions=["Zicfiss", "Zimop", "Zaamo"],
)
def make_zicfiss_retry_u(test_data: TestData) -> list[TestChunk]:
    return _retry_chunk(test_data, "U")
