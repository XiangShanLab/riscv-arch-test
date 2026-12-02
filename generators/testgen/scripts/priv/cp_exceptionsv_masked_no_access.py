# SPDX-License-Identifier: Apache-2.0
"""Priv coverpoint handler for cp_exceptionsv_masked_no_access.

Masked vector loads access memory and raise exceptions only for active
elements. Both testcases run the same masked strided load with element 1 at the
access-fault address:

1. Element 0 is active and reads valid memory, and element 1 is masked off.
   The load must complete without a trap, leaving vstart=0.
2. Element 1 is active and element 0 is masked off. The same load must trap
   with vstart=1, so the absence of a trap in testcase 1 is not a property of
   the address alone.

Each testcase saves vstart immediately after the load and vd[0], so the
signature checks both the reported trap state and the element that completed.
"""

from __future__ import annotations

from random import seed as set_seed

import vector_testgen_common as common
from priv_coverpoint_registry import register

CP = "cp_exceptionsv_masked_no_access"


def _emit_element1_mask(temp_vec: int, scratch: int, element1_active: bool) -> None:
    """Set v0[i] = 1 for element 1 only, or for every element except element 1."""
    common.writeLine(f"vsetvli x{scratch}, x0, e32, m1, ta, ma", "# VLMAX so vid.v numbers element 1")
    common.writeLine(f"vid.v v{temp_vec}", f"# v{temp_vec}[i] = i")
    common.writeLine(f"LI(x{scratch}, 1)", "# element index under test")
    mnemonic = "vmseq.vx" if element1_active else "vmsne.vx"
    relation = "==" if element1_active else "!="
    common.writeLine(f"{mnemonic} v0, v{temp_vec}, x{scratch}", f"# v0[i] = (i {relation} 1)")


def _capture_testline(
    instruction: str, vd: int, base_reg: int, stride_reg: int, capture_vstart: int, capture_e0: int
) -> str:
    """Execute the masked load, then save vstart and vd[0] for the signature."""
    return "\n".join([
        f"{instruction} v{vd}, (x{base_reg}), x{stride_reg}, v0.t",
        f"    csrr x{capture_vstart}, vstart",
        "    csrw vstart, x0",
        f"    vmv.x.s x{capture_e0}, v{vd}",
    ])


@register(CP)
def make_exceptionsv_masked_no_access(instruction: str) -> None:
    """Run a masked strided load at the access-fault address with element 1 masked on and off."""
    set_seed(common.myhash(instruction + CP))

    # Use SEW=EEW so EMUL=LMUL=1, avoiding register overlap issues
    sew = common.getInstructionEEW(instruction) or common.minSEW_MIN

    # vd must not overlap the mask register v0 (vreg_vmask_rsv), and the
    # handler writes vd before the mask is built.
    instruction_data = common.randomizeVectorInstructionData(
        instruction, sew, common.getBaseSuiteTestCount(),
        vd_val_pointer="vector_random",
        vs2_val_pointer="vector_random",
        vs1_val_pointer="vector_random",
        additional_no_overlap=[["vd", "v0"]],
        masked=True,
    )
    common.remapPrivScalarRegs(instruction_data, instruction)

    vec_data, scalar_data, _, _ = instruction_data
    vd = vec_data["vd"]["reg"]
    base_reg = scalar_data["rs1"]["reg"]
    stride_reg = scalar_data["rs2"]["reg"]

    # v0 holds the mask; vid.v needs a scratch vector register that is not vd.
    temp_vec = 1 if vd != 1 else 2

    common.writeLine(f"\n# Testcase {CP}")
    common.writeLine("#ifdef RVMODEL_ACCESS_FAULT_ADDRESS_LOAD")
    from .cp_exceptionsv_LS import _emit_setup

    def emit_testcase(element1_active: bool) -> None:
        setup_scratch = _emit_setup(instruction, instruction_data, sew)
        mask_scratch = common.pickPrivScratch(scalar_data, exclude=(setup_scratch,))

        # Capture vstart and vd[0] in registers that the SIGUPD link/temp
        # registers (x4/x5/x7/x8/x13/x14) cannot clobber while both are live.
        capture_vstart = common.pickPrivScratch(
            scalar_data, exclude=(setup_scratch, mask_scratch, 7, 8)
        )
        capture_e0 = common.pickPrivScratch(
            scalar_data, exclude=(setup_scratch, mask_scratch, 7, 8, capture_vstart)
        )

        # Element 0 reads random_mask_1; element 1 wraps to the access-fault
        # address because stride = FAULT - base.
        common.writeLine(f"LA(x{base_reg}, random_mask_1)", "# element 0 address (valid memory)")
        common.writeLine(f"LI_FIXED_LEN(x{stride_reg}, RVMODEL_ACCESS_FAULT_ADDRESS_LOAD)", "# element 1 target")
        common.writeLine(f"sub x{stride_reg}, x{stride_reg}, x{base_reg}", "# stride = FAULT - base")

        _emit_element1_mask(temp_vec, mask_scratch, element1_active)
        common.writeLine(f"vsetivli x0, 2, e{sew}, m1, tu, mu", "# vl=2; vma=mu leaves inactive elements undisturbed")

        # vstart is read immediately after the load, before any cleanup or
        # other vector instruction. The masked case must leave it 0; the
        # active-fault case must report the faulting element index 1.
        testline = _capture_testline(instruction, vd, base_reg, stride_reg, capture_vstart, capture_e0)

        common.add_testcase_string(CP, instruction)
        common.writeVecTest(
            instruction, CP, vd, sew, testline,
            vl=2, sig_lmul=1, priv=True, skip_sigupd=True,
            capture_registers=[capture_vstart, capture_e0],
        )

    emit_testcase(element1_active=False)
    emit_testcase(element1_active=True)
    common.writeLine("#endif")
