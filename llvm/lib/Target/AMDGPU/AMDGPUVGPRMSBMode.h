//===- AMDGPUVGPRMSBMode.h -- VGPR operand encoding mode ----------*- C++
//-*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_TARGET_AMDGPU_AMDGPUVGPRMSBMODE_H
#define LLVM_LIB_TARGET_AMDGPU_AMDGPUVGPRMSBMODE_H

#include "SIDefines.h"
#include "SIInstrInfo.h"
#include "Utils/AMDGPUBaseInfo.h"

namespace llvm::AMDGPU {

inline constexpr unsigned VGPRMSBBankSize = HWEncoding::LO256_REG_IDX_MASK + 1;

struct VGPRMSBMode {
  static constexpr unsigned NumSlots = 4;
  static constexpr unsigned BitsPerSlot = 2;
  static constexpr unsigned Width = NumSlots * BitsPerSlot;

  struct SlotMode {
    // A missing field does not constrain the register bank.
    std::optional<unsigned> MSBits;

    bool update(const SlotMode &New, bool &Rewritten) {
      if (!New.MSBits)
        return false;
      bool Changed = *New.MSBits != MSBits.value_or(0);
      Rewritten |= Changed && MSBits.has_value();
      MSBits = New.MSBits;
      return Changed;
    }
  };

  SlotMode Ops[NumSlots];

  bool update(const VGPRMSBMode &New, bool &Rewritten) {
    bool Changed = false;
    for (unsigned I : seq(NumSlots))
      Changed |= Ops[I].update(New.Ops[I], Rewritten);
    return Changed;
  }

  unsigned encode() const {
    unsigned Value = 0;
    for (const auto &[I, Op] : enumerate(Ops))
      Value |= Op.MSBits.value_or(0) << (I * BitsPerSlot);
    return Value;
  }

  void print(raw_ostream &OS) const {
    static constexpr const char *Names[] = {"src0", "src1", "src2", "dst"};
    OS << '{';
    for (unsigned I : seq(NumSlots)) {
      if (I)
        OS << ", ";
      OS << Names[I] << '=';
      if (Ops[I].MSBits)
        OS << *Ops[I].MSBits;
      else
        OS << '?';
    }
    OS << '}';
  }

  bool isCompatible(const VGPRMSBMode &New) const {
    for (unsigned I : seq(NumSlots))
      if (New.Ops[I].MSBits && Ops[I].MSBits.value_or(0) != *New.Ops[I].MSBits)
        return false;
    return true;
  }
};

inline VGPRMSBMode
getVGPRMSBMode(const MachineInstr &MI, const SIInstrInfo &TII,
               const SIRegisterInfo &TRI, const OpName *Ops,
               const OpName *SecondOps,
               function_ref<MCRegister(Register)> ResolveVirtReg = {}) {
  auto GetMSBs = [&](const MachineOperand *Op) -> std::optional<unsigned> {
    if (!Op || !Op->isReg() || !Op->getReg())
      return std::nullopt;
    Register Reg = Op->getReg();
    MCRegister Phys;
    if (Reg.isPhysical())
      Phys = Reg.asMCReg();
    else if (ResolveVirtReg)
      Phys = ResolveVirtReg(Reg);
    if (Phys && Op->getSubReg())
      Phys = TRI.getSubReg(Phys, Op->getSubReg());
    if (!Phys)
      return std::nullopt;
    const TargetRegisterClass *RC = TRI.getPhysRegBaseClass(Phys);
    if (!RC || !TRI.isVGPRClass(RC))
      return std::nullopt;
    return getVGPREncodingMSBs(Phys, TRI);
  };

  VGPRMSBMode Mode;
  for (unsigned I : seq(VGPRMSBMode::NumSlots)) {
    const MachineOperand *Op = TII.getNamedOperand(MI, Ops[I]);
    std::optional<unsigned> MSBits = GetMSBs(Op);
    if (SecondOps) {
      const MachineOperand *Other = TII.getNamedOperand(MI, SecondOps[I]);
      std::optional<unsigned> OtherBits = GetMSBs(Other);
      assert((!MSBits || !OtherBits || MSBits == OtherBits) &&
             "Invalid VOPD pair was created");
      if (!MSBits) {
        Op = Other;
        MSBits = OtherBits;
      }
    }
    if (!MSBits)
      continue;

    // A tied VOP2 src2 is addressed through the destination field. Real VOP3
    // src2 operands still have their own field even when they are tied.
    if (Ops[I] == OpName::src2 && !Op->isDef() && Op->isTied() &&
        (SIInstrInfo::isVOP2(MI) ||
         (SIInstrInfo::isVOP3(MI) && TII.hasVALU32BitEncoding(MI.getOpcode()))))
      continue;
    Mode.Ops[I].MSBits = MSBits;
  }
  return Mode;
}

} // namespace llvm::AMDGPU

#endif // LLVM_LIB_TARGET_AMDGPU_AMDGPUVGPRMSBMODE_H
