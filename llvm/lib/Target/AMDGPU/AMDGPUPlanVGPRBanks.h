//===- AMDGPUPlanVGPRBanks.h - Joint VGPR bank assignment ---------*- C++
//-*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_TARGET_AMDGPU_AMDGPUPLANVGPRBANKS_H
#define LLVM_LIB_TARGET_AMDGPU_AMDGPUPLANVGPRBANKS_H

#include "llvm/CodeGen/MachinePassManager.h"

namespace llvm {

class PassRegistry;

class AMDGPUPlanVGPRBanksPass
    : public RequiredPassInfoMixin<AMDGPUPlanVGPRBanksPass> {
public:
  PreservedAnalyses run(MachineFunction &MF,
                        MachineFunctionAnalysisManager &MFAM);
};

void initializeAMDGPUPlanVGPRBanksLegacyPass(PassRegistry &);
extern char &AMDGPUPlanVGPRBanksLegacyID;

} // namespace llvm

#endif // LLVM_LIB_TARGET_AMDGPU_AMDGPUPLANVGPRBANKS_H
