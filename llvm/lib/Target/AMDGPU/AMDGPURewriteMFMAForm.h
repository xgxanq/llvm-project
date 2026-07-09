//===- AMDGPURewriteMFMAForm.h - Standalone MFMA VGPR->AGPR rewrite ------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Standalone MachineFunctionPass that rewrites MFMA instructions from the
/// VGPR-destination form to the AGPR-destination/source form when doing so
/// reduces register pressure spills.  Extracted from RewriteMFMAFormStage in
/// GCNSchedStrategy; runs immediately after the pre-RA machine scheduler.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_TARGET_AMDGPU_AMDGPUREWRITEMFMAFORM_H
#define LLVM_LIB_TARGET_AMDGPU_AMDGPUREWRITEMFMAFORM_H

#include "llvm/CodeGen/MachinePassManager.h"

namespace llvm {

class AMDGPURewriteMFMAFormPass
    : public PassInfoMixin<AMDGPURewriteMFMAFormPass> {
public:
  PreservedAnalyses run(MachineFunction &MF,
                        MachineFunctionAnalysisManager &MFAM);
};

} // namespace llvm

#endif // LLVM_LIB_TARGET_AMDGPU_AMDGPUREWRITEMFMAFORM_H
