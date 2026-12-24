//===- AMDGPUPlanVGPRBanks.cpp - Joint VGPR bank assignment ---------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "AMDGPUPlanVGPRBanks.h"
#include "AMDGPU.h"
#include "AMDGPUVGPRMSBMode.h"
#include "GCNSubtarget.h"
#include "GCNVOPDUtils.h"
#include "Utils/AMDGPUBaseInfo.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/DynamicAPInt.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/CodeGen/LazyMachineBlockFrequencyInfo.h"
#include "llvm/CodeGen/LiveIntervals.h"
#include "llvm/CodeGen/LiveRegMatrix.h"
#include "llvm/CodeGen/MachineBlockFrequencyInfo.h"
#include "llvm/CodeGen/MachineInstrBundle.h"
#include "llvm/CodeGen/MachineLoopInfo.h"
#include "llvm/CodeGen/RegisterClassInfo.h"
#include "llvm/CodeGen/VirtRegMap.h"
#include "llvm/InitializePasses.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Target/TargetMachine.h"
#include <optional>

using namespace llvm;

#define DEBUG_TYPE "amdgpu-plan-vgpr-banks"

namespace {

using AMDGPU::getVGPREncodingMSBs;

using PhysAssignment = std::pair<Register, MCRegister>;

class VGPRBankPlanner {
  using ModeTy = AMDGPU::VGPRMSBMode;
  static constexpr unsigned BankSize = AMDGPU::VGPRMSBBankSize;
  // GFX1250 VGPR SRAM read banks are indexed by VGPR address bits [2:0].
  static constexpr unsigned NumReadBanks = 8;
  static constexpr unsigned MaxRefinementRounds = 3;
  static constexpr unsigned MaxSwapChecks = 512;
  static constexpr int64_t SmallSetterChange = 10;

  struct Unit {
    const LiveInterval *Range;
    const TargetRegisterClass *RC;
    unsigned Width;
    MCRegister Original;
    SmallVector<const MachineBasicBlock *, 4> Blocks;
  };

  struct ProjectedOperand {
    unsigned Index;
    Register VirtReg;
    MCRegister PhysReg;
  };

  struct ScoredInstruction {
    const MachineInstr *MI;
    const AMDGPU::OpName *Slots;
    const AMDGPU::OpName *SecondSlots;
    SmallVector<ProjectedOperand, 4> Operands;
    std::optional<ModeTy> Required;
    std::optional<ModeTy> Commuted;
    bool CommuteChecked = false;
  };

  struct Cost {
    DynamicAPInt Weighted;
    int64_t InLoops = 0;
    int64_t OutsideLoops = 0;
  };

  struct BlockVALUScore {
    unsigned Pairs = 0;
    unsigned Conflicts = 0;
  };

  struct VALUScore {
    DynamicAPInt Pairs;
    DynamicAPInt Conflicts;

    bool betterThan(const VALUScore &Other) const {
      if (Pairs != Other.Pairs)
        return Pairs > Other.Pairs;
      return Conflicts < Other.Conflicts;
    }
  };

  MachineFunction &MF;
  VirtRegMap &VRM;
  LiveIntervals &LIS;
  LiveRegMatrix &Matrix;
  const MachineLoopInfo &Loops;
  ArrayRef<DynamicAPInt> Weights;
  const MachineRegisterInfo &MRI;
  const SIRegisterInfo &TRI;
  const SIInstrInfo &TII;
  const RegisterClassInfo &RCI;
  MachineBasicBlock *Scratch = nullptr;
  unsigned VGPRLimit = 0;
  SmallVector<Unit, 32> Units;
  SmallVector<SmallVector<ScoredInstruction, 0>, 0> BlockInstructions;
  // Setter counts for the current complete assignment, indexed by block ID.
  SmallVector<unsigned, 0> BlockCosts;
  SmallVector<std::optional<BlockVALUScore>, 0> BlockVALUScores;
  bool EnableVOPD = false;

  MCRegister
  getAllocatedPhysReg(const MachineOperand &MO,
                      ArrayRef<PhysAssignment> Overrides = {}) const {
    Register Reg = MO.getReg();
    if (!Reg)
      return {};
    MCRegister Phys =
        Reg.isPhysical() ? Reg.asMCReg() : resolveRegister(Reg, Overrides);
    if (Phys && MO.getSubReg())
      Phys = TRI.getSubReg(Phys, MO.getSubReg());
    return Phys;
  }

  bool canPlanAroundInlineAsm(const MachineInstr &MI) const {
    if (MI.getOpcode() == TargetOpcode::INLINEASM_BR ||
        MI.readsRegister(AMDGPU::MODE, &TRI) ||
        MI.modifiesRegister(AMDGPU::MODE, &TRI))
      return false;

    bool HasVGPR = false;
    auto IsHighVGPR = [&](MCRegister Reg) {
      return getVGPREncodingMSBs(Reg, TRI) != 0;
    };
    for (const MachineOperand &MO : MI.operands()) {
      if (!MO.isReg())
        continue;
      Register Reg = MO.getReg();
      if (!Reg || !TRI.isVGPR(MRI, Reg))
        continue;
      MCRegister Phys = getAllocatedPhysReg(MO);
      if (!Phys || IsHighVGPR(Phys) || any_of(TRI.subregs(Phys), IsHighVGPR))
        return false;
      HasVGPR = true;
    }

    // Require lowering to reset the selectors for any declared VGPR operands.
    return !HasVGPR || TII.hasVGPRUses(MI);
  }

  void appendCopyModes(const MachineInstr &MI,
                       SmallVectorImpl<ScoredInstruction> &Instructions) {
    if (MI.isBundled() || MI.allDefsAreDead() || MI.getOperand(1).isUndef())
      return;

    MCRegister Dst = getAllocatedPhysReg(MI.getOperand(0));
    MCRegister Src = getAllocatedPhysReg(MI.getOperand(1));
    if (!Dst || !Src || Dst == Src)
      return;

    const auto *DstRC = TRI.getPhysRegBaseClass(Dst);
    const auto *SrcRC = TRI.getPhysRegBaseClass(Src);
    // Direct copies into VGPRs from SGPRs or VGPRs need no scavenging.
    if (!DstRC || !SrcRC || !TRI.isVGPRClass(DstRC) ||
        (!TRI.isVGPRClass(SrcRC) && !TRI.isSGPRClass(SrcRC)))
      return;

    unsigned DstSize = TRI.getRegSizeInBits(*DstRC);
    unsigned SrcSize = TRI.getRegSizeInBits(*SrcRC);
    const GCNSubtarget &ST = MF.getSubtarget<GCNSubtarget>();
    if (DstSize != SrcSize &&
        (!ST.getCLOpts().fix_16_bit_physreg_copies ||
         !ST.useRealTrue16Insts() || std::min(DstSize, SrcSize) != 16 ||
         std::max(DstSize, SrcSize) != 32))
      return;

    // COPY operands keep their assignments during planning. Record the modes
    // of the moves that post-RA expansion will emit, in their expansion order.
    TII.copyPhysReg(*Scratch, Scratch->end(), MI.getDebugLoc(), Dst, Src,
                    /*KillSrc=*/false);
    for (const MachineInstr &Move : Scratch->instrs()) {
      auto [Slots, SecondSlots] =
          AMDGPU::getVGPRLoweringOperandTables(Move.getDesc());
      if (Slots)
        Instructions.push_back(
            {&MI,
             nullptr,
             nullptr,
             {},
             AMDGPU::getVGPRMSBMode(Move, TII, TRI, Slots, SecondSlots),
             {}});
    }
    Scratch->clear();
  }

  bool canMoveOperand(const MachineOperand &MO) const {
    const MachineInstr &MI = *MO.getParent();
    if (MI.isImplicitDef())
      return true;
    if (MO.isImplicit() || MI.isBundled() || MI.isInlineAsm())
      return false;
    if (MO.isTied() &&
        MI.getOperand(MI.findTiedOperandIdx(MO.getOperandNo())).getReg() !=
            MO.getReg())
      return false;

    auto [Slots, SecondSlots] =
        AMDGPU::getVGPRLoweringOperandTables(MI.getDesc());
    // Preserve constraints shared by VOPD's two components and any operand
    // whose encoding is outside the MSB slots, including COPY operands.
    if (!Slots || SecondSlots)
      return false;
    return any_of(ArrayRef(Slots, ModeTy::NumSlots), [&](AMDGPU::OpName Name) {
      return TII.getNamedOperand(MI, Name) == &MO;
    });
  }

  void collectUnits() {
    BitVector AntiHinted(MRI.getNumVirtRegs());
    for (unsigned I : seq(MRI.getNumVirtRegs())) {
      auto AntiHints =
          MRI.getRegAllocationAntiHints(Register::index2VirtReg(I));
      if (!AntiHints.empty())
        AntiHinted.set(I);
      for (Register Other : AntiHints)
        AntiHinted.set(Other.virtRegIndex());
    }

    for (unsigned I : seq(MRI.getNumVirtRegs())) {
      Register Reg = Register::index2VirtReg(I);
      MCRegister Phys = VRM.getPhys(Reg);
      if (!Phys || AntiHinted.test(I) || VRM.getPreSplitReg(Reg) ||
          MRI.getRegAllocationHint(Reg).first || !LIS.hasInterval(Reg) ||
          MRI.reg_nodbg_empty(Reg))
        continue;
      const LiveInterval &Range = LIS.getInterval(Reg);
      const TargetRegisterClass *RC = MRI.getRegClass(Reg);
      if (!TRI.isVGPRClass(RC) || Range.empty())
        continue;
      unsigned Bits = TRI.getRegSizeInBits(*RC);
      unsigned Width = divideCeil(Bits, 32u);
      Unit Candidate{&Range, RC, Width, Phys, {}};
      if (Bits % 32 || !fitsBudget(Candidate, Phys) ||
          !all_of(MRI.reg_nodbg_operands(Reg),
                  [&](const MachineOperand &MO) { return canMoveOperand(MO); }))
        continue;
      SmallSetVector<const MachineBasicBlock *, 4> Blocks;
      for (const MachineInstr &MI : MRI.reg_nodbg_instructions(Reg))
        Blocks.insert(MI.getParent());
      Candidate.Blocks = Blocks.takeVector();
      Units.push_back(std::move(Candidate));
    }

    stable_sort(Units, [](const Unit &A, const Unit &B) {
      return A.Range->beginIndex() < B.Range->beginIndex();
    });
  }

  MCRegister resolveRegister(Register Reg,
                             ArrayRef<PhysAssignment> Overrides) const {
    for (const auto &[VirtReg, PhysReg] : Overrides)
      if (VirtReg == Reg)
        return PhysReg;
    return VRM.getPhys(Reg);
  }

  std::optional<ModeTy> commuteProjected(const ScoredInstruction &Instr) const {
    if (!Instr.MI->isCommutable() ||
        any_of(Instr.Operands,
               [](const ProjectedOperand &Op) { return !Op.PhysReg; }))
      return std::nullopt;

    // The target hook needs an owning function for operand legality checks.
    // Keep the projected instruction in a block outside the function's CFG.
    MachineInstr *Projected = MF.CloneMachineInstr(Instr.MI);
    for (const ProjectedOperand &Op : Instr.Operands)
      Projected->getOperand(Op.Index).substPhysReg(Op.PhysReg, TRI);
    Scratch->push_back(Projected);
    std::optional<ModeTy> Mode;
    if (TII.commuteInstruction(*Projected))
      Mode = AMDGPU::getVGPRMSBMode(*Projected, TII, TRI, Instr.Slots,
                                    Instr.SecondSlots);
    Projected->eraseFromParent();
    return Mode;
  }

  // Simulate setters on the current instruction stream, including the
  // lowering pass's operand exchange and piggybacking rules.
  unsigned score(const MachineBasicBlock &MBB,
                 ArrayRef<PhysAssignment> Overrides) {
    ModeTy Current, Reset;
    for (auto &Op : Reset.Ops)
      Op.MSBits = 0;
    unsigned Setters = 0;
    bool HasRecentSetter = false;
    auto Apply = [&](ModeTy Required) {
      bool Rewritten = false;
      if (Current.update(Required, Rewritten) &&
          (Rewritten || !HasRecentSetter)) {
        Current = Required;
        ++Setters;
        HasRecentSetter = true;
      }
    };
    unsigned Block = MBB.getNumber();
    for (ScoredInstruction &Instr : BlockInstructions[Block]) {
      if (!Instr.Slots) {
        if (Instr.Required) {
          Apply(*Instr.Required);
          continue;
        }
        unsigned Opcode = Instr.MI->getOpcode();
        // Lowering preserves the mode across the FP16_OVFL write, but later
        // setters cannot piggyback on a setter from before the write.
        if (SIInstrInfo::isSSetRegImm32(Opcode))
          HasRecentSetter = false;
        else if (Opcode == AMDGPU::S_ENDPGM || Opcode == AMDGPU::S_ENDPGM_SAVED)
          Current = {};
        else
          Apply(Reset);
        continue;
      }

      // A trial usually changes only a few instructions in the block. Reuse
      // the cached modes only while all projected registers match.
      bool Changed = false;
      for (ProjectedOperand &Op : Instr.Operands) {
        MCRegister Phys = resolveRegister(Op.VirtReg, Overrides);
        Changed |= Phys != Op.PhysReg;
        Op.PhysReg = Phys;
      }
      if (Changed || !Instr.Required) {
        Instr.Required = AMDGPU::getVGPRMSBMode(
            *Instr.MI, TII, TRI, Instr.Slots, Instr.SecondSlots,
            [&](Register Reg) { return resolveRegister(Reg, Overrides); });
        Instr.CommuteChecked = false;
      }
      if (!Current.isCompatible(*Instr.Required)) {
        if (!Instr.CommuteChecked) {
          Instr.Commuted = commuteProjected(Instr);
          Instr.CommuteChecked = true;
        }
        if (Instr.Commuted && Current.isCompatible(*Instr.Commuted)) {
          bool Unused = false;
          Current.update(*Instr.Commuted, Unused);
          continue;
        }
      }
      Apply(*Instr.Required);
    }
    Apply(Reset);
    return Setters;
  }

  std::optional<Cost> score(ArrayRef<const MachineBasicBlock *> Blocks,
                            ArrayRef<PhysAssignment> Overrides = {},
                            const Cost *Baseline = nullptr) {
    Cost Result;
    for (const MachineBasicBlock *MBB : Blocks) {
      unsigned Number = MBB->getNumber();
      unsigned Setters =
          Overrides.empty() ? BlockCosts[Number] : score(*MBB, Overrides);
      Result.Weighted += Weights[Number] * DynamicAPInt(Setters);
      if (Loops.getLoopFor(MBB))
        Result.InLoops += Setters;
      else
        Result.OutsideLoops += Setters;
    }
    if (Baseline) {
      int64_t LoopSavings = Baseline->InLoops - Result.InLoops;
      int64_t OutsideIncrease = Result.OutsideLoops - Baseline->OutsideLoops;
      // Skip small trade-offs that raise the unweighted setter count.
      if (LoopSavings > 0 && OutsideIncrease > LoopSavings &&
          OutsideIncrease <= SmallSetterChange) {
        LLVM_DEBUG({
          dbgs() << "Rejected bank assignment";
          for (const auto &[Reg, Phys] : Overrides)
            dbgs() << ' ' << printReg(Reg) << " -> " << printReg(Phys, &TRI);
          dbgs() << ": saves " << LoopSavings << " setters in loops, adds "
                 << OutsideIncrease << " outside loops\n";
        });
        return std::nullopt;
      }
    }
    return Result;
  }

  void refreshBlockCosts() {
    for (const MachineBasicBlock &MBB : MF)
      BlockCosts[MBB.getNumber()] = score(MBB, {});
  }

  DynamicAPInt scoreFunction() const {
    DynamicAPInt Cost;
    for (const MachineBasicBlock &MBB : MF)
      Cost +=
          Weights[MBB.getNumber()] * DynamicAPInt(BlockCosts[MBB.getNumber()]);
    return Cost;
  }

  bool fitsBudget(const Unit &U, MCRegister Phys) const {
    unsigned End = TRI.getHWRegIndex(Phys) + U.Width;
    unsigned BankEnd = (getVGPREncodingMSBs(Phys, TRI) + 1) * BankSize;
    return End <= std::min(VGPRLimit, BankEnd);
  }

  MCRegister findRegister(const Unit &U, unsigned Bank) const {
    if (getVGPREncodingMSBs(U.Original, TRI) == Bank &&
        fitsBudget(U, U.Original) &&
        Matrix.checkInterference(*U.Range, U.Original) ==
            LiveRegMatrix::IK_Free)
      return U.Original;
    for (MCPhysReg Phys : RCI.getOrder(U.RC)) {
      if (getVGPREncodingMSBs(Phys, TRI) == Bank && fitsBudget(U, Phys) &&
          Matrix.checkInterference(*U.Range, Phys) == LiveRegMatrix::IK_Free)
        return Phys;
    }
    return {};
  }

  unsigned getVGPRLimit() const {
    unsigned Limit = 0;
    for (MCPhysReg Phys : RCI.getOrder(&AMDGPU::VGPR_32RegClass))
      if (Matrix.isPhysRegUsed(Phys) ||
          MRI.isPhysRegUsed(Phys, /*SkipRegMaskTest=*/true))
        Limit = std::max(Limit, TRI.getHWRegIndex(Phys) + 1);
    return Limit;
  }

  bool isReadBankInstruction(const MachineInstr &MI) const {
    return !MI.isBundled() && !TII.isDPP(MI) &&
           !AMDGPU::isTrue16Inst(MI.getOpcode()) &&
           TII.isVALU(MI, /*AllowLDSDMA=*/false) &&
           (TII.isVOP1(MI) || TII.isVOP2(MI) || TII.isVOPC(MI) ||
            TII.isVOP3(MI) || TII.isVOP3P(MI));
  }

  unsigned scoreReadBanks(const MachineInstr &MI,
                          ArrayRef<PhysAssignment> Overrides) const {
    if (!isReadBankInstruction(MI))
      return 0;
    SmallSetVector<unsigned, 3> Sources;
    for (const MachineOperand &MO : MI.operands()) {
      if (!MO.isReg() || !MO.getReg() ||
          !TRI.isVectorRegister(MRI, MO.getReg()))
        continue;

      // Model only ordinary DWORD accesses. Half-register and wider accesses
      // may need extra reads or use multiple passes.
      MCRegister Phys = getAllocatedPhysReg(MO, Overrides);
      if (MO.isImplicit() || !AMDGPU::VGPR_32RegClass.contains(Phys))
        return 0;
      if (MO.isUse() && !MO.isUndef())
        Sources.insert(TRI.getHWRegIndex(Phys));
    }
    unsigned Reads[NumReadBanks] = {};
    for (unsigned Index : Sources)
      ++Reads[Index % NumReadBanks];
    // Count potentially serialized SRAM reads if no source is cached or
    // forwarded. A repeated read of the same VGPR needs only one value.
    return std::max(1u, *llvm::max_element(Reads)) - 1;
  }

  MachineInstr *projectInstruction(const MachineInstr &MI,
                                   ArrayRef<PhysAssignment> Overrides) {
    MachineInstr *Projected = MF.CloneMachineInstr(&MI);
    for (MachineOperand &MO : Projected->operands()) {
      if (!MO.isReg() || !MO.getReg().isVirtual())
        continue;
      MCRegister Phys = resolveRegister(MO.getReg(), Overrides);
      if (!Phys) {
        MF.deleteMachineInstr(Projected);
        return nullptr;
      }
      MO.substPhysReg(Phys, TRI);
    }
    Scratch->push_back(Projected);
    return Projected;
  }

  bool canPair(const MachineInstr &First, const MachineInstr &Second,
               ArrayRef<PhysAssignment> Overrides) {
    if (!EnableVOPD || First.isBundled() || Second.isBundled())
      return false;
    const auto &ST = MF.getSubtarget<GCNSubtarget>();
    unsigned Family = AMDGPU::getVOPDEncodingFamily(ST);
    auto CanPairOpcodes = [&](bool Extended) {
      auto A = AMDGPU::getCanBeVOPD(First.getOpcode(), Family, Extended);
      auto B = AMDGPU::getCanBeVOPD(Second.getOpcode(), Family, Extended);
      return (A.X && B.Y) || (A.Y && B.X);
    };
    if (!CanPairOpcodes(false) && !(ST.hasVOPD3() && CanPairOpcodes(true)))
      return false;

    auto Clear = scope_exit([&] { Scratch->clear(); });
    MachineInstr *A = projectInstruction(First, Overrides);
    MachineInstr *B = projectInstruction(Second, Overrides);
    if (!A || !B)
      return false;
    auto Match = tryMatchVOPDPair(TII, *A, *B);
    // A late literal fixup also needs a free scalar register and adds a move.
    return Match && Match->LiteralFixups.empty();
  }

  BlockVALUScore scoreBlockVALU(const MachineBasicBlock &MBB,
                                ArrayRef<PhysAssignment> Overrides) {
    BlockVALUScore Score;
    // Every candidate covers two adjacent instructions. Choosing the
    // leftmost available edge maximizes the number of disjoint pairs.
    for (auto I = MBB.begin(), E = MBB.end(); I != E;) {
      const MachineInstr &MI = *I;
      I = next_nodbg(I, E);
      if (MI.isDebugInstr())
        continue;
      if (I != E && canPair(MI, *I, Overrides)) {
        ++Score.Pairs;
        I = next_nodbg(I, E);
      } else {
        Score.Conflicts += scoreReadBanks(MI, Overrides);
      }
    }
    return Score;
  }

  VALUScore scoreVALU(ArrayRef<const MachineBasicBlock *> Blocks,
                      ArrayRef<PhysAssignment> Overrides = {}) {
    VALUScore Score;
    for (const MachineBasicBlock *MBB : Blocks) {
      unsigned Number = MBB->getNumber();
      auto &Cached = BlockVALUScores[Number];
      BlockVALUScore BlockScore;
      if (Overrides.empty()) {
        if (!Cached)
          Cached = scoreBlockVALU(*MBB, {});
        BlockScore = *Cached;
      } else {
        BlockScore = scoreBlockVALU(*MBB, Overrides);
      }
      Score.Pairs += Weights[Number] * DynamicAPInt(BlockScore.Pairs);
      Score.Conflicts += Weights[Number] * DynamicAPInt(BlockScore.Conflicts);
    }
    return Score;
  }

  VALUScore scoreVALUChange(ArrayRef<const MachineBasicBlock *> Blocks,
                            ArrayRef<PhysAssignment> Overrides) {
    VALUScore Before = scoreVALU(Blocks);
    VALUScore After = scoreVALU(Blocks, Overrides);
    return {After.Pairs - Before.Pairs, After.Conflicts - Before.Conflicts};
  }

  bool improveVALU() {
    bool Changed = false;
    for (const Unit &U : Units) {
      if (U.Width != 1)
        continue;
      Register Reg = U.Range->reg();
      if (none_of(MRI.reg_nodbg_instructions(Reg), [&](const MachineInstr &MI) {
            return isReadBankInstruction(MI) ||
                   (EnableVOPD && TII.isVALU(MI, /*AllowLDSDMA=*/false));
          }))
        continue;
      MCRegister From = VRM.getPhys(Reg);
      const VALUScore OriginalScore = scoreVALU(U.Blocks);
      VALUScore BestScore = OriginalScore;
      if (!EnableVOPD && BestScore.Conflicts == 0)
        continue;

      unsigned Bank = getVGPREncodingMSBs(From, TRI);
      unsigned FromReadBank = TRI.getHWRegIndex(From) % NumReadBanks;
      BitVector Tested(NumReadBanks);
      Tested.set(FromReadBank);
      MCRegister Best;
      for (MCPhysReg Phys : RCI.getOrder(U.RC)) {
        if (getVGPREncodingMSBs(Phys, TRI) != Bank || !fitsBudget(U, Phys))
          continue;
        unsigned ReadBank = TRI.getHWRegIndex(Phys) % NumReadBanks;
        if (Tested.test(ReadBank) ||
            Matrix.checkInterference(*U.Range, Phys) != LiveRegMatrix::IK_Free)
          continue;
        Tested.set(ReadBank);
        VALUScore Score = scoreVALU(U.Blocks, {{Reg, Phys}});
        bool KeepsLowBits = (FromReadBank & 3) == (ReadBank & 3);
        bool PreferLowBits =
            Best && KeepsLowBits &&
            (TRI.getHWRegIndex(Best) & 3) != (FromReadBank & 3) &&
            !BestScore.betterThan(Score);
        if (!Score.betterThan(BestScore) && !PreferLowBits)
          continue;
        // Changing a physical operand can affect whether lowering commutes an
        // instruction. Keep the setter count of every affected block.
        if (VGPRLimit > BankSize && any_of(U.Blocks, [&](const auto *MBB) {
              return score(*MBB, {{Reg, Phys}}) != BlockCosts[MBB->getNumber()];
            }))
          continue;
        Best = Phys;
        BestScore = Score;
        if (Tested.all())
          break;
      }
      if (!Best)
        continue;
      Matrix.unassign(*U.Range);
      Matrix.assign(*U.Range, Best);
      for (const MachineBasicBlock *MBB : U.Blocks)
        BlockVALUScores[MBB->getNumber()].reset();
      LLVM_DEBUG(dbgs() << "Recolored " << printReg(Reg) << " from "
                        << printReg(From, &TRI) << " to "
                        << printReg(Best, &TRI)
                        << (BestScore.Pairs > OriginalScore.Pairs
                                ? " for VOPD\n"
                                : " for VGPR read banks\n"));
      Changed = true;
    }
    return Changed;
  }

  void removeAssignments() {
    for (const Unit &U : Units)
      if (VRM.hasPhys(U.Range->reg()))
        Matrix.unassign(*U.Range);
  }

  void restoreOriginal() {
    removeAssignments();
    for (const Unit &U : Units)
      Matrix.assign(*U.Range, U.Original);
  }

  // Build a second complete assignment in live-range start order. An
  // unassigned operand leaves its slot unspecified in the estimate.
  bool seedByCost() {
    removeAssignments();
    for (const Unit &U : Units) {
      MCRegister Best;
      DynamicAPInt BestCost;
      unsigned NumBanks = divideCeil(VGPRLimit, BankSize);
      unsigned OriginalBank = getVGPREncodingMSBs(U.Original, TRI);
      for (unsigned Offset : seq(NumBanks)) {
        unsigned Bank = (OriginalBank + Offset) % NumBanks;
        if (MCRegister Phys = findRegister(U, Bank)) {
          DynamicAPInt Cost =
              score(U.Blocks, {{U.Range->reg(), Phys}})->Weighted;
          if (!Best || Cost < BestCost) {
            Best = Phys;
            BestCost = Cost;
          }
        }
      }
      if (!Best)
        return false;
      Matrix.assign(*U.Range, Best);
    }
    return true;
  }

  bool tryImprove(const Unit &U, ArrayRef<Unit> Peers, unsigned &SwapChecks) {
    MCRegister From = VRM.getPhys(U.Range->reg());
    unsigned CurrentBank = getVGPREncodingMSBs(From, TRI);
    const Cost CurrentCost = *score(U.Blocks);
    MCRegister Best;
    const Unit *BestPeer = nullptr;
    DynamicAPInt BestGain;
    std::optional<VALUScore> BestVALU;
    auto IsBetter = [&](const DynamicAPInt &Gain,
                        ArrayRef<const MachineBasicBlock *> Blocks,
                        ArrayRef<PhysAssignment> Overrides) {
      if (Gain != BestGain) {
        if (Gain < BestGain)
          return false;
        BestVALU.reset();
        return true;
      }
      if (!Best)
        return false;
      if (!BestVALU) {
        SmallSetVector<const MachineBasicBlock *, 8> BestBlocks(from_range,
                                                                U.Blocks);
        SmallVector<PhysAssignment, 2> BestAssignments = {
            {U.Range->reg(), Best}};
        if (BestPeer) {
          BestBlocks.set_union(BestPeer->Blocks);
          BestAssignments.push_back({BestPeer->Range->reg(), From});
        }
        BestVALU = scoreVALUChange(BestBlocks.getArrayRef(), BestAssignments);
      }
      VALUScore VALU = scoreVALUChange(Blocks, Overrides);
      if (!VALU.betterThan(*BestVALU))
        return false;
      BestVALU = VALU;
      return true;
    };

    for (unsigned Bank : seq(divideCeil(VGPRLimit, BankSize))) {
      if (Bank == CurrentBank)
        continue;
      if (MCRegister Phys = findRegister(U, Bank)) {
        auto Candidate =
            score(U.Blocks, {{U.Range->reg(), Phys}}, &CurrentCost);
        if (!Candidate)
          continue;
        DynamicAPInt Gain = CurrentCost.Weighted - Candidate->Weighted;
        if (IsBetter(Gain, U.Blocks, {{U.Range->reg(), Phys}})) {
          Best = Phys;
          BestGain = Gain;
        }
      }
    }

    // Compare the free move with exchanges involving the same instructions or
    // competing live ranges. Score each exchange as a single change.
    for (const Unit &Peer : Peers) {
      if (SwapChecks == MaxSwapChecks)
        break;
      MCRegister Other = VRM.getPhys(Peer.Range->reg());
      if (Peer.Width != U.Width ||
          getVGPREncodingMSBs(Other, TRI) == CurrentBank ||
          !is_contained(RCI.getOrder(U.RC), Other) ||
          !is_contained(RCI.getOrder(Peer.RC), From))
        continue;
      SmallSetVector<const MachineBasicBlock *, 8> Blocks(from_range, U.Blocks);
      Blocks.set_union(Peer.Blocks);
      if (Blocks.size() == U.Blocks.size() + Peer.Blocks.size() &&
          !U.Range->overlaps(*Peer.Range))
        continue;
      ++SwapChecks;

      const Cost Baseline = *score(Blocks.getArrayRef());
      auto Candidate = score(
          Blocks.getArrayRef(),
          {{U.Range->reg(), Other}, {Peer.Range->reg(), From}}, &Baseline);
      if (!Candidate)
        continue;
      DynamicAPInt Gain = Baseline.Weighted - Candidate->Weighted;
      if (Gain < BestGain || Gain == 0)
        continue;

      Matrix.unassign(*U.Range);
      Matrix.unassign(*Peer.Range);
      // Both destinations are wholly inside different banks.
      bool Fits =
          Matrix.checkInterference(*U.Range, Other) == LiveRegMatrix::IK_Free &&
          Matrix.checkInterference(*Peer.Range, From) == LiveRegMatrix::IK_Free;
      Matrix.assign(*U.Range, From);
      Matrix.assign(*Peer.Range, Other);
      if (Fits &&
          IsBetter(Gain, Blocks.getArrayRef(),
                   {{U.Range->reg(), Other}, {Peer.Range->reg(), From}})) {
        Best = Other;
        BestPeer = &Peer;
        BestGain = Gain;
      }
    }

    if (!Best)
      return false;

    Matrix.unassign(*U.Range);
    if (BestPeer)
      Matrix.unassign(*BestPeer->Range);
    Matrix.assign(*U.Range, Best);
    if (BestPeer) {
      Matrix.assign(*BestPeer->Range, From);
      LLVM_DEBUG(dbgs() << "Swapped " << printReg(U.Range->reg()) << " and "
                        << printReg(BestPeer->Range->reg()) << " (" << BestGain
                        << ")\n");
    }
    SmallSetVector<const MachineBasicBlock *, 8> ChangedBlocks(from_range,
                                                               U.Blocks);
    if (BestPeer)
      ChangedBlocks.set_union(BestPeer->Blocks);
    for (const MachineBasicBlock *MBB : ChangedBlocks) {
      BlockCosts[MBB->getNumber()] = score(*MBB, {});
      BlockVALUScores[MBB->getNumber()].reset();
    }
    return true;
  }

public:
  VGPRBankPlanner(VirtRegMap &VRM, LiveIntervals &LIS, LiveRegMatrix &Matrix,
                  const RegisterClassInfo &RCI, const MachineLoopInfo &Loops,
                  ArrayRef<DynamicAPInt> Weights)
      : MF(VRM.getMachineFunction()), VRM(VRM), LIS(LIS), Matrix(Matrix),
        Loops(Loops), Weights(Weights), MRI(MF.getRegInfo()),
        TRI(*MF.getSubtarget<GCNSubtarget>().getRegisterInfo()),
        TII(*MF.getSubtarget<GCNSubtarget>().getInstrInfo()), RCI(RCI) {}

  bool run() {
    for (unsigned I : seq(MRI.getNumVirtRegs())) {
      Register Reg = Register::index2VirtReg(I);
      if (VRM.getStackSlot(Reg) != VirtRegMap::NO_STACK_SLOT &&
          !TRI.isSGPRClass(MRI.getRegClass(Reg))) {
        LLVM_DEBUG(dbgs() << MF.getName() << ": VGPR allocation spilled\n");
        return false;
      }
    }

    VGPRLimit = getVGPRLimit();

    // A write to FP16_OVFL alone preserves all VGPR MSB selectors.
    constexpr unsigned FP16Overflow =
        AMDGPU::Hwreg::HwregEncoding::encode(AMDGPU::Hwreg::ID_MODE, 23, 1);
    for (const MachineBasicBlock &MBB : MF)
      for (const MachineInstr &MI : MBB.instrs()) {
        if (MI.isCall() || (MI.isInlineAsm() && !canPlanAroundInlineAsm(MI)) ||
            MI.getOpcode() == AMDGPU::S_SET_VGPR_MSB)
          return false;
        if (SIInstrInfo::isSSetReg(MI.getOpcode())) {
          const MachineOperand *HwReg =
              TII.getNamedOperand(MI, AMDGPU::OpName::simm16);
          if (!HwReg || !HwReg->isImm() || HwReg->getImm() != FP16Overflow)
            return false;
        }
      }

    collectUnits();
    if (Units.empty())
      return false;

    Scratch = MF.CreateMachineBasicBlock(nullptr, MF.front().getBBID());
    scope_exit DeleteScratch([&] { MF.deleteMachineBasicBlock(Scratch); });

    const GCNSubtarget &ST = MF.getSubtarget<GCNSubtarget>();
    EnableVOPD = AMDGPU::hasVOPD(ST) && ST.isWave32() &&
                 valueOr(ST.getCLOpts().enable_vopd,
                         MF.getTarget().getOptLevel() >= CodeGenOptLevel::Less);
    BlockVALUScores.resize(MF.getNumBlockIDs());
    if (VGPRLimit <= BankSize)
      return improveVALU();
    BlockInstructions.resize(MF.getNumBlockIDs());
    for (const MachineBasicBlock &MBB : MF) {
      auto &Instructions = BlockInstructions[MBB.getNumber()];
      for (const MachineInstr &MI : MBB.instrs()) {
        if (MI.isMetaInstruction())
          continue;
        if (MI.isCopy()) {
          appendCopyModes(MI, Instructions);
          continue;
        }
        // Match the VGPR mode reset before inline asm in lowering.
        if (MI.isTerminator() || (MI.isInlineAsm() && TII.hasVGPRUses(MI)) ||
            (ST.hasSetregVGPRMSBFixup() &&
             SIInstrInfo::isSSetRegImm32(MI.getOpcode()))) {
          Instructions.push_back({&MI, nullptr, nullptr, {}, {}, {}});
          continue;
        }
        auto [Slots, SecondSlots] =
            AMDGPU::getVGPRLoweringOperandTables(MI.getDesc());
        if (!Slots)
          continue;
        Instructions.push_back({&MI, Slots, SecondSlots, {}, {}, {}});
        ScoredInstruction &Instr = Instructions.back();
        for (const auto &[Index, MO] : enumerate(MI.operands()))
          if (MO.isReg() && MO.getReg().isVirtual())
            Instr.Operands.push_back({unsigned(Index), MO.getReg(), {}});
      }
    }

    BlockCosts.resize(MF.getNumBlockIDs());
    refreshBlockCosts();
    DynamicAPInt OriginalCost = scoreFunction();
    if (OriginalCost == 0)
      return improveVALU();

    const auto &CLOpts = ST.getCLOpts();
    const SmallVector<unsigned, 0> OriginalBlockCosts = BlockCosts;

    // Compare the spill-free allocation already made by Greedy with an
    // assignment that chooses by MSB cost as intervals become live.
    bool Seeded = seedByCost();
    if (Seeded)
      refreshBlockCosts();
    DynamicAPInt SeedCost = Seeded ? scoreFunction() : OriginalCost;
    LLVM_DEBUG(dbgs() << MF.getName() << ": Greedy " << OriginalCost
                      << ", live-order seed " << SeedCost
                      << (Seeded ? "\n" : " (placement failed)\n"));
    if (SeedCost >= OriginalCost) {
      restoreOriginal();
      BlockCosts = OriginalBlockCosts;
    }

    for (unsigned Round = 0; Round < MaxRefinementRounds; ++Round) {
      bool Changed = false;
      unsigned Checks = 0;
      for (unsigned I : seq(Units.size()))
        Changed |=
            tryImprove(Units[I], ArrayRef(Units).drop_front(I + 1), Checks);
      if (!Changed)
        break;
    }

    DynamicAPInt FinalCost = scoreFunction();
    LLVM_DEBUG(dbgs() << MF.getName() << ": final bank cost " << FinalCost
                      << '\n');
    if (FinalCost >= OriginalCost ||
        (CLOpts.vgpr_bank_plan_no_block_regression &&
         llvm::any_of(MF, [&](const MachineBasicBlock &MBB) {
           unsigned Number = MBB.getNumber();
           return BlockCosts[Number] > OriginalBlockCosts[Number];
         }))) {
      restoreOriginal();
      BlockCosts = OriginalBlockCosts;
      for (auto &Score : BlockVALUScores)
        Score.reset();
      return improveVALU();
    }
    VGPRLimit = getVGPRLimit();
    improveVALU();
    return true;
  }
};

bool planVGPRBanks(MachineFunction &MF, const MachineLoopInfo &Loops,
                   const MachineBlockFrequencyInfo *MBFI, VirtRegMap &VRM,
                   LiveIntervals &LIS, LiveRegMatrix &Matrix,
                   const RegisterClassInfo &RCI) {
  if (!MF.getSubtarget<GCNSubtarget>().hasVGPRMSBs() ||
      MF.getFunction().getCallingConv() != CallingConv::AMDGPU_KERNEL ||
      MF.getProperties().hasNoVRegs())
    return false;

  SmallVector<DynamicAPInt, 0> Weights(MF.getNumBlockIDs());
  const bool HasFrequency = MBFI && MBFI->getEntryFreq() != BlockFrequency(0);
  for (const MachineBasicBlock &MBB : MF) {
    DynamicAPInt &Weight = Weights[MBB.getNumber()];
    if (HasFrequency) {
      // Preserve MBFI's integer weights. Widen the signed cost as needed so
      // saturation cannot turn distinct candidate scores into a tie.
      uint64_t Frequency = MBFI->getBlockFreq(&MBB).getFrequency();
      Weight = isUInt<63>(Frequency) ? DynamicAPInt(int64_t(Frequency))
                                     : DynamicAPInt(APInt(65, Frequency));
    } else {
      int64_t DepthWeight = 1;
      for (unsigned Depth = std::min(Loops.getLoopDepth(&MBB), 4u); Depth;
           --Depth)
        DepthWeight *= 10;
      Weight = DynamicAPInt(DepthWeight);
    }
    LLVM_DEBUG(dbgs() << MF.getName() << " bb." << MBB.getNumber()
                      << " bank weight " << Weight << '\n');
  }
  return VGPRBankPlanner(VRM, LIS, Matrix, RCI, Loops, Weights).run();
}

class AMDGPUPlanVGPRBanksLegacy : public MachineFunctionPass {
public:
  static char ID;
  AMDGPUPlanVGPRBanksLegacy() : MachineFunctionPass(ID) {}

  bool runOnMachineFunction(MachineFunction &MF) override {
    if (skipFunction(MF.getFunction()))
      return false;
    const auto &CLOpts = MF.getSubtarget<GCNSubtarget>().getCLOpts();
    return planVGPRBanks(
        MF, getAnalysis<MachineLoopInfoWrapperPass>().getLI(),
        CLOpts.vgpr_bank_plan_block_frequency
            ? &getAnalysis<LazyMachineBlockFrequencyInfoPass>().getBFI()
            : nullptr,
        getAnalysis<VirtRegMapWrapperLegacy>().getVRM(),
        getAnalysis<LiveIntervalsWrapperPass>().getLIS(),
        getAnalysis<LiveRegMatrixWrapperLegacy>().getLRM(),
        getAnalysis<MachineRegisterClassInfoWrapperPass>().getRCI());
  }

  void getAnalysisUsage(AnalysisUsage &AU) const override {
    AU.addRequired<LazyMachineBlockFrequencyInfoPass>();
    AU.addRequired<MachineLoopInfoWrapperPass>();
    AU.addRequired<VirtRegMapWrapperLegacy>();
    AU.addRequired<LiveIntervalsWrapperPass>();
    AU.addRequired<LiveRegMatrixWrapperLegacy>();
    AU.addRequired<MachineRegisterClassInfoWrapperPass>();
    AU.setPreservesAll();
    MachineFunctionPass::getAnalysisUsage(AU);
  }
};

} // namespace

char AMDGPUPlanVGPRBanksLegacy::ID = 0;
char &llvm::AMDGPUPlanVGPRBanksLegacyID = AMDGPUPlanVGPRBanksLegacy::ID;

INITIALIZE_PASS_BEGIN(AMDGPUPlanVGPRBanksLegacy, DEBUG_TYPE,
                      "AMDGPU Plan VGPR Banks", false, false)
INITIALIZE_PASS_DEPENDENCY(LazyMachineBlockFrequencyInfoPass)
INITIALIZE_PASS_DEPENDENCY(MachineLoopInfoWrapperPass)
INITIALIZE_PASS_DEPENDENCY(VirtRegMapWrapperLegacy)
INITIALIZE_PASS_DEPENDENCY(LiveIntervalsWrapperPass)
INITIALIZE_PASS_DEPENDENCY(LiveRegMatrixWrapperLegacy)
INITIALIZE_PASS_DEPENDENCY(MachineRegisterClassInfoWrapperPass)
INITIALIZE_PASS_END(AMDGPUPlanVGPRBanksLegacy, DEBUG_TYPE,
                    "AMDGPU Plan VGPR Banks", false, false)

PreservedAnalyses
AMDGPUPlanVGPRBanksPass::run(MachineFunction &MF,
                             MachineFunctionAnalysisManager &MFAM) {
  const auto &CLOpts = MF.getSubtarget<GCNSubtarget>().getCLOpts();
  planVGPRBanks(MF, MFAM.getResult<MachineLoopAnalysis>(MF),
                CLOpts.vgpr_bank_plan_block_frequency
                    ? &MFAM.getResult<MachineBlockFrequencyAnalysis>(MF)
                    : nullptr,
                MFAM.getResult<VirtRegMapAnalysis>(MF),
                MFAM.getResult<LiveIntervalsAnalysis>(MF),
                MFAM.getResult<LiveRegMatrixAnalysis>(MF),
                MFAM.getResult<MachineRegisterClassAnalysis>(MF));
  return PreservedAnalyses::all();
}
