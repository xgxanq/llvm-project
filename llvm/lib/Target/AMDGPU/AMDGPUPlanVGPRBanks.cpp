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
#include "SIFrameLowering.h"
#include "SIMachineFunctionInfo.h"
#include "Utils/AMDGPUBaseInfo.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DynamicAPInt.h"
#include "llvm/ADT/EquivalenceClasses.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallBitVector.h"
#include "llvm/CodeGen/LazyMachineBlockFrequencyInfo.h"
#include "llvm/CodeGen/LiveIntervals.h"
#include "llvm/CodeGen/LiveRegMatrix.h"
#include "llvm/CodeGen/MachineBlockFrequencyInfo.h"
#include "llvm/CodeGen/MachineFrameInfo.h"
#include "llvm/CodeGen/MachineInstrBundle.h"
#include "llvm/CodeGen/MachineLoopInfo.h"
#include "llvm/CodeGen/RegisterClassInfo.h"
#include "llvm/CodeGen/VirtRegMap.h"
#include "llvm/InitializePasses.h"
#include "llvm/Support/AMDGPUAddrSpace.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Target/TargetMachine.h"
#include <array>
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
  static constexpr unsigned MaxSetterGroupSize = 8;
  static constexpr unsigned MaxSetterGroupChecks = 128;
  static constexpr unsigned MaxModeMergeChecks = 32;
  static constexpr unsigned MaxGroupRegisterChecks = 256;
  static constexpr unsigned MaxGroupRegisterChoices = 8;
  static constexpr unsigned MaxGroupLayouts = 4;
  static constexpr int64_t SmallSetterChange = 10;

  struct Unit {
    const LiveInterval *Range;
    const TargetRegisterClass *RC;
    unsigned Width;
    MCRegister Original;
    SmallVector<const MachineBasicBlock *, 4> Blocks;
  };

  using BlockRange = std::pair<SlotIndex, SlotIndex>;

  struct ProjectedOperand {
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

  struct SlotDemand {
    Register Reg;
    unsigned Slot;
    unsigned Bank;
  };

  struct ModeSegment {
    SmallVector<SlotDemand, 8> Demands;
    bool MergeWithPrevious = false;
    unsigned LastVirtualDemandEnd = 0;
  };

  struct BlockVALUScore {
    unsigned Pairs = 0;
    unsigned Conflicts = 0;
  };

  struct VALUInstruction {
    const MachineInstr *MI;
    unsigned ReadConflicts = 0;
    bool CanPairNext = false;
  };

  using VALUBlock = SmallVector<VALUInstruction, 0>;

  struct VALUScore {
    DynamicAPInt Pairs;
    DynamicAPInt Conflicts;

    void add(BlockVALUScore Score, const DynamicAPInt &Weight) {
      Pairs += Weight * DynamicAPInt(Score.Pairs);
      Conflicts += Weight * DynamicAPInt(Score.Conflicts);
    }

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

  bool hasEncodableScratchFrame() const {
    const MachineFrameInfo &Frame = MF.getFrameInfo();
    const auto &ST = MF.getSubtarget<GCNSubtarget>();
    const auto &FuncInfo = *MF.getInfo<SIMachineFunctionInfo>();
    // For this kernel PEI does not add callee-save or frame-pointer spills.
    if (!FuncInfo.isEntryFunction() || MF.getFunction().hasGC() ||
        MF.getWinEHFuncInfo() || *TRI.getCalleeSavedRegs(&MF) ||
        ST.getFrameLowering()->hasFP(MF) || TRI.hasBasePointer(MF) ||
        Frame.hasCalls() || Frame.hasTailCall() ||
        Frame.hasOpaqueSPAdjustment() || Frame.getObjectIndexBegin() != 0 ||
        Frame.getUseLocalStackAllocationBlock() ||
        !ST.hasFlatScratchEnabled() || !ST.hasFlatScratchSTMode() ||
        ST.hasMAIInsts())
      return false;

    uint64_t Bound = 0;
    auto AddObject = [&](uint64_t Size, Align Alignment) {
      Bound = SaturatingAdd(Bound, Size, uint64_t(Alignment.value() - 1));
    };
    // Include non-default stack objects: PEI can move SGPR spills to the
    // default stack. Each live object can incur its own worst-case padding.
    for (int FI = 0, E = Frame.getObjectIndexEnd(); FI != E; ++FI)
      if (!Frame.isDeadObjectIndex(FI))
        AddObject(Frame.getObjectSize(FI), Frame.getObjectAlign(FI));
    if (!FuncInfo.getOptionalScavengeFI())
      AddObject(TRI.getSpillSize(AMDGPU::SGPR_32RegClass),
                TRI.getSpillAlign(AMDGPU::SGPR_32RegClass));
    // SIFrameLowering::processFunctionBeforeFrameFinalized can also add
    // two DWORD-sized and DWORD-aligned slots for the SGPR memory fallback.
    AddObject(4, Align(4));
    AddObject(4, Align(4));
    return isUInt<63>(Bound) &&
           TII.isLegalFLATOffset(Bound, AMDGPUAS::PRIVATE_ADDRESS,
                                 AMDGPU::FlatAddrSpace::FlatScratch);
  }

  std::optional<ModeTy> getDirectSpillMode(const MachineInstr &MI) const {
    // ST and SADDR have the same VGPR operands. Use the SADDR descriptor to
    // check the data register class and find its MODE slot in either case.
    unsigned Opcode;
    switch (MI.getOpcode()) {
    case AMDGPU::SI_SPILL_V32_SAVE:
      Opcode = AMDGPU::SCRATCH_STORE_DWORD_SADDR;
      break;
    case AMDGPU::SI_SPILL_V32_RESTORE:
      Opcode = AMDGPU::SCRATCH_LOAD_DWORD_SADDR;
      break;
    case AMDGPU::SI_SPILL_V64_SAVE:
      Opcode = AMDGPU::SCRATCH_STORE_DWORDX2_SADDR;
      break;
    case AMDGPU::SI_SPILL_V64_RESTORE:
      Opcode = AMDGPU::SCRATCH_LOAD_DWORDX2_SADDR;
      break;
    default:
      return std::nullopt;
    }

    const MachineOperand *FI = TII.getNamedOperand(MI, AMDGPU::OpName::vaddr);
    const MachineOperand *Offset =
        TII.getNamedOperand(MI, AMDGPU::OpName::offset);
    if (!FI->isFI() || !Offset->isImm() || Offset->getImm() != 0)
      return std::nullopt;
    const MachineFrameInfo &Frame = MF.getFrameInfo();
    if (Frame.getStackID(FI->getIndex()) != TargetStackID::Default ||
        !Frame.isSpillSlotObjectIndex(FI->getIndex()))
      return std::nullopt;

    const MachineOperand *Data = TII.getNamedOperand(MI, AMDGPU::OpName::vdata);
    if (!Data->isReg() || Data->isUndef())
      return std::nullopt;
    MCRegister Phys = getAllocatedPhysReg(*Data);
    // PEI may move reserved WWM registers before expanding spills.
    if (!Phys || MRI.isReserved(Phys))
      return std::nullopt;
    AMDGPU::OpName Name =
        MI.mayStore() ? AMDGPU::OpName::vdata : AMDGPU::OpName::vdst;
    int DataIdx = AMDGPU::getNamedOperandIdx(Opcode, Name);
    assert(DataIdx >= 0 && "Missing flat scratch data operand");
    const MCInstrDesc &Desc = TII.get(Opcode);
    // An unaligned pair may expand into two DWORD accesses.
    if (!TII.getRegClass(Desc, DataIdx)->contains(Phys))
      return std::nullopt;

    auto [Slots, SecondSlots] = AMDGPU::getVGPRLoweringOperandTables(Desc);
    assert(Slots && !SecondSlots && "Expected flat scratch operand slots");
    ArrayRef Names(Slots, ModeTy::NumSlots);
    auto Slot = llvm::find(Names, Name);
    assert(Slot != Names.end() && "Missing flat scratch data slot");
    ModeTy Mode;
    Mode.Ops[Slot - Names.begin()].MSBits = getVGPREncodingMSBs(Phys, TRI);
    return Mode;
  }

  bool canMoveOperand(const MachineOperand &MO) const {
    const MachineInstr &MI = *MO.getParent();
    if (MI.isImplicitDef())
      return true;
    if (MO.isImplicit() || MI.isBundled() || MI.isInlineAsm() ||
        SIInstrInfo::isSpill(MI))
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

  void collectUnits(const BitVector &SpillBlocks,
                    ArrayRef<BlockRange> SpillRanges) {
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
      if (!SpillBlocks.empty() &&
          VRM.getStackSlot(Reg) != VirtRegMap::NO_STACK_SLOT)
        continue;
      if (!SpillRanges.empty()) {
        // Protect physical liveness at late frame-index expansion, including
        // intervals live through a spill block without an operand in it.
        if (llvm::any_of(Range, [&](const LiveRange::Segment &Segment) {
              auto Block = llvm::upper_bound(
                  SpillRanges, Segment.start,
                  [](SlotIndex Start, const BlockRange &Block) {
                    return Start < Block.second;
                  });
              return Block != SpillRanges.end() && Block->first < Segment.end;
            }))
          continue;
      }
      unsigned Bits = TRI.getRegSizeInBits(*RC);
      unsigned Width = divideCeil(Bits, 32u);
      Unit Candidate{&Range, RC, Width, Phys, {}};
      if (Bits % 32 || !fitsBudget(Candidate, Phys) ||
          !all_of(MRI.reg_nodbg_operands(Reg), [&](const MachineOperand &MO) {
            return (SpillBlocks.empty() ||
                    !SpillBlocks.test(
                        MO.getParent()->getParent()->getNumber())) &&
                   canMoveOperand(MO);
          }))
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

  std::optional<ModeTy>
  commuteProjected(const ScoredInstruction &Instr,
                   ArrayRef<PhysAssignment> Overrides) const {
    if (!Instr.MI->isCommutable() ||
        any_of(Instr.Operands,
               [](const ProjectedOperand &Op) { return !Op.PhysReg; }))
      return std::nullopt;

    MachineInstr *Projected = projectInstruction(*Instr.MI, Overrides);
    assert(Projected && "The projected operands have physical assignments");
    auto Erase = scope_exit([&] { Projected->eraseFromParent(); });
    if (!TII.commuteInstruction(*Projected))
      return std::nullopt;
    return AMDGPU::getVGPRMSBMode(*Projected, TII, TRI, Instr.Slots,
                                  Instr.SecondSlots);
  }

  void recordModeDemands(ModeSegment &Segment, const ModeTy &Required,
                         const ScoredInstruction *Instr) const {
    bool HasVirtualDemand = false;
    for (unsigned Slot : seq(ModeTy::NumSlots)) {
      auto Bank = Required.Ops[Slot].MSBits;
      if (!Bank)
        continue;
      const MachineOperand *MO =
          Instr && !Instr->SecondSlots
              ? TII.getNamedOperand(*Instr->MI, Instr->Slots[Slot])
              : nullptr;
      Register Reg = MO && MO->isReg() && MO->getReg().isVirtual()
                         ? MO->getReg()
                         : Register();
      Segment.Demands.push_back({Reg, Slot, *Bank});
      HasVirtualDemand |= bool(Reg);
    }
    if (HasVirtualDemand)
      Segment.LastVirtualDemandEnd = Segment.Demands.size();
  }

  // Simulate setters on the current instruction stream, including the
  // lowering pass's operand exchange and piggybacking rules.
  unsigned score(const MachineBasicBlock &MBB,
                 ArrayRef<PhysAssignment> Overrides,
                 SmallVectorImpl<ModeSegment> *Segments = nullptr) {
    ModeTy Current, Reset;
    for (auto &Op : Reset.Ops)
      Op.MSBits = 0;
    unsigned Setters = 0;
    bool HasRecentSetter = false;
    ModeSegment *Segment = nullptr;
    if (Segments) {
      // Before the first setter all fields are zero. Unlike a setter, block
      // entry cannot be changed to provide another field on demand.
      Segment = &Segments->emplace_back();
      recordModeDemands(*Segment, Reset, nullptr);
    }
    auto Apply = [&](ModeTy Required, const ScoredInstruction *Instr = nullptr,
                     bool Track = true) {
      bool Rewritten = false;
      if (Current.update(Required, Rewritten) &&
          (Rewritten || !HasRecentSetter)) {
        Current = Required;
        ++Setters;
        HasRecentSetter = true;
        if (Segments && Track)
          Segment =
              &Segments->emplace_back(ModeSegment{{}, Segment != nullptr});
      }
      // The segment also owns demands piggybacked onto its setter.
      if (Segment && Track)
        recordModeDemands(*Segment, Required, Instr);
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
        Segment = nullptr;
        if (SIInstrInfo::isSSetRegImm32(Opcode))
          HasRecentSetter = false;
        else if (Opcode == AMDGPU::S_ENDPGM || Opcode == AMDGPU::S_ENDPGM_SAVED)
          Current = {};
        else
          Apply(Reset, nullptr, /*Track=*/false);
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
          Instr.Commuted = commuteProjected(Instr, Overrides);
          Instr.CommuteChecked = true;
        }
        if (Instr.Commuted && Current.isCompatible(*Instr.Commuted)) {
          Apply(*Instr.Commuted);
          continue;
        }
      }
      Apply(*Instr.Required, &Instr);
    }
    Apply(Reset, nullptr, /*Track=*/false);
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
                                   ArrayRef<PhysAssignment> Overrides) const {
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
    // Target hooks need an owning function for operand legality checks.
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

  template <typename RangeT, typename CanPairT, typename ReadBanksT>
  static BlockVALUScore scoreVALUInstructions(RangeT &&Instructions,
                                              CanPairT CanPair,
                                              ReadBanksT ReadBanks) {
    BlockVALUScore Score;
    // Every candidate covers two adjacent instructions. Choosing the
    // leftmost available edge maximizes the number of disjoint pairs.
    for (auto I = Instructions.begin(), E = Instructions.end(); I != E;) {
      const auto &Instr = *I;
      ++I;
      if (I != E && CanPair(Instr, *I)) {
        ++Score.Pairs;
        ++I;
      } else {
        Score.Conflicts += ReadBanks(Instr);
      }
    }
    return Score;
  }

  BlockVALUScore scoreBlockVALU(const MachineBasicBlock &MBB,
                                ArrayRef<PhysAssignment> Overrides) {
    return scoreVALUInstructions(
        instructionsWithoutDebug(MBB.begin(), MBB.end()),
        [&](const MachineInstr &First, const MachineInstr &Second) {
          return canPair(First, Second, Overrides);
        },
        [&](const MachineInstr &MI) { return scoreReadBanks(MI, Overrides); });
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
      Score.add(BlockScore, Weights[Number]);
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
    // This is the last allocation phase. Cache the read score of each
    // instruction and the eligibility of each adjacent edge. A single-register
    // trial can only change facts about instructions that reference it.
    SmallVector<VALUBlock, 0> Blocks(MF.getNumBlockIDs());
    DenseMap<const MachineInstr *, unsigned> InstructionIndices;
    auto ScoreBlocks = [&](const Unit &U) {
      VALUScore Score;
      for (const MachineBasicBlock *MBB : U.Blocks) {
        unsigned Number = MBB->getNumber();
        auto &Instructions = Blocks[Number];
        if (Instructions.empty()) {
          for (const MachineInstr &MI :
               instructionsWithoutDebug(MBB->begin(), MBB->end())) {
            InstructionIndices.try_emplace(&MI, Instructions.size());
            Instructions.push_back({&MI, scoreReadBanks(MI, {})});
          }
          for (unsigned I = 1, E = Instructions.size(); I < E; ++I)
            Instructions[I - 1].CanPairNext =
                canPair(*Instructions[I - 1].MI, *Instructions[I].MI, {});
        }
        // Selecting a different pair may affect later pairs, so replay the
        // same leftmost-first selection even when only one edge changed.
        BlockVALUScore BlockScore = scoreVALUInstructions(
            Instructions,
            [](const VALUInstruction &First, const VALUInstruction &) {
              return First.CanPairNext;
            },
            [](const VALUInstruction &Instr) { return Instr.ReadConflicts; });
        Score.add(BlockScore, Weights[Number]);
      }
      return Score;
    };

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
      const VALUScore OriginalScore = ScoreBlocks(U);
      VALUScore BestScore = OriginalScore;
      if (!EnableVOPD && BestScore.Conflicts == 0)
        continue;

      SmallVector<std::pair<VALUBlock *, unsigned>, 8> Affected;
      for (const MachineInstr &MI : MRI.reg_nodbg_instructions(Reg)) {
        auto It = InstructionIndices.find(&MI);
        if (It != InstructionIndices.end())
          Affected.emplace_back(&Blocks[MI.getParent()->getNumber()],
                                It->second);
      }
      auto UpdateFacts = [&](MCRegister Phys) {
        const PhysAssignment Override{Reg, Phys};
        for (const auto &[Instructions, Index] : Affected) {
          auto &Current = (*Instructions)[Index];
          Current.ReadConflicts = scoreReadBanks(*Current.MI, Override);
          if (Index + 1 < Instructions->size())
            Current.CanPairNext =
                canPair(*Current.MI, *(*Instructions)[Index + 1].MI, Override);
          if (Index != 0) {
            auto &Prev = (*Instructions)[Index - 1];
            Prev.CanPairNext = canPair(*Prev.MI, *Current.MI, Override);
          }
        }
      };

      unsigned Bank = getVGPREncodingMSBs(From, TRI);
      unsigned FromReadBank = TRI.getHWRegIndex(From) % NumReadBanks;
      SmallBitVector Tested(NumReadBanks);
      Tested.set(FromReadBank);
      MCRegister Best;
      MCRegister LastScored = From;
      for (MCPhysReg Phys : RCI.getOrder(U.RC)) {
        if (getVGPREncodingMSBs(Phys, TRI) != Bank || !fitsBudget(U, Phys))
          continue;
        unsigned ReadBank = TRI.getHWRegIndex(Phys) % NumReadBanks;
        if (Tested.test(ReadBank) ||
            Matrix.checkInterference(*U.Range, Phys) != LiveRegMatrix::IK_Free)
          continue;
        Tested.set(ReadBank);
        UpdateFacts(Phys);
        LastScored = Phys;
        VALUScore Score = ScoreBlocks(U);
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
      // Leave the facts consistent with the assignment used by the next unit.
      MCRegister Final = Best ? Best : From;
      if (LastScored != Final)
        UpdateFacts(Final);
      if (!Best)
        continue;
      Matrix.unassign(*U.Range);
      Matrix.assign(*U.Range, Best);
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
    updateBlockScores(ChangedBlocks.getArrayRef());
    return true;
  }

  void updateBlockScores(ArrayRef<const MachineBasicBlock *> Blocks) {
    for (const MachineBasicBlock *MBB : Blocks) {
      BlockCosts[MBB->getNumber()] = score(*MBB, {});
      BlockVALUScores[MBB->getNumber()].reset();
    }
  }

  using UnitBank = std::pair<const Unit *, unsigned>;

  struct GroupChoice {
    SmallVector<PhysAssignment, 4> Assignments;
    DynamicAPInt Gain;
    VALUScore VALU;
  };

  struct RegisterDomain {
    const Unit *U;
    SmallVector<MCRegister, MaxGroupRegisterChoices> Regs;
  };

  RegisterDomain getRegisterDomain(const Unit &U, unsigned Bank,
                                   unsigned &Checks) {
    RegisterDomain Domain{&U, {}};
    SmallVector<MCRegister, MaxGroupRegisterChoices> SameReadBank;
    SmallBitVector ReadBanks(NumReadBanks);
    for (MCPhysReg Phys : RCI.getOrder(U.RC)) {
      if (getVGPREncodingMSBs(Phys, TRI) != Bank || !fitsBudget(U, Phys))
        continue;
      if (!Checks)
        break;
      --Checks;
      if (Matrix.checkInterference(*U.Range, Phys) != LiveRegMatrix::IK_Free)
        continue;
      unsigned ReadBank = TRI.getHWRegIndex(Phys) % NumReadBanks;
      if (ReadBanks.test(ReadBank))
        SameReadBank.push_back(Phys);
      else {
        ReadBanks.set(ReadBank);
        Domain.Regs.push_back(Phys);
      }
      if (Domain.Regs.size() + SameReadBank.size() == MaxGroupRegisterChoices)
        break;
    }
    Domain.Regs.append(SameReadBank.begin(), SameReadBank.end());
    return Domain;
  }

  void placeSetterGroup(ArrayRef<RegisterDomain> Domains, unsigned &Checks,
                        unsigned &Layouts, function_ref<void()> Evaluate) {
    if (Domains.empty()) {
      --Layouts;
      Evaluate();
      return;
    }
    // Try the most constrained interval first. Prefer a wider interval on a
    // tie because it can overlap several smaller candidates.
    const auto &First =
        *llvm::min_element(Domains, [](const auto &A, const auto &B) {
          if (A.Regs.size() != B.Regs.size())
            return A.Regs.size() < B.Regs.size();
          return A.U->Width > B.U->Width;
        });
    for (MCRegister Phys : First.Regs) {
      Matrix.assign(*First.U->Range, Phys);
      SmallVector<RegisterDomain, MaxSetterGroupSize - 1> Remaining;
      for (const RegisterDomain &Domain : Domains) {
        if (&Domain == &First)
          continue;
        RegisterDomain &Filtered =
            Remaining.emplace_back(RegisterDomain{Domain.U, {}});
        for (MCRegister Candidate : Domain.Regs) {
          // The other assignments were checked when their domains were built.
          if (TRI.regsOverlap(Phys, Candidate)) {
            if (!Checks)
              continue;
            --Checks;
            if (Matrix.checkInterference(*Domain.U->Range, Candidate) !=
                LiveRegMatrix::IK_Free)
              continue;
          }
          Filtered.Regs.push_back(Candidate);
        }
        if (Filtered.Regs.empty())
          break;
      }
      if (Remaining.empty() || !Remaining.back().Regs.empty())
        placeSetterGroup(Remaining, Checks, Layouts, Evaluate);
      Matrix.unassign(*First.U->Range);
      if (!Layouts || !Checks)
        return;
    }
  }

  void trySetterGroup(ArrayRef<UnitBank> Group,
                      std::optional<GroupChoice> &Best) {
    LLVM_DEBUG({
      dbgs() << "Trying VGPR setter group:";
      for (const auto &[U, Bank] : Group)
        dbgs() << ' ' << printReg(U->Range->reg()) << " bank " << Bank;
      dbgs() << '\n';
    });
    SmallSetVector<const MachineBasicBlock *, 8> Blocks;
    SmallVector<PhysAssignment, 4> Original;
    for (const auto &[U, Bank] : Group) {
      Blocks.insert_range(U->Blocks);
      Register Reg = U->Range->reg();
      Original.emplace_back(Reg, VRM.getPhys(Reg));
      Matrix.unassign(*U->Range);
    }
    auto Restore = scope_exit([&] {
      for (const auto &[Assignment, Before] : zip_equal(Group, Original))
        Matrix.assign(*Assignment.first->Range, Before.second);
    });

    unsigned Checks = MaxGroupRegisterChecks;
    SmallVector<RegisterDomain, MaxSetterGroupSize> Domains;
    for (const auto &[U, Bank] : Group) {
      Domains.push_back(getRegisterDomain(*U, Bank, Checks));
      if (Domains.back().Regs.empty())
        return;
    }

    // BlockCosts still describes the complete assignment before the trial.
    auto Affected = Blocks.getArrayRef();
    const Cost Baseline = *score(Affected);
    std::optional<VALUScore> OriginalVALU;
    unsigned Layouts = MaxGroupLayouts;
    placeSetterGroup(Domains, Checks, Layouts, [&] {
      SmallVector<PhysAssignment, 4> Overrides;
      for (const auto &[Reg, Phys] : Original)
        Overrides.emplace_back(Reg, VRM.getPhys(Reg));
      auto Candidate = score(Affected, Overrides, &Baseline);
      if (!Candidate || Candidate->Weighted >= Baseline.Weighted)
        return;
      DynamicAPInt Gain = Baseline.Weighted - Candidate->Weighted;
      if (Best && Gain < Best->Gain)
        return;

      // The live matrix currently contains the trial. Use explicit overrides
      // to score the original mapping without changing the cached baseline.
      if (!OriginalVALU)
        OriginalVALU = scoreVALU(Affected, Original);
      VALUScore VALU = scoreVALU(Affected, Overrides);
      VALU.Pairs -= OriginalVALU->Pairs;
      VALU.Conflicts -= OriginalVALU->Conflicts;
      if (!Best || Gain > Best->Gain || VALU.betterThan(Best->VALU))
        Best =
            GroupChoice{std::move(Overrides), std::move(Gain), std::move(VALU)};
    });
  }

  void tryModeMerge(ArrayRef<SlotDemand> Left, ArrayRef<SlotDemand> Right,
                    ArrayRef<const Unit *> Movable, unsigned &Checks,
                    std::optional<GroupChoice> &Best) {
    // An interval used by multiple slots connects their high bits. Use one
    // equivalence class per slot, and intersect the fixed demands in each
    // class.
    constexpr unsigned NumBanks = 1u << ModeTy::BitsPerSlot;
    unsigned BankMask = (1u << divideCeil(VGPRLimit, BankSize)) - 1;
    std::array<unsigned, ModeTy::NumSlots> Allowed;
    Allowed.fill(BankMask);
    SmallMapVector<Register, unsigned, 8> SlotsByReg;
    for (ArrayRef<SlotDemand> Demands : {Left, Right}) {
      for (const SlotDemand &Demand : Demands) {
        if (Demand.Reg && Movable[Demand.Reg.virtRegIndex()])
          SlotsByReg[Demand.Reg] |= 1u << Demand.Slot;
        else
          Allowed[Demand.Slot] &= 1u << Demand.Bank;
      }
    }
    if (SlotsByReg.size() < 2 || llvm::is_contained(Allowed, 0u))
      return;

    EquivalenceClasses<unsigned> Slots;
    for (unsigned Slot : seq(ModeTy::NumSlots))
      Slots.insert(Slot);
    for (const auto &[Reg, Mask] : SlotsByReg)
      for (unsigned Slot : seq(ModeTy::NumSlots))
        if (Mask & (1u << Slot))
          Slots.unionSets(llvm::countr_zero(Mask), Slot);
    for (unsigned Slot : seq(ModeTy::NumSlots))
      Allowed[*Slots.findLeader(Slot)] &= Allowed[Slot];
    if (llvm::is_contained(Allowed, 0u))
      return;

    using BankCounts = std::array<unsigned, NumBanks>;
    std::array<BankCounts, ModeTy::NumSlots> OriginalBanks{};
    SmallSetVector<unsigned, ModeTy::NumSlots> Classes;
    for (auto &[Reg, Mask] : SlotsByReg) {
      unsigned Slot = *Slots.findLeader(llvm::countr_zero(Mask));
      Mask = Slot;
      Classes.insert(Slot);
      ++OriginalBanks[Slot][getVGPREncodingMSBs(VRM.getPhys(Reg), TRI)];
    }

    std::array<unsigned, ModeTy::NumSlots> Banks{};
    auto TryBanks = [&](auto &&TryBanks, unsigned Index) -> void {
      if (!Checks)
        return;
      if (Index == Classes.size()) {
        SmallVector<UnitBank, MaxSetterGroupSize> Assignments;
        for (const auto &[Reg, Slot] : SlotsByReg) {
          unsigned Bank = Banks[Slot];
          if (getVGPREncodingMSBs(VRM.getPhys(Reg), TRI) == Bank)
            continue;
          if (Assignments.size() == MaxSetterGroupSize)
            return;
          Assignments.emplace_back(Movable[Reg.virtRegIndex()], Bank);
        }
        if (Assignments.size() >= 2) {
          --Checks;
          trySetterGroup(Assignments, Best);
        }
        return;
      }

      unsigned Slot = Classes[Index];
      SmallVector<unsigned, NumBanks> Targets;
      for (unsigned Bank : seq(NumBanks))
        if (Allowed[Slot] & (1u << Bank))
          Targets.push_back(Bank);
      llvm::stable_sort(Targets, [&](unsigned A, unsigned B) {
        return OriginalBanks[Slot][A] > OriginalBanks[Slot][B];
      });
      for (unsigned Bank : Targets) {
        Banks[Slot] = Bank;
        TryBanks(TryBanks, Index + 1);
      }
    };
    TryBanks(TryBanks, 0);
  }

  void tryForwardGroup(ArrayRef<SlotDemand> Left, ArrayRef<SlotDemand> Right,
                       ArrayRef<const Unit *> Movable, unsigned &Checks,
                       std::optional<GroupChoice> &Best) {
    // Keep partial forward moves in the search. They can improve the cost in
    // other blocks even when this boundary cannot be eliminated as a whole.
    std::array<unsigned, ModeTy::NumSlots> Incoming{};
    for (const SlotDemand &Demand : Left)
      Incoming[Demand.Slot] = Demand.Bank;
    SmallMapVector<const Unit *, unsigned, MaxSetterGroupSize> Targets;
    for (const SlotDemand &Demand : Right) {
      unsigned Bank = Incoming[Demand.Slot];
      if (Demand.Bank == Bank)
        continue;
      const Unit *U = Demand.Reg ? Movable[Demand.Reg.virtRegIndex()] : nullptr;
      if (!U)
        return;
      auto [It, Inserted] = Targets.try_emplace(U, Bank);
      if (It->second != Bank || Targets.size() > MaxSetterGroupSize)
        return;
    }
    if (Targets.size() >= 2 && Checks) {
      --Checks;
      SmallVector<UnitBank, MaxSetterGroupSize> Assignments(from_range,
                                                            Targets);
      trySetterGroup(Assignments, Best);
    }
  }

  void commitSetterGroup(const GroupChoice &Best,
                         ArrayRef<const Unit *> Movable) {
    SmallSetVector<const MachineBasicBlock *, 8> Affected;
    for (const auto &[Reg, Phys] : Best.Assignments) {
      const Unit &U = *Movable[Reg.virtRegIndex()];
      Affected.insert_range(U.Blocks);
      Matrix.unassign(*U.Range);
    }
    for (const auto &[Reg, Phys] : Best.Assignments)
      Matrix.assign(*Movable[Reg.virtRegIndex()]->Range, Phys);
    updateBlockScores(Affected.getArrayRef());
    LLVM_DEBUG(dbgs() << "Recolored a group of " << Best.Assignments.size()
                      << " intervals (" << Best.Gain << ")\n");
  }

  void improveSetterGroups() {
    SmallVector<const Unit *, 0> Movable(MRI.getNumVirtRegs());
    for (const Unit &U : Units)
      Movable[U.Range->reg().virtRegIndex()] = &U;

    SmallVector<const MachineBasicBlock *, 8> Blocks;
    for (const MachineBasicBlock &MBB : MF)
      if (BlockCosts[MBB.getNumber()])
        Blocks.push_back(&MBB);
    llvm::stable_sort(Blocks, [&](const auto *A, const auto *B) {
      return Weights[A->getNumber()] > Weights[B->getNumber()];
    });

    // Leave room for partial moves even when early mode merges have many
    // possible target banks.
    unsigned ForwardChecks = MaxSetterGroupChecks;
    unsigned MergeChecks = MaxModeMergeChecks;
    auto HasChecks = [&] { return ForwardChecks || MergeChecks; };
    auto ImproveBlock = [&](const MachineBasicBlock &MBB) {
      SmallVector<ModeSegment, 8> Segments;
      score(MBB, {}, &Segments);
      auto TryBoundary = [&](unsigned I, std::optional<GroupChoice> &Best) {
        const ModeSegment &Right = Segments[I];
        if (!Right.MergeWithPrevious)
          return;
        ArrayRef<SlotDemand> Left = Segments[I - 1].Demands;
        ArrayRef<SlotDemand> Demands = Right.Demands;
        if (ForwardChecks)
          tryForwardGroup(Left, Demands, Movable, ForwardChecks, Best);
        if (MergeChecks)
          tryModeMerge(Left, Demands, Movable, MergeChecks, Best);
        // A fixed suffix can use a later setter. The full affected blocks
        // will still be scored with these instructions present.
        if (MergeChecks && Right.LastVirtualDemandEnd &&
            Right.LastVirtualDemandEnd < Demands.size())
          tryModeMerge(Left, Demands.take_front(Right.LastVirtualDemandEnd),
                       Movable, MergeChecks, Best);
      };
      for (unsigned I = 1; I < Segments.size() && HasChecks(); ++I) {
        std::optional<GroupChoice> Best;
        TryBoundary(I, Best);
        if (!Best)
          continue;
        if (HasChecks() && I + 1 < Segments.size())
          TryBoundary(I + 1, Best);
        commitSetterGroup(*Best, Movable);
        return true;
      }
      return false;
    };
    for (const MachineBasicBlock *MBB : Blocks)
      while (HasChecks() && BlockCosts[MBB->getNumber()] && ImproveBlock(*MBB))
        ;
    LLVM_DEBUG(dbgs() << "VGPR setter group attempts: "
                      << MaxSetterGroupChecks - ForwardChecks << " forward, "
                      << MaxModeMergeChecks - MergeChecks << " mode merges\n");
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
    bool HasVGPRSpill = false;
    for (unsigned I : seq(MRI.getNumVirtRegs())) {
      Register Reg = Register::index2VirtReg(I);
      if (VRM.getStackSlot(Reg) == VirtRegMap::NO_STACK_SLOT)
        continue;
      const TargetRegisterClass *RC = MRI.getRegClass(Reg);
      if (TRI.isSGPRClass(RC))
        continue;
      if (!TRI.isVGPRClass(RC))
        return false;
      HasVGPRSpill = true;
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
        if (!HasVGPRSpill && SIInstrInfo::isSpill(MI)) {
          const MachineOperand *Data =
              TII.getNamedOperand(MI, AMDGPU::OpName::vdata);
          HasVGPRSpill = Data && Data->isReg() && Data->getReg() &&
                         TRI.isVGPR(MRI, Data->getReg());
        }
      }

    BitVector SpillBlocks;
    SmallVector<BlockRange, 8> SpillRanges;
    DenseMap<const MachineInstr *, ModeTy> SpillModes;
    if (HasVGPRSpill) {
      bool CanModelSpills = hasEncodableScratchFrame();
      // Only model spills whose scratch VGPR operands are known before PEI.
      // Other frame-index accesses can scavenge registers and require keeping
      // their blocks and live ranges outside the search.
      SpillBlocks.resize(MF.getNumBlockIDs());
      for (const MachineBasicBlock &MBB : MF) {
        if (!llvm::any_of(MBB.instrs(), [&](const MachineInstr &MI) {
              if (SIInstrInfo::isSpill(MI)) {
                if (CanModelSpills)
                  if (auto Mode = getDirectSpillMode(MI)) {
                    SpillModes.try_emplace(&MI, *Mode);
                    return false;
                  }
                return true;
              }
              return !MI.isMetaInstruction() &&
                     llvm::any_of(MI.operands(), [](const MachineOperand &MO) {
                       return MO.isFI();
                     });
            }))
          continue;
        SpillBlocks.set(MBB.getNumber());
        SpillRanges.emplace_back(LIS.getMBBStartIdx(&MBB),
                                 LIS.getMBBEndIdx(&MBB));
      }
      if (SpillRanges.empty() && SpillModes.empty())
        return false;
      llvm::sort(SpillRanges);
    }
    collectUnits(SpillBlocks, SpillRanges);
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
      if (HasVGPRSpill && SpillBlocks.test(MBB.getNumber()))
        continue;
      auto &Instructions = BlockInstructions[MBB.getNumber()];
      for (const MachineInstr &MI : MBB.instrs()) {
        if (MI.isMetaInstruction())
          continue;
        if (HasVGPRSpill && SIInstrInfo::isSpill(MI)) {
          auto It = SpillModes.find(&MI);
          assert(It != SpillModes.end() && "Unmodeled spill in a scored block");
          Instructions.push_back({&MI, nullptr, nullptr, {}, It->second, {}});
          continue;
        }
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
        for (const MachineOperand &MO : MI.operands())
          if (MO.isReg() && MO.getReg().isVirtual())
            Instr.Operands.push_back({MO.getReg(), {}});
      }
    }

    BlockCosts.resize(MF.getNumBlockIDs());
    refreshBlockCosts();
    DynamicAPInt OriginalCost = scoreFunction();
    if (OriginalCost == 0)
      return improveVALU();

    const auto &CLOpts = ST.getCLOpts();
    const SmallVector<unsigned, 0> OriginalBlockCosts = BlockCosts;

    // Compare the allocation already made by Greedy with an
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
    improveSetterGroups();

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
