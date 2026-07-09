//===-- AMDGPURewriteMFMAForm.cpp - Standalone MFMA form rewrite pass ----===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Standalone MachineFunctionPass extracted from RewriteMFMAFormStage in
// GCNSchedStrategy.  Rewrites MFMA instructions from VGPR dst/src2 form to
// AGPR dst/src2 form when the cost model shows a net reduction in spill cost.
//
// Key differences from the in-scheduler stage:
//  - Pressure is computed per-MBB (GCNUpwardRPTracker) instead of per
//    scheduler-region (GCNScheduleDAGMILive::getRealRegPressure).
//  - No dependency on GCNScheduleDAGMILive or GCNSchedStrategy internals.
//  - Runs as a normal MachineFunctionPass after machine-scheduler.
//
//===----------------------------------------------------------------------===//

#include "AMDGPURewriteMFMAForm.h"
#include "AMDGPU.h"
#include "GCNRegPressure.h"
#include "GCNSubtarget.h"
#include "SIInstrInfo.h"
#include "SIRegisterInfo.h"
#include "SIMachineFunctionInfo.h"
#include "llvm/CodeGen/LiveIntervals.h"
#include "llvm/CodeGen/MachineBlockFrequencyInfo.h"
#include "llvm/CodeGen/MachineFunctionPass.h"
#include "llvm/CodeGen/MachineRegisterInfo.h"
#include "llvm/InitializePasses.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/raw_ostream.h"

using namespace llvm;

#define DEBUG_TYPE "amdgpu-rewrite-mfma-form"

static cl::opt<bool> EnableRewriteMFMAForm(
    "amdgpu-rewrite-mfma-form",
    cl::desc("Enable standalone MFMA VGPR->AGPR rewrite pass"),
    cl::init(false), cl::Hidden);

// An MBB whose ArchVGPR pressure exceeds the addressable limit by less than
// this percentage is treated as "the register allocator can absorb it" and is
// not considered to have excess pressure.  Guards against rewriting for spills
// that only exist in the peak-pressure estimate but never materialize after RA
// (e.g. pressure just grazing the limit).
static cl::opt<unsigned> RewriteMFMAFormMinExcessPercent(
    "amdgpu-rewrite-mfma-form-standalone-min-excess-percent", cl::Hidden,
    cl::init(10),
    cl::desc("Min ArchVGPR over-limit percentage for an MBB to be treated as "
             "having excess pressure in the standalone MFMA-form rewrite"));

//===----------------------------------------------------------------------===//
// Implementation class
//===----------------------------------------------------------------------===//

namespace {

class RewriteMFMAFormImpl {
  LiveIntervals &LIS;
  MachineBlockFrequencyInfo &MBFI;
  MachineRegisterInfo &MRI;
  MachineFunction &MF;
  const SIInstrInfo &TII;
  const SIRegisterInfo &SRI;
  const GCNSubtarget &ST;
  SIMachineFunctionInfo &MFI;

  // Per-MBB max ArchVGPR pressure (replaces DAG.Pressure[Region]).
  SmallVector<GCNRegPressure, 8> MBBPressure;
  BitVector MBBsWithExcessArchVGPR;

  // ---- Pressure helpers -----------------------------------------------

  /// Compute max register pressure for a single MBB using upward RP tracker.
  GCNRegPressure computeMBBMaxPressure(MachineBasicBlock &MBB) {
    GCNUpwardRPTracker Tracker(LIS);
    Tracker.reset(MBB, /*End=*/true);
    GCNRegPressure MaxRP;
    for (MachineInstr &MI : reverse(MBB)) {
      if (MI.isDebugInstr())
        continue;
      Tracker.recede(MI);
      const GCNRegPressure &CurRP = Tracker.getPressure();
      if (CurRP.getArchVGPRNum() > MaxRP.getArchVGPRNum())
        MaxRP = CurRP;
    }
    return MaxRP;
  }

  // ---- Reaching def/use (identical logic to RewriteMFMAFormStage) ------

  void findReachingDefs(MachineOperand &UseMO,
                        SmallVectorImpl<SlotIndex> &DefIdxs) {
    MachineInstr *UseMI = UseMO.getParent();
    if (!LIS.hasInterval(UseMO.getReg()))
      return;
    LiveInterval &UseLI = LIS.getInterval(UseMO.getReg());
    VNInfo *VNI = UseLI.getVNInfoAt(LIS.getInstructionIndex(*UseMI));
    if (!VNI)
      return;

    LLVM_DEBUG(dbgs() << "[RewriteMFMAForm] findReachingDefs: reg="
                      << printReg(UseMO.getReg(), MRI.getTargetRegisterInfo())
                      << "\n");

    if (!VNI->isPHIDef()) {
      LLVM_DEBUG(dbgs() << "  -> single non-PHI def at " << VNI->def << "\n");
      DefIdxs.push_back(VNI->def);
      return;
    }

    LLVM_DEBUG(dbgs() << "  -> PHI def, traversing CFG backward\n");
    SmallPtrSet<MachineBasicBlock *, 8> Visited = {UseMI->getParent()};
    SmallVector<MachineBasicBlock *, 8> Worklist;
    for (MachineBasicBlock *P : UseMI->getParent()->predecessors())
      if (Visited.insert(P).second)
        Worklist.push_back(P);

    while (!Worklist.empty()) {
      MachineBasicBlock *CurrMBB = Worklist.pop_back_val();
      SlotIndex End = LIS.getMBBEndIdx(CurrMBB);
      VNInfo *V = UseLI.getVNInfoAt(End.getPrevSlot());
      if (!V)
        continue;
      MachineBasicBlock *DefMBB = LIS.getMBBFromIndex(V->def);
      if (!V->isPHIDef()) {
        LLVM_DEBUG(dbgs() << "  -> reaching def at " << V->def
                          << " in BB#" << CurrMBB->getNumber() << "\n");
        DefIdxs.push_back(V->def);
        continue;
      }
      for (MachineBasicBlock *P : DefMBB->predecessors())
        if (Visited.insert(P).second)
          Worklist.push_back(P);
    }
    LLVM_DEBUG(dbgs() << "  -> total reaching defs: " << DefIdxs.size()
                      << "\n");
  }

  void findReachingUses(MachineInstr *DefMI,
                        SmallVectorImpl<MachineOperand *> &ReachingUses) {
    SlotIndex DefIdx = LIS.getInstructionIndex(*DefMI);
    for (MachineOperand &UseMO :
         MRI.use_nodbg_operands(DefMI->getOperand(0).getReg())) {
      SmallVector<SlotIndex, 8> RDIdxs;
      findReachingDefs(UseMO, RDIdxs);
      if (any_of(RDIdxs, [DefIdx](SlotIndex I) {
            return SlotIndex::isSameInstr(I, DefIdx);
          }))
        ReachingUses.push_back(&UseMO);
    }
  }

  bool isRewriteCandidate(MachineInstr *MI) const {
    if (!TII.isMAI(*MI))
      return false;
    return AMDGPU::getMFMASrcCVDstAGPROp(MI->getOpcode()) != -1;
  }

  // ---- collectCandidates -----------------------------------------------

  void collectCandidates(
      std::vector<std::pair<MachineInstr *, unsigned>> &Cands) {
    for (MachineBasicBlock &MBB : MF) {
      for (MachineInstr &MI : MBB) {
        if (!isRewriteCandidate(&MI))
          continue;
        LLVM_DEBUG(dbgs() << "[RewriteMFMAForm] candidate MFMA: ";
                   MI.print(dbgs(), /*IsStandalone=*/true));
        Cands.push_back({&MI, MI.getOpcode()});
      }
    }
  }

  // Speculatively reclassify one candidate's registers to AGPR so that
  // computeMBBMaxPressure() reflects the effect of this single rewrite.
  void speculativelyApplyOne(MachineInstr *MI) {
    int ReplacementOp = AMDGPU::getMFMASrcCVDstAGPROp(MI->getOpcode());
    MI->setDesc(TII.get(ReplacementOp));
    MachineOperand &Dst = MI->getOperand(0);
    MRI.setRegClass(Dst.getReg(),
                    SRI.getEquivalentAGPRClass(MRI.getRegClass(Dst.getReg())));
    MachineOperand *Src2 = TII.getNamedOperand(*MI, AMDGPU::OpName::src2);
    if (Src2 && Src2->isReg())
      MRI.setRegClass(
          Src2->getReg(),
          SRI.getEquivalentAGPRClass(MRI.getRegClass(Src2->getReg())));
  }

  void undoSpeculativeRewrite(MachineInstr *MI, unsigned OriginalOpcode) {
    MI->setDesc(TII.get(OriginalOpcode));
    const TargetRegisterClass *ADefRC =
        MRI.getRegClass(MI->getOperand(0).getReg());
    MRI.setRegClass(MI->getOperand(0).getReg(),
                    SRI.getEquivalentVGPRClass(ADefRC));
    MachineOperand *Src2 = TII.getNamedOperand(*MI, AMDGPU::OpName::src2);
    if (!Src2 || !Src2->isReg())
      return;
    const TargetRegisterClass *AUseRC = MRI.getRegClass(Src2->getReg());
    MRI.setRegClass(Src2->getReg(), SRI.getEquivalentVGPRClass(AUseRC));
  }

  // ---- rewrite ---------------------------------------------------------

  bool rewrite(
      const std::vector<std::pair<MachineInstr *, unsigned>> &RewriteCands) {
    DenseSet<Register> RewriteRegs;
    DenseMap<Register, Register> RedefMap;
    DenseMap<Register, DenseSet<MachineOperand *>> ReplaceMap;
    DenseMap<Register, SmallPtrSet<MachineInstr *, 8>> ReachingDefCopyMap;
    DenseMap<unsigned, DenseMap<Register, SmallPtrSet<MachineOperand *, 8>>>
        ReachingUseTracker;

    for (auto &[MI, OriginalOpcode] : RewriteCands) {
      int ReplacementOp = AMDGPU::getMFMASrcCVDstAGPROp(MI->getOpcode());
      if (ReplacementOp == -1)
        continue;
      MI->setDesc(TII.get(ReplacementOp));

      // Case 1: copies for reaching defs of src2.
      MachineOperand *Src2 = TII.getNamedOperand(*MI, AMDGPU::OpName::src2);
      if (Src2 && Src2->isReg()) {
        Register Src2Reg = Src2->getReg();
        if (!Src2Reg.isVirtual())
          return false;

        Register MappedReg = Src2Reg;
        SmallVector<SlotIndex, 8> Src2RDIdxs;
        findReachingDefs(*Src2, Src2RDIdxs);
        SmallSetVector<MachineInstr *, 8> Src2DefsReplace;
        for (SlotIndex I : Src2RDIdxs) {
          MachineInstr *RD = LIS.getInstructionFromIndex(I);
          if (!TII.isMAI(*RD))
            Src2DefsReplace.insert(RD);
        }

        if (!Src2DefsReplace.empty()) {
          auto RI = RedefMap.find(Src2Reg);
          if (RI != RedefMap.end()) {
            MappedReg = RI->second;
          } else {
            const TargetRegisterClass *Src2RC = MRI.getRegClass(Src2Reg);
            const TargetRegisterClass *VGPRRC =
                SRI.getEquivalentVGPRClass(Src2RC);
            MappedReg = MRI.createVirtualRegister(VGPRRC);
            RedefMap[Src2Reg] = MappedReg;
          }
          for (MachineInstr *RD : Src2DefsReplace) {
            if (ReachingDefCopyMap[Src2Reg].insert(RD).second) {
              MachineInstrBuilder VGPRCopy =
                  BuildMI(*RD->getParent(), std::next(RD->getIterator()),
                          RD->getDebugLoc(), TII.get(TargetOpcode::COPY))
                      .addDef(MappedReg, {}, 0)
                      .addUse(Src2Reg, {}, 0);
              LIS.InsertMachineInstrInMaps(*VGPRCopy);
            }
          }
        }
        RewriteRegs.insert(Src2Reg);
        ReplaceMap[Src2Reg].insert(Src2);
      }

      // Case 2 & 3: copies for reaching uses of dst and their reaching defs.
      MachineOperand *Dst = &MI->getOperand(0);
      Register DstReg = Dst->getReg();
      if (!DstReg.isVirtual())
        return false;

      Register MappedDstReg = DstReg;
      SmallVector<MachineOperand *, 8> DstRUses;
      SmallVector<MachineOperand *, 8> DstRUCopies;
      SmallVector<MachineInstr *, 8> DstUseDefsReplace;

      findReachingUses(MI, DstRUses);

      for (MachineOperand *RUOp : DstRUses) {
        if (TII.isMAI(*RUOp->getParent()))
          continue;
        if (!is_contained(DstRUCopies, RUOp))
          DstRUCopies.push_back(RUOp);

        SmallVector<SlotIndex, 8> UseRDIdxs;
        findReachingDefs(*RUOp, UseRDIdxs);
        for (SlotIndex I : UseRDIdxs) {
          MachineInstr *RD = LIS.getInstructionFromIndex(I);
          if (!TII.isMAI(*RD) && !is_contained(DstUseDefsReplace, RD))
            DstUseDefsReplace.push_back(RD);
        }
      }

      if (!DstUseDefsReplace.empty()) {
        auto RI = RedefMap.find(DstReg);
        if (RI != RedefMap.end()) {
          MappedDstReg = RI->second;
        } else {
          const TargetRegisterClass *DstRC = MRI.getRegClass(DstReg);
          const TargetRegisterClass *VGPRRC = SRI.getEquivalentVGPRClass(DstRC);
          MappedDstReg = MRI.createVirtualRegister(VGPRRC);
          RedefMap[DstReg] = MappedDstReg;
        }
        for (MachineInstr *RD : DstUseDefsReplace) {
          if (ReachingDefCopyMap[DstReg].insert(RD).second) {
            MachineInstrBuilder VGPRCopy =
                BuildMI(*RD->getParent(), std::next(RD->getIterator()),
                        RD->getDebugLoc(), TII.get(TargetOpcode::COPY))
                    .addDef(MappedDstReg, {}, 0)
                    .addUse(DstReg, {}, 0);
            LIS.InsertMachineInstrInMaps(*VGPRCopy);
          }
        }
      }

      DenseSet<MachineOperand *> &DstRegSet = ReplaceMap[DstReg];
      // Collect same-block uses; defer cross-block uses as before.
      SmallVector<MachineOperand *, 4> SameBlockUses;
      for (MachineOperand *RUOp : DstRUCopies) {
        MachineBasicBlock *RUBlock = RUOp->getParent()->getParent();
        if (RUBlock != MI->getParent()) {
          ReachingUseTracker[RUBlock->getNumber()][DstReg].insert(RUOp);
          continue;
        }
        SameBlockUses.push_back(RUOp);
      }
      // One COPY for all same-block uses, placed before the earliest use to
      // minimise the live range of the bridging VGPR.
      if (!SameBlockUses.empty()) {
        MachineOperand *Earliest = SameBlockUses[0];
        SlotIndex EarliestPt =
            LIS.getInstructionIndex(*Earliest->getParent());
        for (MachineOperand *RUOp : SameBlockUses) {
          SlotIndex Pt = LIS.getInstructionIndex(*RUOp->getParent());
          if (SlotIndex::isEarlierInstr(Pt, EarliestPt)) {
            EarliestPt = Pt;
            Earliest = RUOp;
          }
        }
        const TargetRegisterClass *DstRC = MRI.getRegClass(DstReg);
        const TargetRegisterClass *VGPRRC = SRI.getEquivalentVGPRClass(DstRC);
        Register SameBlockNewUseReg = MRI.createVirtualRegister(VGPRRC);
        MachineInstr *UseInst = Earliest->getParent();
        MachineInstrBuilder VGPRCopy =
            BuildMI(*UseInst->getParent(), UseInst->getIterator(),
                    UseInst->getDebugLoc(), TII.get(TargetOpcode::COPY))
                .addDef(SameBlockNewUseReg, {}, 0)
                .addUse(DstReg, {}, 0);
        LIS.InsertMachineInstrInMaps(*VGPRCopy);
        for (MachineOperand *RUOp : SameBlockUses)
          RUOp->setReg(SameBlockNewUseReg);
        DstRegSet.insert(&VGPRCopy->getOperand(1));
      }

      RewriteRegs.insert(DstReg);
      DstRegSet.insert(Dst);
    }

    // Handle cross-block dst uses: insert one copy per block before earliest use.
    for (auto &[BBNum, RegUseMap] : ReachingUseTracker) {
      for (auto &[Reg, UseOps] : RegUseMap) {
        MachineOperand *OpBegin = *UseOps.begin();
        SlotIndex InstPt = LIS.getInstructionIndex(*OpBegin->getParent());
        for (MachineOperand *U : UseOps) {
          SlotIndex NewPt = LIS.getInstructionIndex(*U->getParent());
          if (SlotIndex::isEarlierInstr(NewPt, InstPt))
            InstPt = NewPt;
        }
        const TargetRegisterClass *DstRC = MRI.getRegClass(Reg);
        const TargetRegisterClass *VGPRRC = SRI.getEquivalentVGPRClass(DstRC);
        Register NewUseReg = MRI.createVirtualRegister(VGPRRC);
        MachineInstr *UseInst = LIS.getInstructionFromIndex(InstPt);
        MachineInstrBuilder VGPRCopy =
            BuildMI(*UseInst->getParent(), UseInst->getIterator(),
                    UseInst->getDebugLoc(), TII.get(TargetOpcode::COPY))
                .addDef(NewUseReg, {}, 0)
                .addUse(Reg, {}, 0);
        LIS.InsertMachineInstrInMaps(*VGPRCopy);
        for (MachineOperand *U : UseOps)
          U->setReg(NewUseReg);
        ReplaceMap[Reg].insert(&VGPRCopy->getOperand(1));
      }
    }

    // Bulk register replacement.
    for (auto &[OldReg, NewReg] : RedefMap)
      for (MachineOperand *Op : ReplaceMap[OldReg])
        Op->setReg(NewReg);

    // Reclassify MFMA registers to AGPR.
    for (Register Reg : RewriteRegs) {
      Register RegToRewrite = Reg;
      auto RI = RedefMap.find(Reg);
      if (RI != RedefMap.end())
        RegToRewrite = RI->second;
      const TargetRegisterClass *CurrRC = MRI.getRegClass(RegToRewrite);
      const TargetRegisterClass *AGPRRC = SRI.getEquivalentAGPRClass(CurrRC);
      MRI.setRegClass(RegToRewrite, AGPRRC);
    }

    // Reanalyze LiveIntervals after all modifications.
    LIS.reanalyze(MF);
    return true;
  }

public:
  RewriteMFMAFormImpl(LiveIntervals &LIS, MachineBlockFrequencyInfo &MBFI,
                      MachineFunction &MF, const GCNSubtarget &ST)
      : LIS(LIS), MBFI(MBFI), MRI(MF.getRegInfo()), MF(MF),
        TII(*ST.getInstrInfo()),
        SRI(*static_cast<const SIRegisterInfo *>(ST.getRegisterInfo())),
        ST(ST), MFI(*MF.getInfo<SIMachineFunctionInfo>()) {}

  bool run() {
    if (!ST.hasGFX90AInsts() || MFI.getMinWavesPerEU() > 1) {
      LLVM_DEBUG(dbgs() << "[RewriteMFMAForm] skipped: hasGFX90AInsts="
                        << ST.hasGFX90AInsts()
                        << " MinWavesPerEU=" << MFI.getMinWavesPerEU() << "\n");
      return false;
    }

    unsigned NumMBBs = MF.getNumBlockIDs();
    MBBPressure.resize(NumMBBs);
    MBBsWithExcessArchVGPR.resize(NumMBBs);
    MBBsWithExcessArchVGPR.reset();

    unsigned Limit = ST.getAddressableNumArchVGPRs();
    // The register allocator can usually absorb a small ArchVGPR overshoot
    // without real spills.  Treat an overshoot of up to
    // RewriteMFMAFormMinExcessPercent of the limit as absorbable margin, and
    // only mark a block as having excess pressure when it exceeds limit+margin.
    unsigned Margin = Limit * RewriteMFMAFormMinExcessPercent / 100;
    for (MachineBasicBlock &MBB : MF) {
      MBBPressure[MBB.getNumber()] = computeMBBMaxPressure(MBB);
      unsigned ArchVGPR = MBBPressure[MBB.getNumber()].getArchVGPRNum();
      if (ArchVGPR > Limit + Margin) {
        MBBsWithExcessArchVGPR[MBB.getNumber()] = true;
        LLVM_DEBUG(dbgs() << "[RewriteMFMAForm]   BB#" << MBB.getNumber()
                          << ": ArchVGPR=" << ArchVGPR << " > limit+margin="
                          << (Limit + Margin) << " -> excess\n");
      } else if (ArchVGPR > Limit) {
        LLVM_DEBUG(dbgs() << "[RewriteMFMAForm]   BB#" << MBB.getNumber()
                          << ": ArchVGPR=" << ArchVGPR << " > limit=" << Limit
                          << " but within margin (" << Margin << ") -> skip\n");
      }
    }

    if (MBBsWithExcessArchVGPR.none()) {
      LLVM_DEBUG(dbgs() << "[RewriteMFMAForm] no MBB with excess ArchVGPR, "
                           "skipping\n");
      return false;
    }

    LLVM_DEBUG(dbgs() << "[RewriteMFMAForm] "
                      << MBBsWithExcessArchVGPR.count()
                      << " MBB(s) with excess ArchVGPR, proceeding\n");

    std::vector<std::pair<MachineInstr *, unsigned>> AllCands;
    collectCandidates(AllCands);
    if (AllCands.empty()) {
      LLVM_DEBUG(dbgs() << "[RewriteMFMAForm] no MFMA candidates, skipping\n");
      return false;
    }

    unsigned N = AllCands.size();
    LLVM_DEBUG(dbgs() << "[RewriteMFMAForm] " << N << " candidates\n");

    // ---- Build connected components via Union-Find -------------------------
    //
    // Two candidate MFMAs belong to the same component when they share a
    // virtual register as dst/src2, via either:
    //   Chain edge:      CandA.dst == CandB.src2   (A defines what B consumes)
    //   SharedSrc2 edge: CandA.src2 == CandB.src2  (both consume same reg)
    //
    // rewrite() modifies register classes globally (per-register, not per-VNI),
    // so any MFMA whose dst or src2 overlaps with a committed MFMA's registers
    // must also be committed to avoid leaving a _vgprcd_e64 with an AGPR
    // operand.  Committing whole components atomically guarantees consistency.

    std::vector<unsigned> UF(N);
    std::iota(UF.begin(), UF.end(), 0);

    std::function<unsigned(unsigned)> Find = [&](unsigned X) -> unsigned {
      while (UF[X] != X) { UF[X] = UF[UF[X]]; X = UF[X]; }
      return X;
    };
    auto Unite = [&](unsigned A, unsigned B) {
      A = Find(A); B = Find(B);
      if (A != B) UF[A] = B;
    };

    // DstOwner[Reg] = first candidate index whose dst == Reg.
    // Src2Users[Reg] = all candidate indices whose src2 == Reg.
    DenseMap<Register, unsigned>                 DstOwner;
    DenseMap<Register, SmallVector<unsigned, 4>> Src2Users;

    for (unsigned I = 0; I < N; ++I) {
      MachineInstr *MI = AllCands[I].first;
      Register Dst = MI->getOperand(0).getReg();

      if (MachineOperand *S2 = TII.getNamedOperand(*MI, AMDGPU::OpName::src2)) {
        if (S2->isReg()) {
          Register Src2Reg = S2->getReg();
          // Chain edge: whoever defined Src2Reg is in the same component.
          if (auto It = DstOwner.find(Src2Reg); It != DstOwner.end())
            Unite(I, It->second);
          // SharedSrc2 edge: all prior users of Src2Reg join this component.
          for (unsigned J : Src2Users[Src2Reg])
            Unite(I, J);
          Src2Users[Src2Reg].push_back(I);
        }
      }

      // Chain edge (reverse): if Dst was already used as src2 by others,
      // pull those users into this component.
      for (unsigned J : Src2Users[Dst])
        Unite(I, J);
      // Only record the first definer; subsequent re-defs join via Src2Users.
      DstOwner.try_emplace(Dst, I);
    }

    // Group candidate indices by component root, preserving insertion order.
    DenseMap<unsigned, SmallVector<unsigned, 8>> CompMap;
    for (unsigned I = 0; I < N; ++I)
      CompMap[Find(I)].push_back(I);

    // Sort components by the program-order index of their first member so we
    // process them in a deterministic, forward order.
    SmallVector<unsigned, 16> CompRoots;
    CompRoots.reserve(CompMap.size());
    for (auto &[Root, _] : CompMap)
      CompRoots.push_back(Root);
    llvm::sort(CompRoots, [&](unsigned A, unsigned B) {
      return CompMap[A].front() < CompMap[B].front();
    });

    LLVM_DEBUG(dbgs() << "[RewriteMFMAForm] " << CompRoots.size()
                      << " connected component(s)\n");

    LLVM_DEBUG({
      unsigned CIdx = 0;
      for (unsigned Root : CompRoots) {
        SmallVectorImpl<unsigned> &C = CompMap[Root];
        bool TE = llvm::any_of(C, [&](unsigned I) {
          return MBBsWithExcessArchVGPR[AllCands[I].first->getParent()
                                            ->getNumber()];
        });
        dbgs() << "[RewriteMFMAForm]   COMPONENT #" << CIdx++ << " size="
               << C.size() << " touchesExcess=" << TE << "\n";
        for (unsigned I : C) {
          MachineInstr *MI = AllCands[I].first;
          Register Dst = MI->getOperand(0).getReg();
          MachineOperand *S2 = TII.getNamedOperand(*MI, AMDGPU::OpName::src2);
          dbgs() << "[RewriteMFMAForm]       cand[" << I << "] BB#"
                 << MI->getParent()->getNumber() << " dst="
                 << printReg(Dst, MRI.getTargetRegisterInfo()) << " src2=";
          if (S2 && S2->isReg())
            dbgs() << printReg(S2->getReg(), MRI.getTargetRegisterInfo());
          else
            dbgs() << "(none)";
          dbgs() << "\n";
        }
      }
    });

    // ---- Process components -----------------------------------------------
    //
    // For each component, speculatively apply all its candidates together,
    // then recompute pressure for every excess MBB that contains at least one
    // member.  Commit the component if it touches an excess MBB (we must
    // commit it to keep rewrite() consistent); otherwise skip it entirely.
    // Stop once all excess MBBs have been relieved.

    SmallVector<unsigned, 16> CommittedIndices;
    unsigned NumSkippedComps = 0;

    for (unsigned Root : CompRoots) {
      SmallVectorImpl<unsigned> &Comp = CompMap[Root];

      // Check whether this component touches any MBB that still has excess
      // pressure.  Components that don't touch any excess MBB are skipped;
      // rewrite() consistency is guaranteed because their registers won't
      // conflict with committed components (they form an independent subgraph).
      bool TouchesExcess = llvm::any_of(Comp, [&](unsigned I) {
        return MBBsWithExcessArchVGPR[AllCands[I].first->getParent()->getNumber()];
      });
      if (!TouchesExcess) {
        ++NumSkippedComps;
        continue;
      }

      // Speculatively apply the entire component.
      for (unsigned I : Comp)
        speculativelyApplyOne(AllCands[I].first);

      // Recompute pressure for excess MBBs touched by this component.
      // Track distinct MBBs to avoid redundant recomputation.
      SmallDenseSet<unsigned, 4> CheckedMBBs;
      for (unsigned I : Comp) {
        unsigned MBBIdx = AllCands[I].first->getParent()->getNumber();
        if (!MBBsWithExcessArchVGPR[MBBIdx]) continue;
        if (!CheckedMBBs.insert(MBBIdx).second) continue;

        unsigned Before = MBBPressure[MBBIdx].getArchVGPRNum();
        GCNRegPressure NewRP =
            computeMBBMaxPressure(*MF.getBlockNumbered(MBBIdx));
        unsigned After = NewRP.getArchVGPRNum();
        LLVM_DEBUG(dbgs() << "[RewriteMFMAForm]   comp#"
                          << CommittedIndices.size() + Comp.size()
                          << " BB#" << MBBIdx
                          << " ArchVGPR: " << Before << " -> " << After
                          << " (delta=" << (int)After - (int)Before << ")"
                          << " size=" << Comp.size() << "\n");
        MBBPressure[MBBIdx] = NewRP;
        if (After <= Limit) {
          MBBsWithExcessArchVGPR[MBBIdx] = false;
          LLVM_DEBUG(dbgs() << "[RewriteMFMAForm]   BB#" << MBBIdx
                            << " relieved\n");
        }
      }

      for (unsigned I : Comp)
        CommittedIndices.push_back(I);

      if (MBBsWithExcessArchVGPR.none()) {
        LLVM_DEBUG(dbgs() << "[RewriteMFMAForm] all excess pressure relieved, "
                             "stopping\n");
        break;
      }
    }

    LLVM_DEBUG(dbgs() << "[RewriteMFMAForm] committed "
                      << CommittedIndices.size() << " candidate(s) in "
                      << (CompRoots.size() - NumSkippedComps)
                      << " component(s), skipped " << NumSkippedComps
                      << " component(s)\n");

    // Undo all speculative rewrites (only committed components were applied).
    for (unsigned I : CommittedIndices)
      undoSpeculativeRewrite(AllCands[I].first, AllCands[I].second);

    // Build CommittedCands sorted by program order (CommittedIndices may not
    // be sorted if components were interleaved).
    llvm::sort(CommittedIndices);
    std::vector<std::pair<MachineInstr *, unsigned>> CommittedCands;
    CommittedCands.reserve(CommittedIndices.size());
    for (unsigned I : CommittedIndices)
      CommittedCands.push_back(AllCands[I]);

    LLVM_DEBUG(dbgs() << "[RewriteMFMAForm] rewriting "
                      << CommittedCands.size() << " candidate(s)\n");
    return rewrite(CommittedCands);
  }
};

//===----------------------------------------------------------------------===//
// Legacy MachineFunctionPass wrapper
//===----------------------------------------------------------------------===//

class AMDGPURewriteMFMAFormLegacy : public MachineFunctionPass {
public:
  static char ID;

  AMDGPURewriteMFMAFormLegacy() : MachineFunctionPass(ID) {
    initializeAMDGPURewriteMFMAFormLegacyPass(*PassRegistry::getPassRegistry());
  }

  StringRef getPassName() const override {
    return "AMDGPU Rewrite MFMA Form";
  }

  void getAnalysisUsage(AnalysisUsage &AU) const override {
    AU.addRequired<LiveIntervalsWrapperPass>();
    AU.addUsedIfAvailable<MachineBlockFrequencyInfoWrapperPass>();
    MachineFunctionPass::getAnalysisUsage(AU);
  }

  bool runOnMachineFunction(MachineFunction &MF) override {
    if (!EnableRewriteMFMAForm)
      return false;

    const GCNSubtarget &ST = MF.getSubtarget<GCNSubtarget>();
    LiveIntervals &LIS =
        getAnalysis<LiveIntervalsWrapperPass>().getLIS();
    auto *MBFIWrapper =
        getAnalysisIfAvailable<MachineBlockFrequencyInfoWrapperPass>();
    MachineBlockFrequencyInfo *MBFI =
        MBFIWrapper ? &MBFIWrapper->getMBFI() : nullptr;

    // Build a dummy MBFI if not available.
    MachineBlockFrequencyInfo DummyMBFI;
    if (!MBFI)
      MBFI = &DummyMBFI;

    return RewriteMFMAFormImpl(LIS, *MBFI, MF, ST).run();
  }
};

} // anonymous namespace

char AMDGPURewriteMFMAFormLegacy::ID = 0;

INITIALIZE_PASS_BEGIN(AMDGPURewriteMFMAFormLegacy, "amdgpu-rewrite-mfma-form",
                      "AMDGPU Rewrite MFMA Form", false, false)
INITIALIZE_PASS_DEPENDENCY(LiveIntervalsWrapperPass)
INITIALIZE_PASS_END(AMDGPURewriteMFMAFormLegacy, "amdgpu-rewrite-mfma-form",
                    "AMDGPU Rewrite MFMA Form", false, false)

char &llvm::AMDGPURewriteMFMAFormLegacyID = AMDGPURewriteMFMAFormLegacy::ID;

FunctionPass *llvm::createAMDGPURewriteMFMAFormLegacyPass() {
  return new AMDGPURewriteMFMAFormLegacy();
}

//===----------------------------------------------------------------------===//
// New PM wrapper
//===----------------------------------------------------------------------===//

PreservedAnalyses
AMDGPURewriteMFMAFormPass::run(MachineFunction &MF,
                               MachineFunctionAnalysisManager &MFAM) {
  if (!EnableRewriteMFMAForm)
    return PreservedAnalyses::all();

  const GCNSubtarget &ST = MF.getSubtarget<GCNSubtarget>();
  auto &LIS = MFAM.getResult<LiveIntervalsAnalysis>(MF);
  auto &MBFI = MFAM.getResult<MachineBlockFrequencyAnalysis>(MF);

  bool Changed = RewriteMFMAFormImpl(
      const_cast<LiveIntervals &>(LIS),
      const_cast<MachineBlockFrequencyInfo &>(MBFI), MF, ST)
      .run();

  if (!Changed)
    return PreservedAnalyses::all();

  PreservedAnalyses PA;
  PA.preserve<LiveIntervalsAnalysis>();
  return PA;
}
