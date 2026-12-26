//===- GridStrideDotTest.cpp - Dynamic SIMD cube pipeline pricing --------===//

#include "AscendModel/RouteModel/StageCostModels.h"
#include "llvm/Support/Error.h"
#include <gtest/gtest.h>

namespace mlir::ascend {
namespace {

constexpr double legacyStartup = 2490.331721515966;
constexpr double dotBody = 92.06666666666663;

HardwareProfile gridProfile() {
  HardwareProfile hw;
  hw.target = "Ascend950PR/dav-c310";
  hw.profileVersion = "grid-dot-test";
  hw.hasAicParentPressure = true;
  for (auto *mode : {&hw.simd, &hw.simt}) {
    mode->setupCycles = 36.376276;
    mode->loadBytesPerCycle = 167.557775299;
    mode->storeBytesPerCycle = 213.125675219;
    mode->loadOperationSetupCycles = 105.309240226;
    mode->storeOperationSetupCycles = 90.954331652;
    mode->loadWarpInstructionsPerCycle = 1;
    mode->storeWarpInstructionsPerCycle = 1;
    mode->predicateOperationsPerCycle = 1;
    mode->reductionLaneStepsPerCycle = 1;
    mode->shuffleLanesPerCycle = 32;
    mode->prefixScanStepLatencyCycles = 1;
    mode->dotSetupCycles = 8;
    mode->dotFlopsPerCycle = 64;
    mode->issueOperationsPerCycle = 4;
    mode->spillTransactionsPerCycle = 1;
    mode->indirectLoadTransactionsPerCycle = 1;
    mode->indirectStoreTransactionsPerCycle = 1;
  }
  hw.simd.gridStrideDotCyclesByFlops[8192] = dotBody;
  hw.simd.vectorWidthBits = 2048;
  hw.simd.vectorWidth = hw.simd.issueWidth = 64;
  hw.simt.issueWidth = 32;
  hw.simd.gridStrideDotStartupCyclesByFlops[8192] = legacyStartup;
  hw.baseSimtWarpCount = 4;
  hw.simt.loadWarpInstructionsPerCycle = 8 / 121.601235955;
  hw.simt.storeWarpInstructionsPerCycle = 8 / 30.316874435;
  hw.simt.gridStrideDotCyclesByFactorAndFlops[1][8192] = 532.762073797;
  hw.simt.gridStrideDotStartupCyclesByFactorAndFlops[1][8192] = 1;
  return hw;
}

LogicalStage gridShell(int64_t trips, int64_t k = 16) {
  LogicalStage s;
  s.id = "shell";
  s.simdLegal = true;
  s.costModelKind = StageCostModelKind::TinyCubeRoofline;
  s.scheduleKind = StageScheduleKind::IndependentPipelined;
  s.iterationCount = trips;
  s.features.hasLoop = true;
  s.features.hasDot = true;
  s.features.hasContiguousMemory = true;
  s.features.insideAutoBlockifyV1Loop = true;
  s.features.isGridStrideLoopShell = true;
  auto &w = s.workload;
  w.loadOperations = w.storeOperations = w.dotOperations = 1;
  w.loadWarpInstructions = w.storeWarpInstructions = 8;
  w.loadBytes = 32 * k;
  w.storeBytes = 1024;
  w.dotFlops = 512 * k;
  w.dotFlopCounts[512 * k] = 1;
  w.dotShapeCounts[{16, 16, k, 1, "f16", "f16", "f32", "ieee"}] = 1;
  return s;
}

TEST(GridStrideDot, DirectShellBeatsSimtAtEveryMeasuredTripCount) {
  struct Sample {
    int64_t trips;
    double expected, measured, simt;
  };
  // SYS_CNT cycles. Hold the launch and non-shell stages at their Auto F1
  // values and solve the two shell candidates on their respective cores.
  constexpr Sample samples[] = {{1, 2301, 2430, 3205},
                                {2, 2453, 2496, 3890},
                                {4, 2821, 2744, 5259},
                                {6, 3189, 3020, 6629},
                                {8, 3558, 3240, 7998}};
  const auto hw = gridProfile();
  for (auto [trips, expected, measured, simt] : samples) {
    SCOPED_TRACE(trips);
    StagePartition partition;
    partition.stages.push_back(gridShell(trips));
    partition.stages.front().simtLegal = true;
    partition.stages.front().legalSimtFactors = {1};
    auto table = StageCostEvaluator().evaluate(partition, hw, false);
    if (!table)
      FAIL() << llvm::toString(table.takeError());
    const auto &r = table->stages.front().implementations.front().resources;
    EXPECT_DOUBLE_EQ(r.gridStrideStartup, 0);
    EXPECT_DOUBLE_EQ(r.dot, dotBody);
    EXPECT_NEAR(r.load, 105.309240226 / trips + 512 / 167.557775299, 1e-6);
    EXPECT_NEAR(r.store, 90.954331652 / trips + 1024 / 213.125675219, 1e-6);
    table->logicalProgramCountHint = 56;
    table->physicalCoreCountHint = 56;
    table->physicalAiCoreCountHint = 28;
    auto routes = solveStageRoutes(*table, hw.scopeHandoff);
    if (!routes)
      FAIL() << llvm::toString(routes.takeError());
    ASSERT_TRUE(routes->allSimd.legal);
    ASSERT_TRUE(routes->allSimt.legal);
    const double elapsed = 1821.144 + 36.376276 + 10.307312501 +
                           216.729805326 + routes->allSimd.totalCycles;
    EXPECT_NEAR(elapsed, expected, 0.51);
    EXPECT_NEAR(elapsed, measured, 0.1 * measured);
    const double simtElapsed =
        2190.739436197 + 328.793590158 + routes->allSimt.totalCycles;
    EXPECT_NEAR(simtElapsed, simt, 0.51);
    EXPECT_LT(elapsed, simtElapsed);
  }
}

TEST(GridStrideDot, OtherPipelinesKeepOriginalSetupAndCompletion) {
  auto check = [](LogicalStage shell, bool pressure, bool gather,
                  double startup) {
    auto hw = gridProfile();
    hw.hasAicParentPressure = pressure;
    StagePartition partition;
    if (gather) {
      LogicalStage input;
      input.id = "indirect";
      input.simdLegal = true;
      input.features.hasIndirectMemory = true;
      partition.stages.push_back(input);
    }
    partition.stages.push_back(shell);
    auto table = StageCostEvaluator().evaluate(partition, hw, false);
    if (!table)
      FAIL() << llvm::toString(table.takeError());
    const auto &r = table->stages.back().implementations.front().resources;
    EXPECT_DOUBLE_EQ(r.gridStrideStartup, startup);
    EXPECT_NEAR(r.load, 105.309240226 + shell.workload.loadBytes / 167.557775299,
                1e-6);
    EXPECT_NEAR(r.store, 95.759008512, 1e-6);
  };
  check(gridShell(4), false, false, legacyStartup);
  check(gridShell(4), true, true, legacyStartup);
  check(gridShell(4, 32), true, false, legacyStartup);
  auto shell = gridShell(4);
  shell.features.hasLoopCarriedDataDependency = true;
  check(shell, true, false, legacyStartup);
  shell = gridShell(4);
  shell.features.isGridStrideLoopShell = false;
  check(shell, true, false, 0);
  shell = gridShell(4);
  shell.features.hasDot = false;
  shell.costModelKind = StageCostModelKind::IndependentPipelinedLoop;
  shell.workload.dotOperations = shell.workload.dotFlops = 0;
  shell.workload.dotFlopCounts.clear();
  shell.workload.dotShapeCounts.clear();
  check(shell, true, false, 0);
}

} // namespace
} // namespace mlir::ascend
