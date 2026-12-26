//===- GridStrideDotTest.cpp - Dynamic SIMD cube pipeline pricing --------===//

#include "AscendModel/RouteModel/Models/ContiguousMemoryCostModel.h"
#include "AscendModel/RouteModel/StageCostModels.h"
#include "llvm/Support/Error.h"
#include <gtest/gtest.h>
#include <memory>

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
  auto reduction = gridShell(4);
  reduction.features.hasReduction = true;
  check(reduction, true, false, legacyStartup);
  auto scan = gridShell(4);
  scan.features.hasPrefixScan = true;
  check(scan, true, false, legacyStartup);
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

TEST(GridStrideDot, DirectPipelineUsesStructureAcrossTargetsAndShapes) {
  auto hw = gridProfile();
  hw.target = "test-device";
  hw.simd.gridStrideDotCyclesByFlops = {{16384, 150}};
  hw.simd.gridStrideDotStartupCyclesByFlops = {{16384, 900}};
  auto shell = gridShell(4, 32);
  shell.workload.dotShapeCounts.clear();
  shell.workload.dotShapeCounts[{16, 16, 32, 1, "bf16", "bf16", "f32",
                                 "ieee"}] = 1;
  shell.workload.loadOperations = 2;
  shell.workload.loadBytes = 2048;
  shell.workload.storeBytes = 512;
  StagePartition partition;
  partition.stages.push_back(shell);
  auto table = StageCostEvaluator().evaluate(partition, hw, false);
  if (!table)
    FAIL() << llvm::toString(table.takeError());
  const auto &r = table->stages.front().implementations.front().resources;
  EXPECT_DOUBLE_EQ(r.gridStrideStartup, 0);
  EXPECT_DOUBLE_EQ(r.dot, 150);
  EXPECT_NEAR(r.load, 2 * hw.simd.loadOperationSetupCycles / 4 +
                          2048 / hw.simd.loadBytesPerCycle,
              1e-6);
}

TEST(IndirectLoad, NonpositiveElementExtrapolationRelinquishesTraffic) {
  auto hw = gridProfile();
  hw.simt.indirectLoadSystemCyclesByElements = {{32, 200}, {128, 100}};
  hw.simt.indirectLoadStartupSystemCyclesByWarpInstructions = {{4, 10}};
  for (int64_t elements : {128, 224, 2048}) {
    LogicalStage stage;
    stage.id = "gather";
    stage.costModelKind = StageCostModelKind::IndirectGatherMemory;
    stage.features.hasIndirectMemory = true;
    stage.simdLegal = false;
    stage.simtLegal = true;
    stage.legalSimtFactors = {1};
    auto &w = stage.workload;
    w.loadBytes = w.indirectLoadBytes = 4 * elements;
    w.loadOperations = 1;
    w.loadWarpInstructions = w.indirectLoadTransactions = elements / 32;
    w.indirectLoadCounts[{4 * elements, elements}] = 1;
    StagePartition partition;
    partition.stages.push_back(stage);
    auto table = StageCostEvaluator().evaluate(partition, hw, false);
    if (!table)
      FAIL() << llvm::toString(table.takeError());
    const auto &r = table->stages.front().implementations.front().resources;
    const bool fallback = elements > 128;
    EXPECT_EQ(r.indirectMemoryAnalyticalFallback, fallback);
    EXPECT_DOUBLE_EQ(r.indirectLoadGroup, fallback ? 0 : 100);
    EXPECT_DOUBLE_EQ(r.indirectLoadGroupStartup, fallback ? 0 : 10);
    EXPECT_DOUBLE_EQ(r.load, fallback ? w.loadWarpInstructions /
                                           hw.simt.loadWarpInstructionsPerCycle
                                     : 0);
  }
}

StageCostTable singleStageTable(StageMode mode) {
  StageCostTable table;
  table.logicalProgramCountHint = table.physicalCoreCountHint = 1;
  auto &stage = table.stages.emplace_back();
  stage.id = "body";
  auto &cost = stage.implementations.emplace_back();
  cost.implementation.mode = mode;
  cost.totalCycles = 100;
  return table;
}

TEST(GridStrideDot, CompositionPaysOneStartupAndOneBodyPerSourceTrip) {
  for (int64_t trips : {1, 2, 4}) {
    auto table = singleStageTable(StageMode::SIMT);
    const int64_t factor = trips == 2 ? 2 : 1;
    table.logicalProgramCountHint = factor;
    auto &shell = table.stages.front();
    shell.model = "independent_pipelined_loop";
    shell.features.isGridStrideLoopShell = true;
    shell.iterationCount = trips;
    shell.implementations.front().implementation.superblockFactor = factor;
    auto gather = shell;
    gather.id = "gather";
    gather.model = "partial_continuous_tile_memory";
    gather.features.isGridStrideLoopShell = false;
    gather.features.insideGridStrideLoopBody = true;
    gather.enclosingLoopStages = {shell.id};
    auto dot = gather;
    gather.workload.indirectLoadCounts[{512, 256}] = 1;
    dot.id = "dot";
    dot.model = "tiny_cube_roofline";
    dot.features.hasDot = true;
    dot.workload.dotFlops = 8192;
    table.stages.push_back(gather);
    table.stages.push_back(dot);
    table.simtGridStrideIndirectDotCompositionBodyResidualByFactorAndGeometry
        [factor][8][8192] = 7;
    table.simtGridStrideIndirectDotCompositionStartupResidualByFactorAndGeometry
        [factor][8][8192] = 11;
    auto routes = solveStageRoutes(table, ScopeHandoffCost{});
    if (!routes)
      FAIL() << llvm::toString(routes.takeError());
    ASSERT_TRUE(routes->allSimt.legal);
    EXPECT_DOUBLE_EQ(routes->allSimt.diagnostic<double>(
                         "grid_stride_composition_total_residual_system_cycles"),
                     11 + trips * 7);
    table.stages.back().enclosingLoopStages = {"other"};
    auto unrelated = solveStageRoutes(table, ScopeHandoffCost{});
    if (!unrelated)
      FAIL() << llvm::toString(unrelated.takeError());
    ASSERT_TRUE(unrelated->allSimt.legal);
    EXPECT_FALSE(unrelated->allSimt.diagnostic<bool>(
        "grid_stride_indirect_dot_composition_residual_applied"));
  }
}

TEST(ContiguousOwnership, LoopedWaveReplacesRecurrenceTarget) {
  auto table = singleStageTable(StageMode::SIMD);
  auto &stage = table.stages.front();
  stage.model = "rowwise_reduction";
  stage.iterationCount = 4;
  stage.features.hasLoop = stage.features.hasReduction = true;
  stage.features.hasLoopCarriedDataDependency = true;
  stage.features.parallelRecurrenceGroupCount = 1;
  stage.workload.reductionGeometryCounts[{1, 128, 32}] = 1;
  auto &cost = stage.implementations.front();
  cost.resources.contiguousMemoryClaimed = true;
  cost.contiguousMemoryStageCycles = 80;
  auto &op = cost.contiguousOps.emplace_back();
  op.bytes = op.blockBytes = 512;
  auto &fit = table.simdSingleResultReduction;
  fit.enabled = true;
  fit.minimumIterations = fit.maximumIterations = 4;
  fit.minimumPrograms = fit.maximumPrograms = 1;
  fit.minimumExtent = fit.maximumExtent = 128;
  fit.iterationCycles = 100;
  auto original = solveStageRoutes(table, ScopeHandoffCost{});
  if (!original)
    FAIL() << llvm::toString(original.takeError());
  const std::string key = "simd_single_result_row_reduction_recurrence_";
  ASSERT_TRUE(original->allSimd.diagnostic<bool>(key + "completion_applied"));
  table.contiguousMemoryParameters =
      std::make_shared<ContiguousMemoryParameters>();
  auto routes = solveStageRoutes(table, ScopeHandoffCost{});
  if (!routes)
    FAIL() << llvm::toString(routes.takeError());
  ASSERT_TRUE(routes->allSimd.legal);
  EXPECT_FALSE(routes->allSimd.diagnostic<bool>(key + "completion_applied"));
  EXPECT_DOUBLE_EQ(routes->allSimd.diagnostic<double>(
                       key + "adjustment_system_cycles"),
                   0);
}

TEST(ContiguousOwnership, ScanReportsOnlySurvivingAdjustment) {
  auto table = singleStageTable(StageMode::SIMT);
  auto &stage = table.stages.front();
  stage.model = "prefix_scan";
  stage.features.hasPrefixScan = true;
  stage.workload.prefixScanCounts[
      {16, 8, 1, 1, false, "minmax", "f32", 2, 1, 32, {8, 16}, "max", true}] =
      1;
  auto &cost = stage.implementations.front();
  cost.resources.contiguousMemoryClaimed = true;
  auto &op = cost.contiguousOps.emplace_back();
  op.bytes = op.blockBytes = 512;
  table.contiguousMemoryParameters =
      std::make_shared<ContiguousMemoryParameters>();
  auto &fit = table.routeCompletions.multiSequenceMinmaxScan;
  fit.enabled = true;
  fit.minimumIndependentSequences = fit.maximumIndependentSequences = 8;
  fit.minimumExtent = fit.maximumExtent = 16;
  fit.baseReductionSystemCycles = fit.maximumReductionSystemCycles = 30;
  for (double memory : {100.0, 90.0}) {
    cost.contiguousMemoryStageCycles = memory;
    auto routes = solveStageRoutes(table, ScopeHandoffCost{});
    if (!routes)
      FAIL() << llvm::toString(routes.takeError());
    ASSERT_TRUE(routes->allSimt.legal);
    const auto &plan = routes->allSimt;
    EXPECT_EQ(plan.diagnostic<bool>(
                  "simt_multi_sequence_minmax_scan_completion_applied"),
              memory < 100);
    EXPECT_NEAR(plan.diagnostic<double>(
                    "simt_multi_sequence_minmax_scan_adjustment_system_cycles"),
                memory - 100, 1e-9);
  }
}

} // namespace
} // namespace mlir::ascend
