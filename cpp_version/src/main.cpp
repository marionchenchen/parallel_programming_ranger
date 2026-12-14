/*-------------------------------------------------------------------------------
 This file is part of ranger.

 Copyright (c) [2014-2018] [Marvin N. Wright]

 This software may be modified and distributed under the terms of the MIT license.

 Please note that the C++ core of ranger is distributed under MIT license and the
 R package "ranger" under GPL3 license.
 #-------------------------------------------------------------------------------*/

#include <iostream>
#include <fstream>
#include <stdexcept>
#include <string>
#include <memory>

#include "globals.h"
#include "ArgumentHandler.h"
#include "ForestClassification.h"
#include "ForestRegression.h"
#include "ForestSurvival.h"
#include "ForestProbability.h"
#include "utility.h"

//node-level function
#include "Run.h"

using namespace ranger;

void run_ranger(const ArgumentHandler& arg_handler, std::ostream& verbose_out) {
  verbose_out << "Starting Ranger." << std::endl;

  // Create forest object
  std::unique_ptr<Forest> forest { };
  switch (arg_handler.treetype) {
  case TREE_CLASSIFICATION:
    if (arg_handler.probability) {
      forest = std::make_unique<ForestProbability>();
    } else {
      forest = std::make_unique<ForestClassification>();
    }
    break;
  case TREE_REGRESSION:
    forest = std::make_unique<ForestRegression>();
    break;
  case TREE_SURVIVAL:
    forest = std::make_unique<ForestSurvival>();
    break;
  case TREE_PROBABILITY:
    forest = std::make_unique<ForestProbability>();
    break;
  }

  //node-level function
  using namespace node_level;
  Run run{};
  const auto& backend = arg_handler.split_backend;
  if (backend == "native") {
    run.mode = Mode::native;
  } else if (backend == "batch-cpu") {
    run.mode = Mode::cpu;
  } else if (backend == "node-v2") {
    run.mode = Mode::cuda;
  } else if (backend == "verify") {
    run.mode = Mode::verify;
  } else {
    throw std::invalid_argument("Unknown split backend: " + backend);
  }
  //node-level function
  run.profile = arg_handler.split_profile;
  const auto& prep = arg_handler.split_prepare;
  if (prep == "fused") run.optimization = PrepOptimization::fused;
  else if (prep == "ranked") run.optimization = PrepOptimization::ranked;
  else if (prep == "resident") run.optimization = PrepOptimization::resident;
  else if (prep == "gpusort") run.optimization = PrepOptimization::gpusort;
  else if (prep == "gpusort-chunked") run.optimization = PrepOptimization::chunked;
  else if (prep != "sort" && prep != "indexed" && prep != "compressed") {
    throw std::invalid_argument("Unknown split preparation: " + prep);
  }
  if (usesResident(run.optimization) && run.mode == Mode::cpu) {
    throw std::invalid_argument("Resident preparation requires node-v2 or verify");
  }
  run.compressed = prep == "compressed" || run.optimization != PrepOptimization::none;
  run.indexed = prep == "indexed" || run.compressed;
  if (arg_handler.split_partition == "device") run.device_partition = true;
  else if (arg_handler.split_partition != "host") {
    throw std::invalid_argument("Unknown split partition: " + arg_handler.split_partition);
  }
  if (run.device_partition && (run.mode != Mode::cuda ||
      (run.optimization != PrepOptimization::gpusort && run.optimization != PrepOptimization::chunked))) {
    throw std::invalid_argument("Device partition requires --split-backend node-v2 with gpusort or gpusort-chunked");
  }
  //hybrid function
  if (arg_handler.split_hybrid_threshold >= 0) {
    if ((run.mode != Mode::cuda && run.mode != Mode::verify) || run.optimization != PrepOptimization::gpusort) {
      throw std::invalid_argument("--split-hybrid-threshold requires --split-backend node-v2 or verify with --split-prepare gpusort");
    }
    run.hybrid = true;
    run.hybrid_threshold = static_cast<std::size_t>(arg_handler.split_hybrid_threshold);
    run.hybrid_api = arg_handler.split_hybrid_engine == "api";
  }
  if (arg_handler.split_hybrid_engine != "api" && arg_handler.split_hybrid_engine != "chunked") {
    throw std::invalid_argument("Unknown hybrid engine: " + arg_handler.split_hybrid_engine);
  }
#ifndef RANGER_HYBRID_API
  if (run.hybrid_api) {
    throw std::invalid_argument("The data-level API is not in this build. Use --split-hybrid-engine chunked.");
  }
#endif
  if (arg_handler.split_partition_threshold >= 0) {
    if (!run.device_partition) {
      throw std::invalid_argument("--split-partition-threshold requires --split-partition device");
    }
    run.hybrid_partition = true;
    run.partition_threshold = static_cast<std::size_t>(arg_handler.split_partition_threshold);
  }
  run.profile_cardinality = arg_handler.split_profile_cardinality;
  if (run.profile_cardinality && (!run.indexed || run.profile.empty())) {
    throw std::invalid_argument("Cardinality profiling requires indexed preparation and --split-profile");
  }
  if (run.indexed && !run.batched()) {
    throw std::invalid_argument("Indexed split preparation requires a batch backend");
  }
  if ((run.batched() || !run.profile.empty()) && arg_handler.nthreads != 1) {
    throw std::invalid_argument("The selected backend or profiling requires --nthreads 1");
  }
  if (run.batched() && (arg_handler.treetype != TREE_CLASSIFICATION || arg_handler.probability ||
      arg_handler.splitrule != LOGRANK || !arg_handler.predict.empty() || !arg_handler.catvars.empty() ||
      arg_handler.maxdepth != 0 || arg_handler.impmeasure != IMP_NONE || !arg_handler.regcoef.empty() ||
      arg_handler.usedepth || arg_handler.memmode != MEM_DOUBLE || arg_handler.savemem ||
      !arg_handler.statusvarname.empty() || !arg_handler.caseweights.empty() || arg_handler.holdout)) {
    throw std::invalid_argument("Batch backends require numeric classification training with Gini, double storage, "
        "unlimited depth, unweighted sampling, and no importance, regularization or --savemem");
  }
  if (!run.profile.empty() && !arg_handler.predict.empty()) {
    throw std::invalid_argument("Split profiling requires training");
  }
#ifndef RANGER_NODE_LEVEL_CUDA
  if (run.mode == Mode::cuda || run.mode == Mode::verify) {
    throw std::invalid_argument("CUDA backend is unavailable in this build. Enable RANGER_NODE_LEVEL_CUDA.");
  }
#endif
  if (run.batched() || !run.profile.empty()) {
    forest->setSplitRun(run);
  }
  const auto init_started = Clock::now();

  // Call Ranger
  forest->initCpp(arg_handler.depvarname, arg_handler.memmode, arg_handler.file, arg_handler.mtry,
      arg_handler.outprefix, arg_handler.ntree, &verbose_out, arg_handler.seed, arg_handler.nthreads,
      arg_handler.predict, arg_handler.impmeasure, arg_handler.targetpartitionsize, arg_handler.minbucket, arg_handler.splitweights,
      arg_handler.alwayssplitvars, arg_handler.statusvarname, arg_handler.replace, arg_handler.catvars,
      arg_handler.savemem, arg_handler.splitrule, arg_handler.caseweights, arg_handler.predall, arg_handler.fraction,
      arg_handler.alpha, arg_handler.minprop, arg_handler.tau, arg_handler.holdout, arg_handler.predictiontype,
      arg_handler.randomsplits, arg_handler.maxdepth, arg_handler.regcoef, arg_handler.usedepth);

  //node-level function
  run.init = elapsed(init_started) - run.load - run.validation;
  forest->run(true, !arg_handler.skipoob);
  run.write();
  if (run.mode == Mode::verify) {
    verbose_out << "Verified split results for " << run.checked << " nodes." << std::endl;
  }
  if (arg_handler.write) {
    forest->saveToFile();
  }
  forest->writeOutput();
  verbose_out << "Finished Ranger." << std::endl;
}

int main(int argc, char **argv) {

  try {
    // Handle command line arguments
    ArgumentHandler arg_handler(argc, argv);
    if (arg_handler.processArguments() != 0) {
      return 0;
    }
    arg_handler.checkArguments();

    if (arg_handler.verbose) {
      run_ranger(arg_handler, std::cout);
    } else {
      std::ofstream logfile { arg_handler.outprefix + ".log" };
      if (!logfile.good()) {
        throw std::runtime_error("Could not write to logfile.");
      }
      run_ranger(arg_handler, logfile);
    }
  } catch (std::exception& e) {
    std::cerr << "Error: " << e.what() << " Ranger will EXIT now." << std::endl;
    return -1;
  }

  return 0;
}
