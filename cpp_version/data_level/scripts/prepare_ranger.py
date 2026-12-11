"""Create narrowly patched copies; fail loudly if the upstream hook locations change."""


from pathlib import Path
import sys

root, out = map(Path, sys.argv[1:])
out.mkdir(parents=True, exist_ok=True)
for filename in ["ArgumentHandler.cpp", "ArgumentHandler.h"]:
    (out / filename).write_text((root / "cpp_version/src/utility" / filename).read_text())
(out / "version.h").write_text((root / "cpp_version/src/version.h").read_text())

def replace_once(text, old, new):
    if text.count(old) != 1:
        raise RuntimeError(f"ranger source changed: expected one hook {old[:100]!r}")
    return text.replace(old, new, 1)

def save(name, text):
    (out / name).write_text('#include "pp/ranger_adapter.hpp"\n' + text)

tree = (root / "src/Tree.cpp").read_text()
begin = tree.index("  // While not all nodes terminal, split next node")
end = tree.index("  // Delete sampleID vector to save memory", begin)
bfs = tree[begin:end]
dfs = """  if (pp::depth_first()) {
    std::vector<std::pair<size_t, uint>> pending{{0, 0}};
    while (!pending.empty()) {
      auto current = pending.back();
      pending.pop_back();
      depth = current.second;
      if (!splitNode(current.first)) {
        pending.push_back({child_nodeIDs[1][current.first], depth + 1});
        pending.push_back({child_nodeIDs[0][current.first], depth + 1});
      }
    }
  } else {
""" + bfs + "  }\n\n"
save("Tree.cpp", tree[:begin] + dfs + tree[end:])

classification = (root / "src/TreeClassification.cpp").read_text()
classification = replace_once(classification,
    "nodeID >= last_left_nodeID && max_depth > 0 && depth >= max_depth",
    "(pp::depth_first() || nodeID >= last_left_nodeID) && max_depth > 0 && depth >= max_depth")
classification = replace_once(classification,
    "bool TreeClassification::findBestSplit(size_t nodeID, std::vector<size_t>& possible_split_varIDs) {",
    "bool TreeClassification::findBestSplit(size_t nodeID, std::vector<size_t>& possible_split_varIDs) {\n"
    "  pp::NativeSplitTimer split_timer(end_pos[nodeID] - start_pos[nodeID]);")
cut = classification.index("void TreeClassification::findBestSplitValueSmallQ")
classification_head, classification_tail = classification[:cut], classification[cut:]
classification = replace_once(classification_head, "  // For all possible split variables\n  for (auto& varID : possible_split_varIDs) {\n    // Find best split value, if ordered consider all values as split values, else all 2-partitions",
"""  if (pp::use_custom_split(end_pos[nodeID] - start_pos[nodeID])) {
    auto result = pp::ranger_split(sampleIDs, start_pos[nodeID], end_pos[nodeID],
                                   possible_split_varIDs, (*min_bucket)[0]);
    if (!result.valid) return true;
    split_varIDs[nodeID] = result.feature;
    split_values[nodeID] = result.threshold;
    if (save_node_stats) split_stats[nodeID] = result.score;
    if (importance_mode == IMP_GINI) addGiniImportance(nodeID, result.feature, result.score);
    saveSplitVarID(result.feature);
    return false;
  }

  // For all possible split variables
  for (auto& varID : possible_split_varIDs) {
    // Find best split value, if ordered consider all values as split values, else all 2-partitions
""")
save("TreeClassification.cpp", classification + classification_tail)

forest = (root / "src/ForestClassification.cpp").read_text()
forest = replace_once(forest, "  // Sort data if memory saving mode\n",
"""  if (!prediction_mode) pp::initialize_ranger(*data, response_classIDs, class_values.size());

  // Sort data if memory saving mode
""")
save("ForestClassification.cpp", forest)
forest_base = (root / "src/Forest.cpp").read_text()
forest_base = replace_once(forest_base, "void Forest::grow() {", "void Forest::grow() {\n  pp::GrowTimer pp_grow_timer;")
forest_base = replace_once(forest_base, "      trees[i]->grow(variable_importance);",
"""      pp::begin_tree(i, num_trees);
      trees[i]->grow(variable_importance);
      pp::end_tree();""")
save("Forest.cpp", forest_base)

main = (root / "cpp_version/src/main.cpp").read_text()
main = replace_once(main, '  verbose_out << "Starting Ranger."',
"""  auto pp_start = std::chrono::steady_clock::now();
  pp::RangerSession pp_session;
  pp::preflight();
  {
    std::ifstream input(arg_handler.file);
    std::string header;
    std::getline(input, header);
    if (header.find('\\r') != std::string::npos)
      throw std::runtime_error("CSV header has CRLF; convert the input to LF before training");
  }
  if ((pp::custom_backend() || pp::depth_first()) &&
      (arg_handler.treetype != TREE_CLASSIFICATION ||
       arg_handler.probability || arg_handler.splitrule != DEFAULT_SPLITRULE ||
       !arg_handler.regcoef.empty() || arg_handler.impmeasure == IMP_GINI_CORRECTED ||
       !arg_handler.catvars.empty() || arg_handler.minbucket > 1)) {
    throw std::runtime_error("project backend requires classification, minbucket=1, ordered numeric features, Gini, no regularization/corrected importance");
  }
  verbose_out << "Starting Ranger."
"""
)
main = replace_once(main, '  verbose_out << "Finished Ranger." << std::endl;',
"""  verbose_out << "Finished Ranger." << std::endl;
  pp::print_metrics(std::chrono::duration<double, std::milli>(
      std::chrono::steady_clock::now() - pp_start).count());""")
save("main.cpp", main)
