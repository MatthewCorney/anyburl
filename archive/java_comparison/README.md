# Java AnyBURL comparison (archived)

Scripts used to compare this library with the Java AnyBURL-23 on WN18RR
(December 2026). They are kept for reference and are not maintained.

- `java_map_check.py`: maps Java's entity names to PyG `WordNet18RR` ids
  (PyG numbers entities in first-seen order over train, valid, test).
- `java_rules_diff.py`: parses Java's learned rule file into this library's
  `Rule` objects, re-measures them, and ranks WN18RR with ours, Java's,
  their union and Java's own metrics. This showed that the gap to Java was
  the cyclic-confidence estimate, which led to `CyclicConfidence.SAMPLED`.
- `sampled_conf.py`: swaps in Java-style sampled cyclic confidence on other
  datasets.

They import the repository's untracked `benchmarks` harness, so they do not
run from a fresh clone. Set `ANYBURL_JAVA_DIR` to a directory holding Java's
`data/` split files and `rules/` output, and run from the repository root.
