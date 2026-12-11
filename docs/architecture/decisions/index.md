# Architecture decisions

An architecture decision record (ADR) captures one design choice, the context
that forced it, and the consequences the project accepts. Decisions are not
rewritten when circumstances change: a later ADR supersedes an earlier one, and
the earlier record stays.

All records below are accepted.

| ADR | Decision | Status |
| --- | --- | --- |
| [001](001-engine-strategy.md) | NumPy-backed engine rather than a pure-Python tensor engine | Accepted |
| [002](002-public-api.md) | Public API stability and the compatibility surface | Accepted |
| [003](003-experiment-schema.md) | Experiment schema and artifact layout | Accepted |
| [004](004-assistant-authority.md) | The assistant cannot override evaluation results | Accepted |
| [005](005-visualisation-recording.md) | Visualisation recording stays read-only | Accepted |
| [006](006-dashboard-strategy.md) | Dashboard as an optional extra | Accepted |
| [007](007-compatibility.md) | Compatibility and dependency policy | Accepted |
| [008](008-optional-dependencies.md) | Optional visualisation and dashboard dependencies | Accepted |
| [009](009-typed-evaluation-and-manifests.md) | Typed evaluation results and experiment manifests | Accepted |
| [010](010-statistical-benchmarks.md) | Paired statistical benchmark comparisons | Accepted |

To propose a new decision, open an issue with the context, the options
considered, and the consequences. Records use the same structure as the ones
above: Status, Context, Decision, Consequences.
