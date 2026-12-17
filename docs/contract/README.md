# Contract

These files define what is built and why. Once work starts, this folder is the reference: earlier drafts elsewhere do not override it.

| File | Answers |
| --- | --- |
| [01-product-contract.md](01-product-contract.md) | What the NLP product does, its rules, evaluation and limits |
| [02-data-analysis-track.md](02-data-analysis-track.md) | What the Data Analysis project asks, its methods, test-data policy and Tableau tables |
| [03-category-mapping.md](03-category-mapping.md) | Draft category for each of the 77 intents |
| [04-milestone-1-data-audit.md](04-milestone-1-data-audit.md) | Exact steps, files, outputs and tests for S1 and S2 |
| [05-build-plan.md](05-build-plan.md) | The 11 sessions and how each one is planned, approved and reviewed |

## Rules for reading it

- **Numbers are preliminary.** They came from exploratory code that is not in this repository. Project scripts must reproduce them, and a difference must be explained, not hidden.
- **Two mappings exist and are independent.** Support teams (file 01) say who answers. Analytical categories (file 03) say why someone writes.
- **Provisional means undecided.** File 02 lists what is approved and what still needs validation.
- **If two files disagree,** stop and ask the owner. Do not choose one silently.

## Changing it

Only the owner approves a change. Propose it in the plan, and once approved, include the edit in that session's pull request with a line in the decision log in [STATUS.md](../STATUS.md).
