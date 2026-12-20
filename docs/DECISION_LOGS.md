# DECISION_LOGS.md — Deep Learning Group 1 Decision Log

- **Motivation/Background**: This log records significant architectural and workflow decisions for the Deep Learning course repository so future contributors can understand why the codebase and process are structured as they are.
- **Purpose**: Capture decision provenance, alternatives considered, and verification evidence for Lab 01 and future course work.
- **Overview Pipeline**: Decision identified → entry drafted/recorded → index updated → referenced from roadmap/commits when relevant.
- **Detailed Plan**: §Index lists decisions; §Entries record each accepted/proposed/superseded decision using the repository decision-log convention.
- **References**: [`.agents/templates/DECISION_LOGS_TEMPLATE.MD`](../.agents/templates/DECISION_LOGS_TEMPLATE.MD), [`.agents/rules/AGENT_AI.MD`](../.agents/rules/AGENT_AI.MD), [`PROJECT-ROADMAP.md`](../PROJECT-ROADMAP.md).
- **Created**: 2026-12-20T13:45:00+07:00
- **Last Updated**: 2026-12-20T14:05:00+07:00

[STATUS: ACTIVE]

---

## Index

| ID | Title | Decided by | Status |
|---|---|---|---|
| D-001 | Use src/lab/lab_1 as the current Lab 01 working location | human | accepted |

## Entries

### D-001 — Use src/lab/lab_1 as the current Lab 01 working location
- **Status:** accepted
- **When:** 2026-12-20T13:45:00+07:00
- **Decided by:** human
- **Trigger:** "Working location: `src/lab/lab_1/`." (user task, 2026-12-20)
- **Decision:** Lab 01 Data Foundation work currently uses `src/lab/lab_1/` as the implementation location, consistent with existing repository structure and naming conventions. The EDA notebook is at `src/lab/lab_1/notebooks/01_fashionmnist_eda.ipynb` and tests are in `src/lab/lab_1/tests/`.
- **Why:** Matches the current repository structure and naming conventions for the active Data Foundation implementation.
- **Rejected:** `labs/lab01/` — alternative considered in roadmap, but not used for the current Data Foundation implementation; no explicit whole-team rejection recorded.
- **Touches:** `src/lab/lab_1/`, `src/lab/lab_1/notebooks/01_fashionmnist_eda.ipynb`, `src/lab/lab_1/tests/`, `PROJECT-ROADMAP.md`
- **Evidence:** `find src/lab/lab_1 -maxdepth 3 -type f | sort` shows notebook/tests at the recorded paths (2026-12-20).
- **Revisit if:** Team formally adopts a different canonical Lab 01 working location.
