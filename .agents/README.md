# AI Agent Constitution (`.agents/`)

- **Motivation/Background**: This directory serves as the stable, repository-wide governance layer for AI coding agents working on the Deep Learning course repository (`dl-sentiment_score`). Separating stable rules and templates from evolving lab/coursework artifacts prevents context rot and keeps collaboration consistent.
- **Purpose**: Define practical behavior rules, coding conventions, naming standards, and reusable document templates for labs, coursework, and presentations.
- **Overview Pipeline**: Consulted at session start → applied during implementation and experiments → verified before committing.
- **Detailed Plan**: §1 Directory Structure; §2 Boundary Between `.agents/` and `docs/`; §3 Working Rules Summary; §4 Rule Precedence; §5 Maintaining This Constitution.
- **References**: [`.agents/rules/`](rules/), [`.agents/templates/`](templates/), [`docs/`](../docs/).
- **Created**: 2026-07-25T00:00:00+07:00
- **Last Updated**: 2026-12-20T12:52:00+07:00

[STATUS: ACTIVE]

---

## 1. Directory Structure

`.agents/` contains only universal rules and reusable templates for this repository:

```text
.agents/
├── README.md                                  # This file (governance index)
├── rules/                                     # Standards the AI agent MUST follow
│   ├── AGENT_AI.MD                            # Core behavior, lightweight workflow & evidence rules
│   ├── CODEBASE_AUDIT.MD                      # Pre-task drift audit checklist & gate
│   ├── COMMIT_CONVENTION.md                   # Conventional Commits standard (course-mode)
│   ├── LOGGING_CHECKPOINT_RULES.md            # Training logs & model checkpoint conventions
│   ├── MD_CONVENTION.md                       # Markdown formatting, timestamps & link standards
│   ├── NAMING_CONVENTION.MD                   # File, module, symbol & experiment naming rules
│   └── TEST_CASES_CONVENTION.md               # Test inventory & coverage documentation
└── templates/                                 # Reusable Markdown skeletons
    ├── DECISION_LOGS_TEMPLATE.MD              # Decision log skeleton
    ├── PROGRESS_STATUS_TEMPLATE.MD            # Phase/lab progress tracking skeleton
    └── PROJECT_ROADMAP_TEMPLATE.md            # Milestone & execution roadmap skeleton
```

---

## 2. Boundary Between `.agents/` and `docs/`

- **`.agents/` (Governance & Templates):** Contains only stable rules and blank document skeletons. It does not accumulate lab outputs, experiment metrics, or session logs.
- **`docs/` (Project Memory):** Contains evolving project documentation, decision logs (`docs/DECISION_LOGS.md`), roadmaps, progress trackers (`docs/progress/`), and test/experiment reports.
- **`src/` (Course Code & Experiments):**
  - `src/lab/lab_<N>/` — Practice labs (`src/`, `data/`, `logs/`, `notebooks/`, `tests/`)
  - `src/course-work/` — Main Deep Learning coursework project
  - `src/presentation/` — Presentation materials and supporting scripts
  - `src/tests/` and `tests/` — Shared or top-level tests

---

## 3. Working Rules Summary

1. **Pre-Task Audit**: Run [`.agents/rules/CODEBASE_AUDIT.MD`](rules/CODEBASE_AUDIT.MD) before multi-file refactors or when resuming work to catch drift between docs and code.
2. **Lightweight Workflow**: Follow `AUDIT → PLAN → IMPLEMENT → VERIFY → COMMIT` ([`.agents/rules/AGENT_AI.MD`](rules/AGENT_AI.MD)).
3. **Evidence Over Assertion**: Distinguish verified file/command outputs from inferences and open questions ([`.agents/rules/AGENT_AI.MD`](rules/AGENT_AI.MD) §3).
4. **Roadmap Is Source of Progress**: Treat [`PROJECT-ROADMAP.md`](../docs/PROJECT-ROADMAP.md) as the central course roadmap. Update it whenever task/implementation/experiment/test/milestone progress changes, record key decisions/results, and keep it consistent with actual repo state. Do not mark work complete without verification.
5. **Naming Consistency**: Follow `snake_case` for Python modules/files/artifacts and clear experiment/run identifiers ([`.agents/rules/NAMING_CONVENTION.MD`](rules/NAMING_CONVENTION.MD)).
6. **Logs & Model Checkpoints**: Keep run-scoped logs in `logs/` and save model weights with metadata (`meta.json`) ([`.agents/rules/LOGGING_CHECKPOINT_RULES.md`](rules/LOGGING_CHECKPOINT_RULES.md)).
7. **Markdown Standards**: Use the 7-field header with ISO 8601 timestamps and relative links in `.md` docs ([`.agents/rules/MD_CONVENTION.md`](rules/MD_CONVENTION.md)).
8. **Clean Commits**: Use Conventional Commits with imperative subjects (≤ 72 chars) ([`.agents/rules/COMMIT_CONVENTION.md`](rules/COMMIT_CONVENTION.md)).

---

## 4. Rule Precedence

When two rules conflict:

```text
1. Explicit user/operator instruction
2. Decision already recorded in docs/DECISION_LOGS.md
3. .agents/rules/AGENT_AI.MD (core behavior layer)
4. Domain-specific rules in .agents/rules/
5. Agent default
```

If levels 1 and 2 conflict, **stop and ask** rather than resolving silently.

---

## 5. Maintaining This Constitution

- `.agents/` changes **deliberately**. Update a rule when a recurring workflow issue appears or when course requirements change.
- Keep rule files distinct — avoid duplicate content across `.agents/rules/`.
- All content in `.agents/` must be written in **English**.
