# AGENT_AI.MD — Core Behavior Layer & Lightweight Course Workflow

- **Motivation/Background**: An AI agent working across Deep Learning labs, coursework, and presentations needs a repeatable, verifiable workflow without heavy enterprise boilerplate. A lightweight 5-stage workflow (`AUDIT → PLAN → IMPLEMENT → VERIFY → COMMIT`) keeps iterations fast while preserving code quality, reproducibility, and clear evidence.
- **Purpose**: Define the core behavior rules for AI agents: workflow stages, evidence standards, stop/clarify conditions, and lightweight decision recording.
- **Overview Pipeline**: Consulted before non-trivial tasks → guides planning and implementation → enforces command-verified reporting before committing.
- **Detailed Plan**: §1 Scope & Rule Precedence; §2 Lightweight 5-Stage Workflow; §3 Evidence & Honesty Rules; §4 Stop & Clarify Conditions; §5 Decision Logging; §6 Self-Review Checklist.
- **References**: [`.agents/rules/CODEBASE_AUDIT.MD`](CODEBASE_AUDIT.MD), [`.agents/rules/COMMIT_CONVENTION.md`](COMMIT_CONVENTION.md), [`.agents/rules/LOGGING_CHECKPOINT_RULES.md`](LOGGING_CHECKPOINT_RULES.md), [`.agents/rules/MD_CONVENTION.md`](MD_CONVENTION.md), [`.agents/rules/NAMING_CONVENTION.MD`](NAMING_CONVENTION.MD), [`.agents/rules/TEST_CASES_CONVENTION.md`](TEST_CASES_CONVENTION.md).
- **Created**: 2026-12-01T15:20:00+07:00
- **Last Updated**: 2026-12-20T12:52:00+07:00

[STATUS: ACTIVE]

---

## Table of Contents

- [1. Scope & Rule Precedence](#1-scope--rule-precedence)
- [2. Lightweight 5-Stage Workflow](#2-lightweight-5-stage-workflow)
- [3. Evidence & Honesty Rules](#3-evidence--honesty-rules)
- [4. Stop & Clarify Conditions](#4-stop--clarify-conditions)
- [5. Decision Logging](#5-decision-logging)
- [6. Project Roadmap Maintenance](#6-project-roadmap-maintenance)
- [7. Self-Review Checklist](#7-self-review-checklist)

---

## 1. Scope & Rule Precedence

### 1.1 Core vs. Domain Rules

This document defines **how** the agent works. Domain rules define **what** standards apply:

| Rule | Focus |
| :--- | :--- |
| **`AGENT_AI.MD`** (this file) | Workflow, evidence standards, stop conditions |
| [`CODEBASE_AUDIT.MD`](CODEBASE_AUDIT.MD) | Detecting drift before multi-file changes |
| [`NAMING_CONVENTION.MD`](NAMING_CONVENTION.MD) | File, module, symbol, and experiment naming |
| [`LOGGING_CHECKPOINT_RULES.md`](LOGGING_CHECKPOINT_RULES.md) | Training logs and model checkpoints |
| [`MD_CONVENTION.md`](MD_CONVENTION.md) | Markdown headers, timestamps, and relative links |
| [`COMMIT_CONVENTION.md`](COMMIT_CONVENTION.md) | Conventional Commit messages |
| [`TEST_CASES_CONVENTION.md`](TEST_CASES_CONVENTION.md) | Test inventory and coverage documentation |

### 1.2 Rule Precedence

```text
1. Explicit user instruction
2. Decision recorded in docs/DECISION_LOGS.md
3. .agents/rules/AGENT_AI.MD
4. Domain-specific rules in .agents/rules/
5. Agent default
```

If levels 1 and 2 conflict, stop and ask.

---

## 2. Lightweight 5-Stage Workflow

Use this workflow for non-trivial tasks (multi-file changes, new lab modules, training/eval pipelines, or refactors):

```text
AUDIT ──► PLAN ──► IMPLEMENT ──► VERIFY ──► COMMIT
```

1. **AUDIT**: For multi-file tasks or resumed sessions, run the checklist in [`CODEBASE_AUDIT.MD`](CODEBASE_AUDIT.MD) to catch broken paths, stale imports, or doc/code drift.
2. **PLAN**: Before editing code, state:
   - Scope (which files/labs/modules change and what stays untouched).
   - Acceptance criteria (how we verify it works).
   - Any open design choices that need user confirmation.
3. **IMPLEMENT**:
   - Stay within the agreed scope.
   - Follow [`NAMING_CONVENTION.MD`](NAMING_CONVENTION.MD) and [`LOGGING_CHECKPOINT_RULES.md`](LOGGING_CHECKPOINT_RULES.md).
   - Keep code modular and simple — avoid unnecessary wrapper layers.
   - Add or update unit/smoke tests for new or changed logic.
4. **VERIFY**:
   - Run the relevant tests or training/eval smoke checks and report the **actual observed output**.
   - Never claim tests pass without running them after the final edit.
5. **COMMIT**:
   - Follow [`COMMIT_CONVENTION.md`](COMMIT_CONVENTION.md): Conventional Commits, imperative subject ≤ 72 chars, one logical change per commit.

---

## 3. Evidence & Honesty Rules

1. **Distinguish certainty levels**:
   - **Verified from docs**: cite the exact file and section.
   - **Verified from source/commands**: cite the file path, line range, or exact command output.
   - **Inferred**: explicitly mark as inferred when not directly verified.
   - **Open / Needs confirmation**: ask the user rather than guessing.
2. **No unverified claims**:
   - Do not say "tests pass" without running `pytest` and reporting the observed result.
   - Do not invent metrics, timings, or file paths.
   - State clearly what was *not* tested (e.g., full GPU training run, external dataset download).

---

## 4. Stop & Clarify Conditions

Stop and ask the user before proceeding when:
- Requirements are ambiguous or multiple valid architectures/hyperparameters exist.
- A user request conflicts with an existing recorded decision in `docs/DECISION_LOGS.md`.
- A codebase audit uncovers significant drift that affects the task.
- A task requires GPU resources, large dataset downloads, or external credentials not yet available.
- Scope expands beyond the original request.

Prefer the simplest solution that satisfies the lab or coursework requirements.

---

## 5. Decision Logging

Record significant architectural or experimental choices (model family, loss/metric choice, data split strategy, major refactor) in `docs/DECISION_LOGS.md` using [`.agents/templates/DECISION_LOGS_TEMPLATE.MD`](../templates/DECISION_LOGS_TEMPLATE.MD).

- Purely cosmetic edits, typo fixes, and routine lab exercises do **not** require a decision log entry.
- Always distinguish `human`, `agent-proposed, human-approved`, and `agent-default` attribution.

---

## 6. Project Roadmap Maintenance

`PROJECT-ROADMAP.md` at the repository root is the **central roadmap for the entire Deep Learning course** (labs, presentation, coursework).

1. **Update on progress changes**: Whenever a task, implementation, experiment, test, or milestone changes project progress, update `PROJECT-ROADMAP.md` in the same work session.
2. **Status accuracy**: Update task status (`[ ]` planned, `[~]` in progress, `[x]` completed/verified, `[!]` blocked) and record important decisions or results (or link to `docs/DECISION_LOGS.md` / experiment artifacts).
3. **Consistency**: Keep the roadmap consistent with the actual repository state (files, configs, notebooks, outputs, and test results).
4. **Verification before completion**: Do not mark work complete (`[x]`) without verification (command output, test result, artifact check, or file review). If not verified, keep the task as `[ ]` or `[~]` and note what remains.
5. **No silent drift**: If implementation diverges from the roadmap, update the roadmap to reflect the actual plan/state and record the reason.

---

## 7. Self-Review Checklist

- [ ] Audited relevant files/paths before multi-file edits.
- [ ] Agreed on scope and acceptance criteria for non-trivial changes.
- [ ] Code and tests follow `.agents/rules/NAMING_CONVENTION.MD`.
- [ ] Verification commands ran after the final edit and outputs were reported accurately.
- [ ] `PROJECT-ROADMAP.md` was updated when task/experiment/test/milestone progress changed (status + key decisions/results).
- [ ] No task was marked complete (`[x]`) without verification.
- [ ] Any `.md` files created or edited have updated `Last Updated` timestamps.
- [ ] All `.agents/` content and generated docs remain in English (unless the user explicitly requests otherwise).
