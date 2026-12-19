# CODEBASE_AUDIT.MD — Drift Audit Procedure & Acceptance Gate

- **Motivation/Background**: In Deep Learning course projects with multiple labs (`src/lab/lab_1/`, `lab_2/`, `lab_3/`), coursework (`src/course-work/`), and documentation (`docs/`), code and documentation can quickly diverge. Checking repository state before multi-file edits prevents wasted effort and broken imports.
- **Purpose**: Define a concise pre-task audit checklist to catch drift between documentation, directory layout, and source code before non-trivial modifications.
- **Overview Pipeline**: Executed at session start or prior to multi-file refactors and merges.
- **Detailed Plan**: §1 Audit Scope & Trigger Points; §2 Five-Step Inspection Checklist; §3 Output Format; §4 Acceptance Gate.
- **References**: [`.agents/rules/AGENT_AI.MD`](AGENT_AI.MD), [`.agents/rules/NAMING_CONVENTION.MD`](NAMING_CONVENTION.MD).
- **Created**: 2026-07-25T00:00:00+07:00
- **Last Updated**: 2026-12-19T23:10:00+07:00

[STATUS: ACTIVE]

---

## Table of Contents

- [1. Audit Scope & Trigger Points](#1-audit-scope--trigger-points)
- [2. Five-Step Inspection Checklist](#2-five-step-inspection-checklist)
- [3. Output Format](#3-output-format)
- [4. Acceptance Gate](#4-acceptance-gate)

---

## 1. Audit Scope & Trigger Points

### When to Run
- **Session Start:** When resuming work in an existing lab or coursework module.
- **Pre-Refactoring:** Before any refactoring touching multiple files or changing package structure.
- **Pre-Merge:** Before merging feature branches into `main`.

### When NOT to Run
- Trivial single-file edits, typo fixes, or isolated notebook experiments.

---

## 2. Five-Step Inspection Checklist

1. **Directory Layout Alignment:**
   - Inspect `src/lab/`, `src/course-work/`, `src/presentation/`, `docs/`, and `tests/`.
   - Flag misplaced files, broken links, or stale directories.
2. **Import & Module Integrity:**
   - Inspect imports across `src/` and `tests/`.
   - Ensure internal imports resolve cleanly from the expected package root.
   - Flag broken, circular, or unused imports.
3. **Artifact & Status Claims vs. Disk:**
   - Cross-check any status docs (`docs/progress/*_STATUS.md`) or README claims against files on disk (e.g., if a doc claims a model checkpoint or dataset exists, verify it exists).
4. **Naming & Convention Compliance:**
   - Check recently modified files against [`.agents/rules/NAMING_CONVENTION.MD`](NAMING_CONVENTION.MD).
5. **Git Working Tree State:**
   - Run `git status --short` to note untracked or unstaged changes before starting new work.

---

## 3. Output Format

Summarize findings concisely in chat:

```markdown
### Codebase Drift Audit Summary
- **Branch / Revision:** `<branch_name> (HEAD: <commit_hash>)`
- **Working Tree:** `[Clean | N unstaged files]`
- **Findings:**
  - Directory layout: `[Verified | Discrepancies noted]`
  - Package imports: `[Clean | Issues found]`
  - Claimed artifacts: `[Verified on disk | Missing | N/A]`
- **Verdict:** `[CLEAN - PROCEED | DRIFT DETECTED - CLARIFY]`
```

---

## 4. Acceptance Gate

Do **not** proceed with a multi-file refactor if critical discrepancies or broken assumptions are found until:
1. The drift is resolved, **or**
2. The user explicitly acknowledges the finding and approves proceeding.
