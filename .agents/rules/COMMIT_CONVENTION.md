# COMMIT_CONVENTION.md — Git Commit Message Standard (Course Mode)

- **Motivation/Background**: Clear, consistent Git commit messages make it easy to track progress across Deep Learning labs, coursework, and presentations without adding heavy documentation overhead to every small change.
- **Purpose**: Define the Conventional Commits format, subject line rules, and optional trailers (`Companion-Doc:`, `Decision:`) for this repository.
- **Overview Pipeline**: Applied before running `git commit` across all branches.
- **Detailed Plan**: §1 Commit Message Anatomy; §2 Commit Types; §3 Subject Line & Scope Rules; §4 Optional Trailers; §5 Pre-Commit Checklist.
- **References**: [`.agents/rules/AGENT_AI.MD`](AGENT_AI.MD), [`.agents/rules/MD_CONVENTION.md`](MD_CONVENTION.md).
- **Created**: 2026-09-08T11:05:00+07:00
- **Last Updated**: 2026-12-19T23:10:00+07:00

[STATUS: ACTIVE]

---

## Table of Contents

- [1. Commit Message Anatomy](#1-commit-message-anatomy)
- [2. Commit Types](#2-commit-types)
- [3. Subject Line & Scope Rules](#3-subject-line--scope-rules)
- [4. Optional Trailers](#4-optional-trailers)
- [5. Pre-Commit Checklist](#5-pre-commit-checklist)

---

## 1. Commit Message Anatomy

Every commit message MUST follow the Conventional Commits format:

```text
<type>(<scope>): <imperative subject line ≤ 72 chars>

<optional body explaining why the change was made and key results>

<optional trailers, e.g. Companion-Doc: docs/... or Decision: D-001>
```

---

## 2. Commit Types

- `feat`: New model, training script, data loader, notebook, or feature.
- `fix`: Bug fix, tensor shape fix, or data preprocessing fix.
- `refactor`: Code reorganization or cleanup without changing functional behavior.
- `docs`: Documentation, README, roadmap, or report updates.
- `chore`: Repository maintenance, `.agents/` updates, or dependency updates.
- `test`: Adding or updating unit or smoke tests.
- `perf`: Training/inference speed or memory optimization.
- `exp`: Experiment configuration or hyperparameter tuning updates.

---

## 3. Subject Line & Scope Rules

- **Imperative Mood**: Use "add", "fix", "update", "refactor" (not "added", "fixed", "updating").
- **Length**: Strictly **≤ 72 characters**.
- **No Trailing Period**: Omit the period at the end of the subject line.
- **Recommended Scopes**: `lab1`, `lab2`, `lab3`, `coursework`, `presentation`, `agents`, `docs`, `tests`, `deps`.
- **One Logical Change**: Keep unrelated changes (e.g., a model fix and an unrelated README rewrite) in separate commits.

### Examples

- **Good:** `feat(lab1): implement baseline CNN classifier in model.py`
- **Good:** `fix(coursework): align tokenizer padding mask with attention weights`
- **Good:** `chore(agents): refactor .agents rules for DL course in English`
- **Bad:** `fixed stuff and updated files.`

---

## 4. Optional Trailers

For major milestones, architectural changes, or recorded decisions, you may include standard Git trailers at the end of the commit body:

- `Companion-Doc: docs/<path>.md` — Links to an experiment report, audit, or phase doc.
- `Decision: D-NNN` — Links to a decision recorded in `docs/DECISION_LOGS.md`.

Trailers are **optional** for routine lab work and small fixes.

---

## 5. Pre-Commit Checklist

- [ ] Subject uses imperative mood, lowercase type/scope, and is ≤ 72 characters.
- [ ] Commit represents one logical change.
- [ ] No large raw datasets, model weights (`.pt`, `.pth`, `.safetensors`), credentials, or `.env` files are staged.
