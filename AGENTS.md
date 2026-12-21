# AGENTS.md — Repository Agent Instructions

- **Motivation/Background**: This file provides root-level instructions for AI coding agents working in this Deep Learning course repository. It complements the detailed governance in `.agents/`.
- **Purpose**: Ensure agents follow repository conventions and keep course progress tracking accurate.
- **Overview Pipeline**: Read rules → audit → plan → implement → verify → update roadmap → commit.
- **Detailed Plan**: §1 Canonical Rules; §2 Project Roadmap Rule (Required); §3 Scope & Safety.
- **References**: [`.agents/README.md`](.agents/README.md), [`.agents/rules/AGENT_AI.MD`](.agents/rules/AGENT_AI.MD), [`PROJECT-ROADMAP.md`](./docs/PROJECT-ROADMAP.md).
- **Created**: 2026-12-20T12:52:00+07:00
- **Last Updated**: 2026-12-20T12:52:00+07:00

[STATUS: ACTIVE]

---

## 1. Canonical Rules

- Follow the repository governance in [`.agents/README.md`](.agents/README.md) and [`.agents/rules/`](.agents/rules/).
- Preserve existing agent rules and repository conventions; add or adjust instructions only when necessary.
- Use the lightweight workflow: `AUDIT → PLAN → IMPLEMENT → VERIFY → COMMIT`.
- Follow naming, markdown, logging/checkpoint, testing, and commit conventions in `.agents/rules/`.

## 2. Project Roadmap Rule (Required)

`PROJECT-ROADMAP.md` is the **central roadmap for the entire Deep Learning course**.

- **Automatic updates:** Whenever a task, implementation, experiment, test, or milestone changes project progress, update `PROJECT-ROADMAP.md` in the same work session.
- **Status tracking:** Update task status (`[ ]` planned, `[~]` in progress, `[x]` completed/verified, `[!]` blocked) and record important decisions or results (or link to the relevant doc/log/artifact).
- **Consistency:** Keep the roadmap consistent with the actual repository state (files, configs, notebooks, outputs, tests, and reported results).
- **Verification required:** Do not mark work complete (`[x]`) without verification (command output, test result, artifact check, or file review). If not verified, keep it `[ ]` or `[~]` and note what remains.
- **No silent drift:** If work diverges from the roadmap, update the roadmap and record the reason/decision.

## 3. Scope & Safety

- Inspect existing files before editing; do not overwrite existing content blindly.
- Keep changes minimal and within scope.
- Do not claim tests/experiments passed without running them and reporting observed output.
- Do not create unrelated files or modify unrelated files.
