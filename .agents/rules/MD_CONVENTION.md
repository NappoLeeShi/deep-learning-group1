# MD_CONVENTION.md — Markdown Formatting & Metadata Standard

- **Motivation/Background**: Course documentation across roadmaps, progress trackers, decision logs, and experiment summaries needs consistent structure and temporal traceability so current and outdated notes are easy to tell apart.
- **Purpose**: Define the 7-field metadata header, ISO 8601 timestamp rules, lifecycle badges, and relative cross-reference link conventions for `.md` files.
- **Overview Pipeline**: Applied whenever creating or updating structured Markdown documentation in `.agents/` and `docs/`.
- **Detailed Plan**: §1 Required Header Specification; §2 Update-Timestamp Standard; §3 Document Lifecycle Statuses; §4 Cross-Reference Links; §5 Self-Review Checklist.
- **References**: [`.agents/rules/AGENT_AI.MD`](AGENT_AI.MD), [`.agents/rules/NAMING_CONVENTION.MD`](NAMING_CONVENTION.MD).
- **Created**: 2026-07-25T00:00:00+07:00
- **Last Updated**: 2026-12-19T23:10:00+07:00

[STATUS: ACTIVE]

---

## Table of Contents

- [1. Required Header Specification (7 Fields)](#1-required-header-specification-7-fields)
- [2. Update-Timestamp Standard](#2-update-timestamp-standard)
- [3. Document Lifecycle Statuses](#3-document-lifecycle-statuses)
- [4. Cross-Reference Links](#4-cross-reference-links)
- [5. Self-Review Checklist](#5-self-review-checklist)

---

## 1. Required Header Specification (7 Fields)

Structured Markdown documents in `.agents/` and `docs/` should start with the 7-field header block in exact order:

```markdown
# <Title>

- **Motivation/Background**: 1–3 sentences — why this doc exists.
- **Purpose**: One sentence — what this doc achieves.
- **Overview Pipeline**: 1–2 sentences — how this content is produced or used.
- **Detailed Plan**: Compact list of sections and what each covers.
- **References**: Comma-separated relative links to related rules, code, or docs.
- **Created**: YYYY-MM-DDTHH:MM:SS±HH:MM
- **Last Updated**: YYYY-MM-DDTHH:MM:SS±HH:MM

---
```

---

## 2. Update-Timestamp Standard

1. **Format:** ISO 8601 extended format with explicit timezone offset: `YYYY-MM-DDTHH:MM:SS±HH:MM` (e.g. `2026-12-19T23:10:00+07:00`).
2. **Creation Timestamp (`Created`):** Set once when created; never modified afterwards.
3. **Update Timestamp (`Last Updated`):** Refresh whenever the `.md` file is meaningfully edited.
4. **Existing Files Without Timestamps:** Do not overwrite an unrelated `.md` file solely to add headers; backfill `Created` and `Last Updated` when legitimately editing it.

---

## 3. Document Lifecycle Statuses

When tracking plans, audits, or progress docs, include a status badge beneath the header:

- `[STATUS: DRAFT]` — Initial draft under active creation.
- `[STATUS: ACTIVE]` — Current authoritative document.
- `[STATUS: COMPLETED]` — Milestone, lab, or task finished and verified.
- `[STATUS: SUPERSEDED by <relative_link>]` — Replaced by a newer specification.
- `[STATUS: ARCHIVED]` — Historical record, no longer maintained.

---

## 4. Cross-Reference Links

- Use working relative Markdown links when referencing repository files, notebooks, or rules (e.g., `[model.py](../../src/lab/lab_1/src/model.py)`).
- Avoid hardcoded paths copied from other repositories.
- Use `---` separators after the header and between major sections.

---

## 5. Self-Review Checklist

- [ ] All 7 required header fields present (`Created` and `Last Updated` in ISO 8601).
- [ ] `Last Updated` refreshed to the current timestamp.
- [ ] Table of Contents anchors resolve cleanly.
- [ ] All referenced file paths use valid relative links.
- [ ] Written in English.
