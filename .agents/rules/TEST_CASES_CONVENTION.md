# TEST_CASES_CONVENTION.md — Test Inventory & Coverage Documentation

- **Motivation/Background**: Documenting implemented tests and observed execution results prevents false confidence from unread or unexecuted test suites across labs and coursework.
- **Purpose**: Define a structured format for documenting existing test coverage, observed execution results, and coverage gaps without fabricating pass/fail claims.
- **Overview Pipeline**: Used when auditing or reporting test coverage for a lab (`src/lab/lab_<N>/`) or coursework module (`src/course-work/`).
- **Detailed Plan**: §1 Objective & Instructions; §2 Required Output Sections; §3 Exporting & Constraints.
- **References**: [`.agents/rules/AGENT_AI.MD`](AGENT_AI.MD), [`.agents/rules/MD_CONVENTION.md`](MD_CONVENTION.md).
- **Created**: 2026-07-25T00:00:00+07:00
- **Last Updated**: 2026-12-19T23:10:00+07:00

[STATUS: ACTIVE]

---

## 1. Objective & Instructions

When asked to document or inventory tests for a target scope (`[MODULE / LAB / FEATURE]`):

1. Inspect only the specified scope and its directly relevant dependencies.
2. Identify existing test cases from test files, test functions, assertions, and available execution results.
3. Do **not** invent test cases, expected results, or execution outcomes.
4. Distinguish clearly between:
   - **Implemented**: the test exists in the codebase.
   - **Executed**: the test was actually run.
   - **Passed / Failed**: the execution result confirms the outcome.
   - **Not executed / Blocked**: the test has not run or could not be executed.
5. Reference exact test file paths, test function names, and line numbers when available.
6. Do not claim a test passed based solely on reading its code.

---

## 2. Required Output Sections

### 2.1 Scope Summary
Briefly describe:
- The module or lab reviewed.
- The relevant functions, models, or behaviors.
- The test files examined.
- The execution evidence available (e.g., `pytest` command and output).

### 2.2 Test Inventory Table

| Test ID | Feature / Component | Test Scenario | Preconditions / Test Data | Test Action / Input | Expected Result / Assertion | Test Type | Test Location | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |

Rules:
- Assign a stable ID to each documented test case (e.g., `TC-LAB1-001`, `TC-CW-001`).
- Use the expected result actually asserted in the test (or `Unspecified` if unclear).
- Use separate rows for distinct scenarios.

### 2.3 Execution Summary
Report exact observed counts:
- Total documented test cases
- Implemented
- Executed
- Passed
- Failed
- Skipped, blocked, or not executed

### 2.4 Coverage Gaps and Limitations
List:
- Relevant behaviors with no existing tests.
- Existing tests with weak or missing assertions.
- Tests that exist but were not executed.

---

## 3. Exporting & Constraints

- When saving a test inventory report to disk, place it in `docs/tests/<module_or_lab>-TEST_INVENTORY.md` using the 7-field header from [`.agents/rules/MD_CONVENTION.md`](MD_CONVENTION.md).
- If the task is inventory-only, do not modify production code or invent tests unless requested.
