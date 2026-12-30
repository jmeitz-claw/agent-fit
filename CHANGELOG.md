# Changelog

## 0.1.4 Lite packaging fix

- The Lite package now physically removes paid-edition code instead of only switching it off with a flag.
- Paid commands print one line, '<command> is available in AgentFit Pro', and exit with code 2.
- Lite keeps check, suggest, matrix, demo, import with static inference, and observe with truncation and context-default reporting.

## 0.1.0 - 2026-12-30

- First build: check, suggest, matrix, demo, import.

## 0.1.1 - 2026-12-30

- Packaging: proprietary LICENSE for paid, Lite generated from paid by build_lite.py, tests in paid sdist, examples inside the package.
- Shared TPM check.
- Refusal detection uses structured provider signals.

## 0.1.4 - 2026-12-30

- `observe` flags calls that stopped at the output cap (`finish_reason` length, `stop_reason` max_tokens), with per-step truncation rate and a recommended minimum max_tokens; `--fail-on truncation` exit 1.
- `observe` reports declared model context next to the effective server context (`--effective-context`, `--declared-context`, or request `num_ctx`).
- CrewAI import reads agents.yaml/tasks.yaml with a built-in safe YAML subset parser when PyYAML is not installed.
- Blank registry fields are listed as unknown in `check`; `matrix` shows UNKNOWN instead of OK when a required capability is blank.
- Starter registry: filled Claude json_output/streaming, Gemini tool_calling/json_output/streaming, qwen2.5:0.5b context and max output from official docs, with sources.
- Behaviour tests for mutation survivors.

## 0.1.3 - 2026-12-30

- Static inference in `import`: prompt-size estimates, implied capabilities and loop settings, each with file:line sources; `check` prints an inferred profile; `--no-infer`.
- New `agentfit observe <trace>`: measured per-step tokens, peak context, 429s and refusals from TraceReplay cassettes, LoopLedger ledgers or OpenAI/Anthropic JSONL; headroom and projected overflow at N x input growth; `--write-workflow`.
- Bundled starter registry of real model families with source URL and retrieval date per value.
- Lite README generation strips paid-only sections.

## 0.1.2 - 2026-12-30

- Added `agentfit import crewai|langgraph|autogen|openai-agents`.
- Fixed false-positive re-route suggestions on workflows without token estimates (found in the open-source benchmark).
- Added behaviour tests for mutation survivors.
