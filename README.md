# AgentFit Lite

[![PyPI](https://img.shields.io/pypi/v/agent-fit-cli.svg)](https://pypi.org/project/agent-fit-cli/)

Catch multi-agent, multi-model mismatches before the run: a step that needs vision on a model without it, input near or over the context window, a handoff that is too big for the next model, missing tool permissions, and projected or shared rate limits.

Free and MIT licensed. Runs locally on Python 3.9+ with no required dependencies (PyYAML is optional; JSON always works).

## Install

```bash
pip install agent-fit-cli
```

Available on [PyPI as agent-fit-cli](https://pypi.org/project/agent-fit-cli/).

Alternatively, install the wheel from the [GitHub release](https://github.com/jmeitz-claw/agent-fit/releases/tag/v0.1.4):

```bash
pip install https://github.com/jmeitz-claw/agent-fit/releases/download/v0.1.4/agent_fit-0.1.4-py3-none-any.whl
```

## Quickstart

```bash
agentfit demo
agentfit check workflow.json -r registry.json
agentfit suggest workflow.json -r registry.json
agentfit matrix workflow.json -r registry.json --format markdown
```

## Inputs

- **Registry** ([registry.example.yaml](agentfit_lite/examples/registry.example.yaml) / [registry.example.json](agentfit_lite/examples/registry.example.json)): per model context window, max output, tool calling, JSON output, vision, streaming, RPM/TPM, cost per million tokens, local/remote, and declared declined policy categories. Every number is an *example default, verify with your provider*; blank means unknown and is reported as unverified.
- **Workflow**: `steps` with `id`, `model`, `requires`, `estimated_input_tokens` or `sample_file`, `estimated_output_tokens`, `tools`, `permissions`, `projected_rpm`, `rate_group`, `policy_category`, `task_is_benign`; optional `edges` (handoffs; default is a chain in listed order) and `rate_groups`.

## Output

Findings carry a severity (info, low, medium, high, critical). A fitness score (0-100) names the weakest step and why.

## Policy

AgentFit only suggests legitimate fixes: chunk or summarize input, re-route to a model that meets every requirement, add a fallback, add backoff and concurrency caps, narrow or add tool permissions, and for a refusal on a benign task clarify purpose, context and scope or use another model. A refusal on disallowed content is reported as "policy boundary: do not route around".

## Import

```bash
agentfit import crewai path/to/crew -o workflow.json
agentfit import langgraph notebook.ipynb -o workflow.json
agentfit import autogen sample.py -o workflow.json
agentfit import openai-agents examples/routing.py -o workflow.json
```

Best effort: models, tools and handoffs are read from code/config, and anything inferred is listed in each step's `inferred` field.

## Static inference (no configuration)

`agentfit import` estimates each step's static prompt size (chars/4 of instruction, template, role/goal/backstory, system prompt and task text, plus a rough framework overhead), infers implied capabilities (tool calling when a step has tools, JSON output for structured/Pydantic output, vision when image handling appears) and loop settings (CrewAI `max_iter`, LangGraph `recursion_limit`). Every inferred value lists its `file:line` source. `agentfit check` prints this inferred profile with static headroom even when a project declares nothing. Runtime inputs (user text, tool results, history) are not included; measure them with `observe`. Use `--no-infer` to skip.

## Observe: measure a real run

```bash
agentfit observe trace.jsonl
agentfit observe cassette.json -w workflow.json -r registry.json --growth 2 --write-workflow measured.json
```

Reads TraceReplay cassettes, LoopLedger ledgers, or OpenAI/Anthropic-style JSONL logs. Reports per-step prompt and completion tokens, peak context use, 429s and refusals. With a workflow it fills measured token counts, reports headroom as a percentage of each model's context window, and projects whether the step overflows if the input grows by `--growth` (default 2x).

## Starter registry

With no `-r`, AgentFit uses a bundled starter registry of real model families. Each value records its official provider docs URL and retrieval date; values that could not be sourced are left blank (unknown).

## Upgrade

Get the paid edition, **AgentFit Pro**, on [Gumroad](https://meitzcraft7.gumroad.com/l/zerhid).
