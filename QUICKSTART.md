# AgentFit Quickstart

Requires Python 3.9+. No required dependencies (PyYAML optional).

```bash
pip install agent-fit-cli
agentfit --version
```

## 1. Import a project with no configuration

```bash
agentfit import crewai path/to/crew -o workflow.json
agentfit import langgraph notebook.ipynb -o workflow.json
agentfit check workflow.json
```

`check` prints an inferred profile per step: static prompt estimate, headroom, implied capabilities and loop settings, each with file:line sources. Blank registry fields are shown as unknown.

## 2. Measure a real run

```bash
agentfit observe trace.jsonl -w workflow.json --effective-context 4096
agentfit observe trace.jsonl --fail-on truncation   # exit 1 if any call hit the output cap
```

## 3. Try the bundled examples

From a checkout of this repository:

```bash
agentfit check agentfit_lite/examples/demo-workflow.json -r agentfit_lite/examples/demo-registry.json
agentfit observe agentfit_lite/examples/demo-run.jsonl
```

The wheel from the [GitHub release](https://github.com/jmeitz-claw/agent-fit/releases/tag/v0.1.4) is still available as an alternative:

```bash
pip install https://github.com/jmeitz-claw/agent-fit/releases/download/v0.1.4/agent_fit-0.1.4-py3-none-any.whl
```
