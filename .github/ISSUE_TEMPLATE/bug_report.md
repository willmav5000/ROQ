---
name: Bug Report
about: Report a crash, numerical/quality issue, or performance regression on AMD ROCm/HIP hardware
title: "[Bug]: "
labels: bug
---

## Summary
A clear, concise description of the issue.

## Hardware & Environment
- **GPU(s)**: (e.g., `2× AMD Radeon AI PRO R9700 (gfx1201)`)
- **ROCm Version**: (e.g., `ROCm 7.14`)
- **OS / Kernel**: (output of `uname -a`)
- **ROQ Commit**: (output of `git rev-parse --short HEAD`)

## Model & Command
- **Architecture / Model / Tier**: (e.g., `mistral5` / `nemochonk-nano-95b-max.roq`)
- **Exact Command Line**:
```bash
./build/roq-serve ...
```

## Observed Behavior & Logs
Paste error messages, stack traces, `/health` output, or sample incorrect output.

## Expected Behavior
What you expected to happen.

## Additional Checks
- [ ] Reproduced with `ROQ_GRAPH=0` (if applicable)
- [ ] `ctest --test-dir build --output-on-failure` output attached (if build/kernel issue)
