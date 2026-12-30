## Summary
Briefly describe the changes and motivation.

## Verification Checklist
- [ ] Builds cleanly with CMake/Ninja targeting `gfx1201` (`cmake --build build -j$(nproc)`)
- [ ] All unit tests pass (`ctest --test-dir build --output-on-failure`)
- [ ] Any new or modified `.hip` kernels verified with `-Rpass-analysis=kernel-resource-usage` (`ScratchSize: 0`, `VGPRs Spill: 0`, `SGPRs Spill: 0`)
- [ ] New first-party files include the Apache-2.0 SPDX copyright header (`third_party/` headers untouched)
- [ ] No hardcoded machine paths in `scripts/` and no raw benchmark tables added to `README.md`

## Performance / Quality Impact (if applicable)
Include before/after throughput (`tok/s`), VRAM footprint, or KL/PPL parity results measured on AMD hardware.
