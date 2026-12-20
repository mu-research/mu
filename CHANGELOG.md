# Changelog

All notable changes to `mu` are documented here. The project is pre-1.0 and
the API may change without a deprecation cycle.

## Unreleased

- Region IR is the single execution IR for composed and fused groups.
- Fused attention and LayerNorm regions run through the region route.
- Legacy Kernel lowering and second backend surface removed.
- Fused regions participate in replay caching and compile sessions.
- Empty-output regions compile instead of falling back to the interpreter.
- Added macOS CI, package smoke testing, and contributor documentation.
