# Security Policy

`mu` is pre-1.0 research software and does not provide a security guarantee.
The latest commit on the default branch is the supported version.

## Reporting a vulnerability

Please do not open a public issue for a security problem. Use GitHub's private
vulnerability reporting feature on the repository's **Security** tab (or
contact the repository maintainers privately) and include:

- a description of the issue and its impact;
- the affected version/commit and platform;
- minimal reproduction steps or a proof of concept;
- any suggested mitigation.

We will acknowledge reports as soon as practical and coordinate a fix and
disclosure.

## Scope notes

- The runtime generates C source from typed internal IR and invokes the system
  C compiler; it does not use `eval` or `exec` on user input.
- Generated artifacts are cached under `MU_KERNEL_CACHE`; treat that directory
  with normal local-cache trust boundaries.
- Dependencies are intentionally zero at runtime; test and benchmark
  dependencies are development-only.
