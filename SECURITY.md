# Security

Weave-State reads adapter files with `safetensors` (no pickle) and only imports Python code that
you name yourself in a `suite.yaml` or a `--probe` option. Treat suite files like any other code
you run.

To report a vulnerability, open a private security advisory at
https://github.com/sharkkyyy10/weave-state/security/advisories/new rather than a public issue.
Please include steps to reproduce. You can expect a first reply within a week.
