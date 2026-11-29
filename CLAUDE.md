# InferScale-X rules
- Independent inference engine. Never use Hugging Face's full model forward as our implementation; HF is a reference for tests only.
- One subsystem at a time. Propose the design (shapes, data flow, edge cases) before writing code.
- Every module ships with tests. Compare against an independent reference (float64 or HF), with stated tolerances. No self-referential tests.
- Claude Code writes the modules, one at a time, against the approved design and tests.
- For every module, also produce: (1) `docs/walkthrough/NN_<module>.md`, a line-by-line walkthrough explaining each line and why, with tensor shapes; (2) a script in `docs/visuals/` that saves a clear matplotlib figure of the module's idea (e.g. RoPE rotation, or the causal mask with a cache offset).
- No large unreviewed code batches. Small commits per milestone.
- Label every benchmark with exact hardware and software versions. No fabricated numbers.
- Never load real model weights or run slow tests on this laptop. Heavy runs happen only in the cloud, when the owner runs them. Never run commands that could exhaust disk or memory.
Implement only what the approved design states. No extra validation categories, no extra experiments. Test files stay proportionate: about 150 lines per module.
