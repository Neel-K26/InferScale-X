# InferScale-X rules
- Independent inference engine. Never use Hugging Face's full model forward as our implementation; HF is a reference for tests only.
- One subsystem at a time. Propose the design (shapes, data flow, edge cases) before writing code.
- Every module ships with tests. Compare against an independent reference (float64 or HF), with stated tolerances. No self-referential tests.
- Owner writes core modules (attention, RoPE, RMSNorm, KV cache, block allocator). Claude reviews, writes adversarial tests, and builds scaffolding, scripts and plots.
- No large unreviewed code batches. Small commits per milestone.
- Label every benchmark with exact hardware and software versions. No fabricated numbers.
Implement only what the approved design states. No extra validation categories, no extra experiments. Test files stay proportionate: about 150 lines per module. Never write owner modules.
