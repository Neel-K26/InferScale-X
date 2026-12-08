# RMSNorm and AITER in the session 1 server logs (extracted from server_<launch>.log)

The priority list is the order of preference vLLM printed after applying platform defaults. These lines do not
show which kernel ran on any particular call.

| launch | IR op priority printed by vLLM | AITER modules whose import was logged |
|---|---|---|
| aiter_off | `rms_norm=['native'], fused_add_rms_norm=['native']` | none |
| aiter_on | `rms_norm=['aiter', 'native'], fused_add_rms_norm=['aiter', 'native']` | module_aiter_core, module_rmsnorm_quant |
| aiter_rev_off | `rms_norm=['native'], fused_add_rms_norm=['native']` | none |
| aiter_rev_on | `rms_norm=['aiter', 'native'], fused_add_rms_norm=['aiter', 'native']` | module_aiter_core, module_rmsnorm_quant |
| baseline | `rms_norm=['native'], fused_add_rms_norm=['native']` | none |
