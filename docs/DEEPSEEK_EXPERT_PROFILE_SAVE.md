# DeepSeek-V4.1 Persistent Learned Expert Routing (`--expert-profile-save`)

This branch extends **Basalt-Ampere** (`v0.11.0-ampere.2`, `sm_86`) so **DeepSeek-V4.1** Mixture-of-Experts (MoE) models natively support learned expert-profile persistence (`--expert-profile-save` and `--expert-profile-save-every`), previously wired only for Qwen4 / Flash-Next models.

## Problem

When serving large MoE models such as **DeepSeek-V4.1-Flash** across multi-GPU consumer workstations (e.g., `3× 24 GB` Ampere GPUs with host RAM + NVMe spillover), cold restarts fall back to routing-order / reactive LRU expert placement. Until thousands of tokens warm up each layer's routing table, cold experts repeatedly trigger PCIe/NVMe spills, depressing early VRAM hit rates and decode throughput.

## What Changed

| Area | Files | Summary |
| :--- | :--- | :--- |
| **CLI / Schema / Server Config** | `data/flags.toml`, `include/basalt/model/flag_table.inc`, `docs/configuration/*`, `serve/config.py` | Enabled `--expert-profile-save` and `--expert-profile-save-every` for `deepseek41`, regenerated flag tables, and added `"expert-profile"` / `"expert-profile-save"` to `serve/config.py` `ENGINE_PATHS` so relative paths resolve consistently from `basalt_config.json`. |
| **Shared Options & Adapter Plumbing** | `include/basalt/program/options.hpp`, `include/basalt/model/adapter.hpp`, `include/basalt/models/qwen4exp/options.hpp`, `src/program/generate/adapter.cpp` | Promoted `expert_profile_save` and `expert_profile_save_every` into shared adapter options (removing shadowed per-model duplicates) so both `qwen4exp` and `deepseek41` share one code path. |
| **Expert Tier Persistence** | `include/basalt/core/expert_tier.hpp`, `src/core/expert_tier.cpp`, `src/core/expert_tier_lookup.cpp`, `src/core/expert_tier_ram.cpp` | Exposed learned routing frequency accounting and atomic `.prof` serialization/reload (`20`-byte header + `8 * n_layers * n_expert` payload) for DeepSeek's tiered VRAM / pinned-RAM / NVMe expert pool. |
| **DeepSeek-V4.1 Runtime Hooks** | `src/models/deepseek41/{adapter.cpp,model.hpp,model.cpp,session_internal.hpp}` | Wired periodic background checkpointing (every `N` minutes) and clean `QUIT` shutdown flushing into the DeepSeek-V4.1 model lifecycle. |

> **Deployment tip (`systemd`):** Set `KillMode=mixed` in the user service unit so `SIGTERM` reaches the Python `serve.server` supervisor first, letting it dispatch a graceful `QUIT` to `bin/basalt` and flush the latest learned `.prof` file cleanly on restart or reboot.

## Verification & Benchmarks

### Automated Tests (`CTest`, `sm_86`, CUDA `13.2.86`)
All `7/7` targeted engine and flag tests pass cleanly:
- `expert_support_test`
- `expert_profile_save_test`
- `flag_rules_test`
- `shipped_profiles_test`
- `version_flag_test`
- `list_flags_test`
- `flag_table_test`

### Measured Multi-GPU Impact (`3× RTX 3090`, 72 GB VRAM, `DeepSeek-V4.1-Flash` IQ2_XXS)

| Metric | Baseline (`v0.7.2`, no `.prof`) | Patched (`v0.11.0-ampere.2` + learned `.prof`) | Delta |
| :--- | :---: | :---: | :---: |
| **Pinned Host RAM Tier** | `78.8 GiB` | `85.6 GiB` | `+6.8 GiB` hot experts in RAM |
| **NVMe / SSD Spilled Experts** | `2,480` | `1,760` | **`-720` SSD experts** |
| **Cold-Boot 350-tok Coding Probe** | `50.0 tok/s` (`60.6%` VRAM hit) | `57.4 tok/s` (`76.7%` VRAM hit, `0.2%` SSD) | **`+14.8%` speed, `+16.1 pp` hit rate** |
| **Live 24k-Context Sessions** | ~`50–55 tok/s` | **`60–70+ tok/s` (`79.7%` VRAM hit)** | Sustained speedup across restarts |
| **Saved Profile Artifact** | N/A | `122,900 B` (`5.87M+` lookups tracked) | Verified stop/start reload round-trip |

## Example Configuration (`basalt_config.json`)

```json
{
  "alias": "deepseek-v4.1-flash",
  "model": "models/DeepSeek-V4.1-Flash.basalt",
  "gpu": "all",
  "gpu-mode": "peer",
  "spec": 6,
  "draft-experts": 32,
  "expert-profile-save": "models/deepseek41_learned.prof",
  "expert-profile-save-every": 10
}
```
