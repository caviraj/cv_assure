# AGENTS.md — Offline Computer Vision Security & Assurance Framework

## Project State
- **Status:** Greenfield (No code has been written yet).
- **Mode:** Multi-agent orchestration via OpenCode.
- **Architecture:** Modular Python Core Engine + Headless CLI + Local FastAPI/React Dashboard (100% Offline / Air-Gapped).

---

## Target Repository File Structure

```text
cv-assurance/
├── AGENTS.md                           # Master orchestrator & subagent routing (this file)
├── .opencode/
│   └── agent/
│       ├── agent_01_core_adapters.md   # Wave 1: Schemas, COCO/YOLO adapters, ModelWrapper
│       ├── agent_02_data_shift.md      # Wave 2: Training-Data Integrity & Distribution Shift
│       ├── agent_03_model_integrity.md # Wave 2: Model Integrity (White-box / Black-box)
│       ├── agent_04_crypto_governance.md # Wave 2: Ed25519 Provenance & Audit Log
│       ├── agent_05_cli_dashboard.md   # Wave 3: Typer CLI + Local FastAPI/React UI
│       └── agent_06_redteam_qa.md      # Wave 3: Red-Team Attack Simulator & Pytest Suite
├── pyproject.toml
├── cv_assure/
│   ├── __init__.py
│   ├── core/
│   │   ├── __init__.py
│   │   ├── config.py
│   │   ├── schemas.py
│   │   ├── datasets.py
│   │   └── models.py
│   ├── modules/
│   │   ├── __init__.py
│   │   ├── data_integrity.py
│   │   ├── dist_shift.py
│   │   ├── model_integrity.py
│   │   ├── provenance.py
│   │   └── governance.py
│   └── cli.py
├── backend/
│   ├── main.py
│   └── routes.py
├── frontend/                           # React + TypeScript + Tailwind (Vite, 100% offline bundle)
├── redteam/
│   ├── __init__.py
│   ├── generate_synthetic_dataset.py
│   ├── inject_trigger.py
│   ├── inject_label_flip.py
│   ├── inject_duplicates_ood.py
│   ├── inject_model_swap.py
│   ├── inject_log_tamper.py
│   └── run_benchmark.py
└── tests/
    ├── test_end_to_end.py
    ├── test_crypto_provenance.py
    └── test_blackbox_fallback.py
```

---

## Subagent Directory & Routing (`.opencode/agent/`)

Delegate tasks strictly to the corresponding subagent prompt file based on the current execution wave:

| Wave | Subagent | Prompt File Path | Responsibility |
| :--- | :--- | :--- | :--- |
| **Wave 1** | **Agent 1: Core & Adapters** | `.opencode/agent/agent_01_core_adapters.md` | `pyproject.toml`, Pydantic schemas, COCO/YOLO parsers, PyTorch/ONNX `ModelWrapper`. |
| **Wave 2** | **Agent 2: Data & Shift** | `.opencode/agent/agent_02_data_shift.md` | Trigger/flip/dupe/OOD detection, source-level risk, operational drift vs. manipulation. |
| **Wave 2** | **Agent 3: Model Integrity** | `.opencode/agent/agent_03_model_integrity.md` | SHA-256 substitution check, white-box trigger/stats, black-box fingerprinting & STRIP fallback. |
| **Wave 2** | **Agent 4: Crypto & Governance** | `.opencode/agent/agent_04_crypto_governance.md` | Ed25519 inference signing/anti-replay, hash-chained `.jsonl` audit trail, report builder. |
| **Wave 3** | **Agent 5: CLI & Dashboard** | `.opencode/agent/agent_05_cli_dashboard.md` | `cv-assure` Typer CLI, localhost FastAPI backend, offline React/Tailwind dashboard. |
| **Wave 3** | **Agent 6: Red-Team & QA** | `.opencode/agent/agent_06_redteam_qa.md` | Deterministic attack injectors (`redteam/`) and offline `pytest` verification suite (`tests/`). |

---

## Orchestration Rules

1. **Sequential Gate (Wave 1 First):** Do **not** launch Wave 2 or Wave 3 until `.opencode/agent/agent_01_core_adapters.md` has completed and `cv_assure/core/schemas.py` is finalized.
2. **Parallel Execution:**
   - Once Wave 1 is complete, run **Agent 2, Agent 3, and Agent 4** in parallel.
   - Once Wave 2 is complete, run **Agent 5 and Agent 6** in parallel.
3. **Strict File Ownership:** Each subagent may **only** create or edit files listed in its own `.opencode/agent/*.md` file.
4. **100% Offline Constraint:** No runtime internet calls, no external APIs, no CDN links, and no auto-downloading model weights.
5. **Hardware Constraint:** All modules must run smoothly on CPU-only local machines (8 GB RAM) using batched/streaming execution (`batch_size=16`).
