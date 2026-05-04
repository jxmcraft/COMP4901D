# Documentation Hub

Welcome to the COMP4901D documentation. Start here to find what you need.

## 📌 Quick Navigation

| I want to... | Read this |
|---|---|
| Set up and run my first demo | [GETTING_STARTED.md](GETTING_STARTED.md) |
| Understand how the system works | [ARCHITECTURE.md](ARCHITECTURE.md) |
| Learn concepts and vocabulary | [CONCEPTS.md](CONCEPTS.md) |
| See the grading checklist | [PRD.md](PRD.md#grading-checklist-top-tier-requirements) |
| Get detailed Mel pipeline reference | [mel_pipeline_reference.md](mel_pipeline_reference.md) |
| Get detailed MFCC pipeline reference | [mfcc_pipeline_reference.md](mfcc_pipeline_reference.md) |
| Find what document covers my need | [INDEX.md](INDEX.md) |

---

## 🚀 Start Here (First Time)

**New to the project?** Follow this path:

1. **Setup (30 min):** [GETTING_STARTED.md](GETTING_STARTED.md)
   - Install dependencies
   - Choose your stack (Mel or MFCC)
   - Run your first sample

2. **Learn (30 min):** [CONCEPTS.md](CONCEPTS.md)
   - Understand frameworks (PyTorch, librosa, etc.)
   - Learn key vocabulary (autoencoder, drift, threshold)
   - Suggested hands-on learning order

3. **Deep Dive (1 hour):** [ARCHITECTURE.md](ARCHITECTURE.md)
   - System data flow diagrams
   - Component responsibilities
   - Database schema
   - Drift experiment design

4. **Reference (As needed):** Stack-specific docs
   - [mel_pipeline_reference.md](mel_pipeline_reference.md) — Mel-specific CLI, config, workflow
   - [mfcc_pipeline_reference.md](mfcc_pipeline_reference.md) — MFCC-specific CLI, config, workflow

---

## 📚 Documentation Overview

### Setup & Getting Started
- **[GETTING_STARTED.md](GETTING_STARTED.md)** — Prerequisites, environment setup, first run, demo workflows, Raspberry Pi deployment, troubleshooting

### System Understanding
- **[ARCHITECTURE.md](ARCHITECTURE.md)** — Data flow diagrams, component map, database schema, deployment modes, drift experiments, testing strategy
- **[CONCEPTS.md](CONCEPTS.md)** — Frameworks (PyTorch, librosa, Streamlit), vocabulary (AE, PEM, drift, FAR), learning path, common issues

### Project Specifications
- **[project_description.md](project_description.md)** — Course brief, tier definitions, approaches (Mel vs MFCC), deliverables, evaluation criteria
- **[PRD.md](PRD.md)** — Full product requirements, grading rubric checklist (§6), metrics definitions (§9.1), implementation roadmap

### Stack-Specific References
- **[mel_pipeline_reference.md](mel_pipeline_reference.md)** — Mel pipeline architecture, directory structure, typical workflow, config options, CLI arguments, database schema, drift experiments, troubleshooting
- **[mfcc_pipeline_reference.md](mfcc_pipeline_reference.md)** — MFCC pipeline architecture, directory structure, typical workflow, config options, CLI arguments, database schema, fine-tuning, troubleshooting
- **IMU pipeline documentation (centralized)**: `../IMU_docs/` — IMU pipeline reference and Android app guide

### Navigation
- **[INDEX.md](INDEX.md)** — Document index by use case and topic

---

## 🎯 Use Case Quick Links

### For First-Time Setup
→ Go to [GETTING_STARTED.md](GETTING_STARTED.md)

**Then choose your stack:**
- **Mel Pipeline:** Simpler, faster, recommended for grading → [mel_pipeline_reference.md](mel_pipeline_reference.md)
- **MFCC Pipeline:** More complex, interactive UI → [mfcc_pipeline_reference.md](mfcc_pipeline_reference.md)

### For Grading Preparation
→ Go to [PRD.md](PRD.md#grading-checklist-top-tier-requirements)

**Follow this checklist to ensure your submission meets top-tier criteria:**
1. Two baselines implemented (§1)
2. Drift adaptation working (§2)
3. Static baseline comparison done (§3)
4. Metrics reported (§4)
5. UI dashboard working (§5)
6. Deployment modes tested (§6)
7. Documentation complete (§7)
8. Code quality verified (§8)

### For System Understanding
→ Start with [ARCHITECTURE.md](ARCHITECTURE.md), then [CONCEPTS.md](CONCEPTS.md)

**Key sections:**
- Data flow diagrams (Mel vs MFCC)
- Component responsibilities table
- Database schema
- Drift experiment walkthrough

### For Deploying to Raspberry Pi
→ Go to [GETTING_STARTED.md](GETTING_STARTED.md#raspberry-pi-setup)

**Use Mel pipeline** (simpler, smaller):
→ [mel_pipeline_reference.md](mel_pipeline_reference.md)

### For Extending or Modifying Code
→ Read [ARCHITECTURE.md](ARCHITECTURE.md#testing-strategy)

**Then reference:**
- Your chosen stack's reference doc (Mel or MFCC)
- [CONCEPTS.md](CONCEPTS.md) for debugging tips

---

## 📖 How to Read This Documentation

**If you have 5 minutes:**
- Read the [README.md](../README.md) at project root

**If you have 30 minutes:**
- [GETTING_STARTED.md](GETTING_STARTED.md) § 1-2 (setup only)

**If you have 1 hour:**
- [GETTING_STARTED.md](GETTING_STARTED.md) (full setup + first run)
- [CONCEPTS.md](CONCEPTS.md) (vocabulary)

**If you have 2 hours:**
- [GETTING_STARTED.md](GETTING_STARTED.md) (setup)
- [CONCEPTS.md](CONCEPTS.md) (learn)
- [ARCHITECTURE.md](ARCHITECTURE.md) (understand design)

**If you have 4+ hours:**
- Full path above, plus:
- Stack-specific reference ([mel_pipeline_reference.md](mel_pipeline_reference.md) or [mfcc_pipeline_reference.md](mfcc_pipeline_reference.md))
- [PRD.md](PRD.md) (grading requirements)

---

## 🔍 Search by Topic

| Topic | Document | Section |
|-------|----------|---------|
| Environment setup | [GETTING_STARTED.md](GETTING_STARTED.md) | § 1-2 |
| Dependency installation | [GETTING_STARTED.md](GETTING_STARTED.md) | § 2 |
| Mel pipeline quickstart | [GETTING_STARTED.md](GETTING_STARTED.md) | § 3 |
| MFCC pipeline quickstart | [GETTING_STARTED.md](GETTING_STARTED.md) | § 4 |
| Drift experiments | [ARCHITECTURE.md](ARCHITECTURE.md) | § Drift Experiments |
| Database schema | [ARCHITECTURE.md](ARCHITECTURE.md) | § Database Schema |
| Component roles | [ARCHITECTURE.md](ARCHITECTURE.md) | § Component Responsibilities |
| Key concepts | [CONCEPTS.md](CONCEPTS.md) | § 1-2 |
| Learning path | [CONCEPTS.md](CONCEPTS.md) | § 5-6 |
| Debugging tips | [CONCEPTS.md](CONCEPTS.md) | § 7 |
| Mel CLI options | [mel_pipeline_reference.md](mel_pipeline_reference.md) | § CLI Options |
| MFCC CLI options | [mfcc_pipeline_reference.md](mfcc_pipeline_reference.md) | § CLI Arguments |
| Grading checklist | [PRD.md](PRD.md) | § Grading Checklist |
| Metrics definitions | [PRD.md](PRD.md) | § Metrics Catalogue |
| Project brief | [project_description.md](project_description.md) | § Project Overview |
| Tier definitions | [project_description.md](project_description.md) | § Grading Tier System |

---

## 📞 Still Have Questions?

1. **Check [INDEX.md](INDEX.md)** — Find documents by use case or topic
2. **Search [CONCEPTS.md](CONCEPTS.md)** — Look up terminology and debugging tips
3. **Reference [ARCHITECTURE.md](ARCHITECTURE.md)** — Understand system design details
4. **Check the [PRD.md](PRD.md)** — Review requirements and metrics definitions

---

**Last updated:** April 2026  
**Documentation status:** Complete  
**All core documents:** ✅ Present and linked

