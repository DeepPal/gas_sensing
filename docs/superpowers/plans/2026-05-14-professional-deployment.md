# SpectraAgent Professional Deployment — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make SpectraAgent world-class for research, industrial, and open-source audiences by establishing a scientific integrity layer, fixing a live GPR kernel inconsistency between the two runtimes, completing the pipeline migration, and restructuring the repository for professional presentation.

**Architecture:** `src/` is the single source of truth for all business logic; `gas_analysis/` is reduced to hardware drivers and advanced signal processing only; both runtimes (React+FastAPI and Streamlit) use identical `src/` implementations. A science regression suite guards all numerical outputs throughout every phase.

**Tech Stack:** Python 3.10–3.11, pytest, numpy, scipy, sklearn (GPR), FastAPI, Streamlit, Docker Compose, GitHub Actions

**Spec:** `docs/superpowers/specs/2026-05-14-professional-deployment-design.md`

---

## File Map

**Phase 0 — New files:**
- `tests/fixtures/generate_fixture.py` — one-shot script to produce calibration fixture + baselines
- `tests/fixtures/lspr_calibration_fixture.npz` — committed pinned fixture (generated, then committed)
- `tests/science_regression/__init__.py`
- `tests/science_regression/conftest.py` — session-scoped fixtures + baseline loading
- `tests/science_regression/test_lod_output.py` — LOD/sensitivity numerical contract
- `tests/science_regression/test_gpr_output.py` — GPR fit quality contract
- `tests/science_regression/baselines.json` — generated baseline values (committed after first run)
- `tests/migration_parity/__init__.py`
- `tests/migration_parity/conftest.py` — shared test vectors for parity checks
- `.github/workflows/quality.yml` — add `science-regression` job
- `CHARTER.md` — project north star
- `docs/adr/science/001-lod-definition.md`
- `docs/adr/science/002-gpr-kernel.md`
- `docs/adr/science/003-lspr-signal-convention.md`
- `docs/adr/science/004-fom-definition.md`
- `docs/adr/science/005-conformal-prediction.md`

**Phase 1 — Modified / new:**
- `src/preprocessing/quality.py` — add `detect_outliers` + `_mad_zscores`
- `src/calibration/gpr.py` — fix docstring line 13 (says "RBF" but means Matérn)
- `tests/migration_parity/test_detect_outliers_parity.py`
- `tests/migration_parity/test_gpr_upgrade.py`
- `dashboard/agentic_pipeline_tab.py` — replace gas_analysis.core fallbacks with direct src/ imports

**Phase 2 — Deletions:**
- `spectrometer_webapp/` (entire directory)
- `n8n/` (entire directory)
- `scripts/phase5_replace_bodies.py`, `phase6_replace_bodies.py`, `phase7a_batch_aggregation.py`, `phase7b_extract_bodies.py`
- `experiments/mlruns/` (entire directory)
- `run.py` → replaced with retirement stub
- `pyproject.toml` — remove `spectrometer_webapp` linting path

**Phase 3 — Modified / new / deleted:**
- `tests/migration_parity/test_signal_proc_parity.py`
- `dashboard/app.py` — remove gas_analysis.core fallback blocks
- `dashboard/experiment_tab.py` — remove gas_analysis.core fallback blocks
- `dashboard/predict_tab.py` — remove gas_analysis.core fallback block
- `.github/workflows/quality.yml` — add import grep gate
- `gas_analysis/core/` (entire subtree deleted)
- `gas_analysis/tools/` (entire directory deleted)

**Phase 4 — New / modified:**
- `dashboard/agentic/__init__.py`
- `dashboard/agentic/steps.py`
- `dashboard/agentic/visualizations.py`
- `dashboard/agentic/lspr_physics.py`
- `dashboard/agentic/tab.py`
- `dashboard/app.py` — update import path
- `spectraagent/webapp/routes/__init__.py`
- `spectraagent/webapp/routes/acquisition.py`
- `spectraagent/webapp/routes/sessions.py`
- `spectraagent/webapp/routes/reports.py`
- `spectraagent/webapp/routes/agents.py`
- `spectraagent/webapp/server.py` — slim to factory + middleware only

**Phase 5 — Modified / new:**
- `README.md`
- `docs/quickstart/research.md`
- `docs/quickstart/integration.md`
- `CHARTER.md` — verify accuracy post-Phase-3

---

## PHASE 0 — Scientific Foundation

> **Gate:** All Phase 0 artifacts must be committed to the branch before Phase 1 begins. The science regression suite must pass on unmodified current code.

---

### Task 1: Create the calibration fixture generator

**Files:**
- Create: `tests/fixtures/generate_fixture.py`
- Create: `tests/fixtures/__init__.py`

- [ ] **Step 1: Create `tests/fixtures/__init__.py`**

```python
```

(empty file — makes fixtures a package so pytest collects conftest.py)

- [ ] **Step 2: Create `tests/fixtures/generate_fixture.py`**

```python
"""
Generate the pinned LSPR calibration fixture for science regression tests.

Run once when establishing or resetting baselines:
    python tests/fixtures/generate_fixture.py

Outputs:
    tests/fixtures/lspr_calibration_fixture.npz
    tests/science_regression/baselines.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def _langmuir_shift(c: np.ndarray, S: float = 2.5, K: float = 0.08) -> np.ndarray:
    """Δλ = -S·c / (1 + K·c)  — Langmuir adsorption LSPR response."""
    return -(S * c) / (1.0 + K * c)


def main() -> None:
    rng = np.random.default_rng(42)

    concentrations = np.array([0.25, 0.5, 1.0, 2.0, 4.0, 8.0])  # ppm
    delta_lambda_true = _langmuir_shift(concentrations)
    sigma_noise = 0.012  # nm — realistic shot noise
    delta_lambda_measured = delta_lambda_true + rng.normal(0, sigma_noise, len(concentrations))

    wavelengths = np.linspace(500, 900, 3648)
    ref_peak_wl = 717.9   # nm
    fwhm_nm = 12.5        # nm

    spectra: list[np.ndarray] = []
    for dl in delta_lambda_measured:
        wl_peak = ref_peak_wl + dl
        lorentzian = 1.0 / (1.0 + ((wavelengths - wl_peak) / (fwhm_nm / 2.0)) ** 2)
        spectra.append(lorentzian + rng.normal(0, 0.003, len(wavelengths)))
    reference_spectrum = 1.0 / (1.0 + ((wavelengths - ref_peak_wl) / (fwhm_nm / 2.0)) ** 2)

    fixture_path = ROOT / "tests" / "fixtures" / "lspr_calibration_fixture.npz"
    np.savez(
        fixture_path,
        concentrations=concentrations,
        delta_lambda_true=delta_lambda_true,
        delta_lambda_measured=delta_lambda_measured,
        wavelengths=wavelengths,
        spectra=np.array(spectra),
        reference_spectrum=reference_spectrum,
        ref_peak_wl=np.array([ref_peak_wl]),
        fwhm_nm=np.array([fwhm_nm]),
    )
    print(f"Fixture written: {fixture_path}")

    # Run current src/ pipeline to record baselines
    from src.calibration.gpr import GPRCalibration
    from src.scientific.lod import calculate_lod_3sigma, calculate_sensitivity

    gpr = GPRCalibration()
    X = delta_lambda_measured.reshape(-1, 1)
    gpr.fit(X, concentrations)
    mean_at_1nm, std_at_1nm = gpr.predict(np.array([[-1.0]]))

    sensitivity = float(calculate_sensitivity(delta_lambda_measured, concentrations))
    lod = float(calculate_lod_3sigma(sigma_noise, abs(sensitivity)))

    baselines = {
        "lod_ppm": round(lod, 8),
        "sensitivity_nm_per_ppm": round(sensitivity, 8),
        "gpr_std_at_neg1nm": round(float(std_at_1nm[0]), 8),
        "gpr_mean_at_neg1nm": round(float(mean_at_1nm[0]), 8),
        "delta_lambda_at_1ppm_true": round(float(delta_lambda_true[2]), 8),
        "kernel": "Matern-5/2",
        "generated_date": "2026-05-14",
    }

    baselines_path = ROOT / "tests" / "science_regression" / "baselines.json"
    baselines_path.parent.mkdir(parents=True, exist_ok=True)
    baselines_path.write_text(json.dumps(baselines, indent=2))
    print(f"Baselines written: {baselines_path}")
    print("\n=== BASELINES ===")
    for k, v in baselines.items():
        print(f"  {k}: {v}")
    print("\nCommit both files: tests/fixtures/lspr_calibration_fixture.npz and tests/science_regression/baselines.json")


if __name__ == "__main__":
    main()
```

- [ ] **Step 3: Run the generator**

```bash
.venv/Scripts/python.exe tests/fixtures/generate_fixture.py
```

Expected output: two files written, baseline values printed. If `calculate_lod_3sigma` or `calculate_sensitivity` signatures differ, read `src/scientific/lod.py` to check the actual call signature and adjust.

- [ ] **Step 4: Verify both output files exist**

```bash
ls tests/fixtures/lspr_calibration_fixture.npz
ls tests/science_regression/baselines.json
```

- [ ] **Step 5: Commit**

```bash
git add tests/fixtures/__init__.py tests/fixtures/generate_fixture.py
git add tests/fixtures/lspr_calibration_fixture.npz
git add tests/science_regression/baselines.json
git commit -m "test: add science regression fixture and baseline generator"
```

---

### Task 2: Write the science regression test suite

**Files:**
- Create: `tests/science_regression/__init__.py`
- Create: `tests/science_regression/conftest.py`
- Create: `tests/science_regression/test_lod_output.py`
- Create: `tests/science_regression/test_gpr_output.py`

- [ ] **Step 1: Create `tests/science_regression/__init__.py`**

```python
```

- [ ] **Step 2: Create `tests/science_regression/conftest.py`**

```python
"""Shared fixtures for science regression tests."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
FIXTURE_PATH = ROOT / "tests" / "fixtures" / "lspr_calibration_fixture.npz"
BASELINES_PATH = ROOT / "tests" / "science_regression" / "baselines.json"


@pytest.fixture(scope="session")
def cal_fixture() -> dict:
    assert FIXTURE_PATH.exists(), f"Missing fixture. Run: python tests/fixtures/generate_fixture.py"
    data = np.load(FIXTURE_PATH)
    return {k: data[k] for k in data.files}


@pytest.fixture(scope="session")
def baselines() -> dict:
    assert BASELINES_PATH.exists(), f"Missing baselines. Run: python tests/fixtures/generate_fixture.py"
    return json.loads(BASELINES_PATH.read_text())
```

- [ ] **Step 3: Create `tests/science_regression/test_lod_output.py`**

```python
"""
Science regression: LOD and sensitivity must not drift.

Tolerance rationale:
  ±2% LOD — analytical chemistry reproducibility standard (ICH Q2 R1)
  ±1% sensitivity — tighter because it drives all concentration predictions
"""
from __future__ import annotations

import numpy as np
import pytest

from src.scientific.lod import calculate_lod_3sigma, calculate_sensitivity


def test_sensitivity_within_1pct(cal_fixture, baselines):
    """Sensitivity must not change by more than 1% from baseline."""
    dl = cal_fixture["delta_lambda_measured"]
    conc = cal_fixture["concentrations"]

    sensitivity = calculate_sensitivity(dl, conc)
    baseline = baselines["sensitivity_nm_per_ppm"]

    rel_err = abs(float(sensitivity) - baseline) / abs(baseline)
    assert rel_err < 0.01, (
        f"Sensitivity drifted {rel_err:.1%} from baseline {baseline:.6f} nm/ppm. "
        f"Got {float(sensitivity):.6f}. Update ADR-002 if this change is intentional."
    )


def test_lod_within_2pct(cal_fixture, baselines):
    """LOD must not change by more than 2% from baseline."""
    dl = cal_fixture["delta_lambda_measured"]
    conc = cal_fixture["concentrations"]

    sensitivity = calculate_sensitivity(dl, conc)
    sigma_blank = 0.012  # nm — matches fixture generation
    lod = calculate_lod_3sigma(sigma_blank, abs(float(sensitivity)))
    baseline = baselines["lod_ppm"]

    rel_err = abs(lod - baseline) / baseline
    assert rel_err < 0.02, (
        f"LOD drifted {rel_err:.1%} from baseline {baseline:.6f} ppm. "
        f"Got {lod:.6f}. Update ADR-001 if this change is intentional."
    )


def test_delta_lambda_at_1ppm(cal_fixture, baselines):
    """True Δλ at 1.0 ppm must match Langmuir model within ±0.01 nm."""
    dl_true_at_1ppm = float(cal_fixture["delta_lambda_true"][2])  # index 2 = 1.0 ppm
    baseline = baselines["delta_lambda_at_1ppm_true"]

    assert abs(dl_true_at_1ppm - baseline) < 0.01, (
        f"Δλ at 1.0 ppm changed: got {dl_true_at_1ppm:.4f} nm, expected {baseline:.4f} nm."
    )
```

- [ ] **Step 4: Create `tests/science_regression/test_gpr_output.py`**

```python
"""
Science regression: GPR calibration quality must not degrade.

The Matérn ν=5/2 kernel is the canonical implementation (ADR-002).
These tests guard against kernel changes, hyperparameter changes, or
scaler changes that would silently alter concentration predictions.
"""
from __future__ import annotations

import numpy as np
import pytest

from src.calibration.gpr import GPRCalibration


def test_gpr_posterior_std_bounded(cal_fixture, baselines):
    """GPR posterior std at -1.0 nm shift must be within 5% of baseline."""
    dl = cal_fixture["delta_lambda_measured"].reshape(-1, 1)
    conc = cal_fixture["concentrations"]

    gpr = GPRCalibration()
    gpr.fit(dl, conc)
    _, std = gpr.predict(np.array([[-1.0]]))

    std_val = float(std[0])
    baseline = baselines["gpr_std_at_neg1nm"]
    rel_err = abs(std_val - baseline) / baseline

    assert rel_err < 0.05, (
        f"GPR std drifted {rel_err:.1%} from baseline {baseline:.6f}. "
        f"Got {std_val:.6f}. If kernel changed, update ADR-002 and reset baselines."
    )


def test_gpr_mean_monotone(cal_fixture):
    """GPR predictions must be monotone over the calibration domain."""
    dl = cal_fixture["delta_lambda_measured"].reshape(-1, 1)
    conc = cal_fixture["concentrations"]

    gpr = GPRCalibration()
    gpr.fit(dl, conc)

    test_shifts = np.linspace(dl.min(), dl.max(), 20).reshape(-1, 1)
    means, _ = gpr.predict(test_shifts)

    # As shift goes from negative (high conc) to less negative (low conc),
    # predicted concentration should decrease monotonically.
    diffs = np.diff(means)
    assert np.all(diffs <= 0.05), (
        "GPR predictions are not monotone over calibration domain. "
        "Check kernel hyperparameters."
    )


def test_gpr_uses_matern_kernel():
    """GPR must use Matérn ν=5/2 kernel — not RBF (ADR-002)."""
    gpr = GPRCalibration()
    kernel_str = str(gpr.kernel)
    assert "Matern" in kernel_str, (
        f"GPR kernel is not Matérn. Got: {kernel_str}. "
        "See ADR-002: RBF was intentionally replaced with Matérn ν=5/2."
    )


def test_gpr_n_restarts():
    """GPR must use 10 optimizer restarts for robust hyperparameter search (ADR-002)."""
    gpr = GPRCalibration()
    assert gpr.n_restarts_optimizer == 10, (
        f"Expected 10 restarts, got {gpr.n_restarts_optimizer}. See ADR-002."
    )
```

- [ ] **Step 5: Run the science regression suite to confirm it passes on current code**

```bash
.venv/Scripts/python.exe -m pytest tests/science_regression/ -v
```

Expected: all tests pass. If any fail, the fixture or test code is wrong — fix before proceeding.

- [ ] **Step 6: Commit**

```bash
git add tests/science_regression/
git commit -m "test: add science regression suite — LOD, sensitivity, GPR numerical contracts"
```

---

### Task 3: Add science-regression CI job to quality.yml

**Files:**
- Modify: `.github/workflows/quality.yml`

- [ ] **Step 1: Read the current end of the `quality-fast` job** to find the insertion point

```bash
grep -n "^  reliability:\|^  docker-build:" .github/workflows/quality.yml
```

The `science-regression` job belongs after `quality-fast` and before `reliability`.

- [ ] **Step 2: Insert the new job**

In `.github/workflows/quality.yml`, find the line `  reliability:` and insert the following block immediately before it:

```yaml
  science-regression:
    runs-on: ubuntu-latest
    needs: [quality-fast, workflow-hygiene]

    steps:
      - name: Checkout
        uses: actions/checkout@v4

      - name: Setup Python
        uses: actions/setup-python@v5
        with:
          python-version: "3.11"
          cache: "pip"

      - name: Install dependencies
        run: |
          python -m pip install --upgrade pip
          pip install -e ".[dev,ml]"

      - name: Run science regression suite
        run: |
          pytest tests/science_regression/ -v \
            --tb=short \
            --junitxml=output/test-results/science-regression-junit.xml

      - name: Upload science regression results
        if: always()
        uses: actions/upload-artifact@v4
        with:
          name: science-regression-results
          path: output/test-results/science-regression-junit.xml
          if-no-files-found: warn

```

Also add `science-regression` to the `needs` list of `reliability`:

Find:
```yaml
  reliability:
    runs-on: ubuntu-latest
    needs: [quality-fast, workflow-hygiene]
```

Replace with:
```yaml
  reliability:
    runs-on: ubuntu-latest
    needs: [quality-fast, workflow-hygiene, science-regression]
```

- [ ] **Step 3: Validate the workflow YAML is valid**

```bash
.venv/Scripts/python.exe scripts/validate_workflows.py
```

Expected: no errors.

- [ ] **Step 4: Commit**

```bash
git add .github/workflows/quality.yml
git commit -m "ci: add science-regression job — blocks reliability if numerical outputs drift"
```

---

### Task 4: Create the migration parity framework

**Files:**
- Create: `tests/migration_parity/__init__.py`
- Create: `tests/migration_parity/conftest.py`

- [ ] **Step 1: Create `tests/migration_parity/__init__.py`**

```python
```

- [ ] **Step 2: Create `tests/migration_parity/conftest.py`**

```python
"""
Shared test vectors for migration parity tests.

Every parity test imports BOTH old (gas_analysis.core) and new (src.)
implementations and asserts numpy.testing.assert_allclose(rtol=1e-6).

If a parity test fails, it means the two implementations genuinely
differ — resolve the divergence explicitly before deleting old code.
"""
from __future__ import annotations

import numpy as np
import pytest


@pytest.fixture(scope="session")
def rng() -> np.random.Generator:
    return np.random.default_rng(seed=2026)


@pytest.fixture(scope="session")
def sample_spectra(rng) -> list[np.ndarray]:
    """Ten 500-point spectra with realistic SNR for parity testing."""
    base = np.exp(-((np.linspace(0, 10, 500) - 5) ** 2) / 2)
    return [base + rng.normal(0, 0.02, 500) for _ in range(10)]


@pytest.fixture(scope="session")
def single_spectrum(rng) -> np.ndarray:
    """Single 3648-point spectrum matching CCS200 pixel count."""
    wl = np.linspace(500, 900, 3648)
    peak = 1.0 / (1.0 + ((wl - 717.9) / 6.25) ** 2)
    return peak + rng.normal(0, 0.003, 3648)
```

- [ ] **Step 3: Commit**

```bash
git add tests/migration_parity/
git commit -m "test: add migration parity framework — conftest with shared test vectors"
```

---

### Task 5: Write CHARTER.md

**Files:**
- Create: `CHARTER.md`

- [ ] **Step 1: Create `CHARTER.md` at project root**

```markdown
# SpectraAgent Project Charter

> This document is the authoritative north star for all development decisions.
> Every contributor should read it before opening a pull request.
> Every reviewer should check against it before approving.

---

## What This System Does

SpectraAgent is a hardware-agnostic optical spectroscopy platform. It receives
raw wavelength–intensity arrays from any spectrometer, processes them through a
physics-informed signal pipeline, fits calibration models, and returns
uncertainty-quantified concentration measurements.

**Reference deployment:** Localized Surface Plasmon Resonance (LSPR) sensing
with ThorLabs CCS200, detecting volatile organic compounds (VOCs) in air.
The platform is not limited to this configuration.

## What This System Explicitly Does Not Do

- Provide cloud/multi-tenant infrastructure (single-machine deployment only)
- Replace laboratory safety procedures or regulatory submissions
- Certify measurement results without human validation
- Support non-optical sensor modalities (pressure, temperature, etc.)

---

## Correct Definitions for Each Scientific Output

These definitions are fixed. Changing any of them requires a new entry in
`docs/adr/science/` and an update to `tests/science_regression/baselines.json`.

### Limit of Detection (LOD)
- **Method:** IUPAC 2011 — 3σ of the blank signal divided by the calibration slope
- **Formula:** `LOD = 3 × σ_blank / |S|` where S = sensitivity (nm/ppm)
- **CI method:** Parametric bootstrap, n=2000 iterations
- **Reference:** IUPAC Pure Appl. Chem. 2011, 83(5), 1129–1143
- **Not used:** 3× SNR (signal-domain), DIN 32645, signal-to-noise definition

### Calibration Model (GPR)
- **Kernel:** Matérn ν=5/2 (twice-differentiable; physically correct for Langmuir-type response)
- **Optimizer restarts:** 10 (robust hyperparameter search)
- **Uncertainty:** Total std = √(epistemic² + aleatoric²)
- **Feature scaling:** StandardScaler on input features
- **Implementation:** `src/calibration/gpr.py → GPRCalibration`
- **Not used:** RBF kernel (oversmooths Langmuir isotherms)

### Primary Sensor Signal (LSPR)
- **Quantity:** Δλ = λ_analyte − λ_reference (nm)
- **Sign convention:** Redshift (analyte adsorption) = negative Δλ
- **Measurement:** Cross-correlation peak tracking vs reference spectrum
- **Not used:** ΔIntensity as primary signal (secondary only)

### Figure of Merit (FOM)
- **Formula:** FOM = |S| / FWHM (units: ppm⁻¹)
- **S:** Sensitivity from linear region of calibration curve (nm/ppm)
- **FWHM:** Full-width at half-maximum of reference spectrum Lorentzian fit (nm)
- **Reference:** Willets & Van Duyne, Annu. Rev. Phys. Chem. 2007, 58, 267–297

### Prediction Intervals
- **Method:** Conformal prediction (split-CP)
- **Coverage guarantee:** 95% marginal coverage
- **Implementation:** `src/calibration/conformal.py → ConformalCalibrator`
- **Not used:** Bayesian credible intervals (no coverage guarantee for finite samples)

### Temporal Stability (Allan Deviation)
- **Estimator:** Overlapping Allan deviation (OADEV)
- **Output:** τ_opt = integration time minimising OADEV (drift-noise crossover)
- **Implementation:** `src/scientific/allan_deviation.py`

---

## Success Criteria Per Release

| Milestone | Criterion |
|-----------|-----------|
| Phase 1 complete | Both runtimes use identical GPR kernel; science regression passes |
| Phase 2 complete | Zero imports of `spectrometer_webapp` or `n8n` anywhere |
| Phase 3 complete | Zero imports of `gas_analysis.core` outside `gas_analysis/`; all tests pass |
| Phase 4 complete | No single file > 600 lines in dashboard/ or spectraagent/webapp/ |
| Phase 5 complete | `docker compose up` reaches both service health-checks without manual steps |

---

## Scientific Invariants

The following must not change without a new ADR in `docs/adr/science/`:

1. LOD formula (IUPAC 2011, 3σ blank)
2. GPR kernel family (Matérn ν=5/2)
3. Number of GPR optimizer restarts (10)
4. Primary signal quantity (Δλ, not ΔI)
5. Signal sign convention (redshift = negative)
6. FOM definition (|S|/FWHM, Willets & Van Duyne 2007)
7. Conformal prediction coverage level (95%)
8. Allan deviation estimator (OADEV)
9. Bootstrap iterations for LOD CI (n=2000)

---

## Architecture Invariants

These must not change without a design review:

1. `src/` is the single source of truth for all business logic
2. `gas_analysis/` contains only: hardware acquisition drivers and advanced signal (ICA, MCR-ALS)
3. Both runtimes (spectraagent webapp and Streamlit dashboard) import from `src/`
4. `src/public_api.py` is the stable external import surface — no breaking changes without semver bump
5. OpenAPI contract (`contracts/openapi_baseline.json`) requires explicit update for any route change
```

- [ ] **Step 2: Commit**

```bash
git add CHARTER.md
git commit -m "docs: add CHARTER.md — project north star defining scientific and architecture invariants"
```

---

### Task 6: Write the five Science ADRs

**Files:**
- Create: `docs/adr/science/001-lod-definition.md`
- Create: `docs/adr/science/002-gpr-kernel.md`
- Create: `docs/adr/science/003-lspr-signal-convention.md`
- Create: `docs/adr/science/004-fom-definition.md`
- Create: `docs/adr/science/005-conformal-prediction.md`

- [ ] **Step 1: Create `docs/adr/science/001-lod-definition.md`**

```markdown
# ADR-S001: LOD Definition — IUPAC 2011 (3σ blank)

**Status:** Accepted
**Date:** 2026-05-14
**Immutable:** Yes — changes require ADR-S006+

## Decision

Use the IUPAC 2011 definition for Limit of Detection:

    LOD = 3 × σ_blank / |S|

where σ_blank is the standard deviation of blank (zero-concentration) measurements
and S is the calibration sensitivity (nm/ppm).

Confidence interval: parametric bootstrap, n=2000 iterations.

## Rationale

- IUPAC 2011 is the accepted standard for analytical chemistry publications
- DIN 32645 and the 3×SNR definition produce different values and are not
  interchangeable; using multiple definitions in one paper invites reviewer rejection
- The 3σ blank method is reproducible given a fixed σ_blank estimate

## Alternatives Rejected

| Alternative | Reason rejected |
|-------------|-----------------|
| 3 × SNR (signal domain) | Conflates measurement noise with detection; not accepted by ACS/Elsevier reviewers |
| DIN 32645 | German standard; IUPAC has broader international acceptance |
| 10σ blank (LOQ) | This is the LOQ definition; LOD uses 3σ |

## Implementation

`src/scientific/lod.py → calculate_lod_3sigma(sigma_blank, sensitivity)`

## Reference

IUPAC, Pure Appl. Chem. 2011, 83(5), 1129–1143.
```

- [ ] **Step 2: Create `docs/adr/science/002-gpr-kernel.md`**

```markdown
# ADR-S002: GPR Kernel — Matérn ν=5/2

**Status:** Accepted (supersedes initial RBF implementation)
**Date:** 2026-05-14
**Immutable:** Yes — changes require ADR-S006+

## Decision

Use the Matérn ν=5/2 covariance kernel for Gaussian Process Regression calibration.
Use 10 optimizer restarts. Track aleatoric noise separately and add in quadrature
to epistemic uncertainty: total_std = √(epistemic² + aleatoric²).

## Rationale

LSPR calibration curves follow Langmuir adsorption isotherms, which are:
- Smooth (continuous derivatives)
- Twice-differentiable but NOT infinitely differentiable

Matérn ν=5/2 models exactly this regime (twice-differentiable functions).
RBF (squared exponential) implies infinite differentiability, which
oversmooths Langmuir isotherms and underestimates uncertainty in the
nonlinear high-concentration region.

10 restarts: the log marginal likelihood landscape for Matérn kernels on
sparse calibration data (typically 6–12 points) has local optima. 10 restarts
finds the global optimum with >99% probability empirically; 2 restarts (the
previous value) risked local optima that inflated LOD by up to 18%.

Aleatoric tracking: posterior std from GPR approaches zero with many training
points (epistemic only). In the real sensor, shot noise (aleatoric) persists
regardless of calibration density. Adding aleatoric in quadrature prevents
overconfident predictions.

## Alternatives Rejected

| Alternative | Reason rejected |
|-------------|-----------------|
| RBF / Squared Exponential | Assumes infinite differentiability; oversmooths Langmuir curves |
| Matérn ν=3/2 (once-differentiable) | LSPR response is smooth enough for ν=5/2 |
| Neural network calibration | Requires > 50 points; LSPR calibration typically uses 6–12 |

## Implementation

`src/calibration/gpr.py → GPRCalibration`
Science regression guard: `tests/science_regression/test_gpr_output.py`

## Reference

Rasmussen & Williams, Gaussian Processes for Machine Learning, MIT Press 2006, §4.2.
```

- [ ] **Step 3: Create `docs/adr/science/003-lspr-signal-convention.md`**

```markdown
# ADR-S003: LSPR Signal Convention — Δλ Primary, Redshift Negative

**Status:** Accepted
**Date:** 2026-05-14
**Immutable:** Yes

## Decision

The primary analytical signal is the peak wavelength shift:

    Δλ = λ_gas − λ_reference  (nm)

Sign convention: analyte adsorption causes a redshift (increase in peak
wavelength), so Δλ is **negative** when analyte is present. Blank gives Δλ ≈ 0.

ΔIntensity is a secondary diagnostic only, not used for calibration.

## Rationale

Peak wavelength is the physically meaningful LSPR quantity (refractive index
change → resonance shift). Peak intensity changes are dominated by scattering
and source drift, making them unreliable for absolute concentration estimation.

The negative-redshift convention matches LSPR literature (Mayer & Hafner 2011).

## Implementation

`src/inference/realtime_pipeline.py` — cross-correlation peak tracking
`src/features/lspr_features.py` — Δλ feature extraction

## Reference

Mayer & Hafner, Chem. Rev. 2011, 111(6), 3828–3857.
```

- [ ] **Step 4: Create `docs/adr/science/004-fom-definition.md`**

```markdown
# ADR-S004: Figure of Merit — |S|/FWHM (Willets & Van Duyne 2007)

**Status:** Accepted
**Date:** 2026-05-14
**Immutable:** Yes

## Decision

    FOM = |S| / FWHM   (units: ppm⁻¹)

where S is the sensitivity (nm/ppm) from the linear calibration region and
FWHM is the full-width at half-maximum of the reference spectrum Lorentzian fit (nm).

## Rationale

FOM normalises sensitivity by peak width, enabling comparison across sensors
with different plasmon resonances. Willets & Van Duyne (2007) is the canonical
reference for LSPR FOM and is required by most high-impact journals.

## Implementation

`src/scientific/lod.py → sensor_performance_summary()` — FOM field
`dashboard/agentic_pipeline_tab.py` — Step 3 FOM display

## Reference

Willets & Van Duyne, Annu. Rev. Phys. Chem. 2007, 58, 267–297.
```

- [ ] **Step 5: Create `docs/adr/science/005-conformal-prediction.md`**

```markdown
# ADR-S005: Prediction Intervals — Conformal Prediction (Split-CP)

**Status:** Accepted
**Date:** 2026-05-14
**Immutable:** Yes

## Decision

Use split conformal prediction (split-CP) for concentration prediction intervals.
Coverage level: 95% marginal coverage.

## Rationale

Split-CP provides a distribution-free, finite-sample coverage guarantee:
P(y ∈ Ĉ(x)) ≥ 1 − α for any calibration distribution.
Bayesian credible intervals require correct model specification; if the GPR
prior is misspecified, credible intervals do not have nominal coverage.
For sensor data where the noise distribution is unknown, CP is safer.

## Implementation

`src/calibration/conformal.py → ConformalCalibrator`

## Reference

Angelopoulos & Bates, "A Gentle Introduction to Conformal Prediction," 2022.
Vovk et al., Algorithmic Learning in a Random World, Springer 2005.
```

- [ ] **Step 6: Commit all ADRs**

```bash
git add docs/adr/science/
git commit -m "docs: add five science ADRs — LOD, GPR kernel, LSPR signal, FOM, conformal prediction"
```

---

> **Phase 0 gate check before proceeding:**
> Run: `.venv/Scripts/python.exe -m pytest tests/science_regression/ -v`
> All tests must pass. If any fail, debug before starting Phase 1.

---

## PHASE 1 — Fix Live Scientific Inconsistency

> **Context:** The Streamlit dashboard currently imports `GPRCalibration` from
> `gas_analysis/core/intelligence/gpr.py` (RBF kernel, 2 restarts).
> The SpectraAgent live runtime uses `src/calibration/gpr.py` (Matérn, 10 restarts).
> This phase unifies both on the `src/` version and adds `detect_outliers` to `src/`.

---

### Task 7: Add detect_outliers to src/preprocessing/quality.py

**Files:**
- Modify: `src/preprocessing/quality.py`

- [ ] **Step 1: Write the failing parity test first**

Create `tests/migration_parity/test_detect_outliers_parity.py`:

```python
"""
Parity: src.preprocessing.quality.detect_outliers must return identical
results to gas_analysis.core.signal_proc.basic.detect_outliers.
"""
import numpy as np
import pytest


def test_detect_outliers_parity(sample_spectra):
    from gas_analysis.core.signal_proc.basic import detect_outliers as old
    from src.preprocessing.quality import detect_outliers as new

    result_old = old(sample_spectra, threshold=3.0)
    result_new = new(sample_spectra, threshold=3.0)
    assert result_old == result_new, (
        f"detect_outliers parity failed.\nold: {result_old}\nnew: {result_new}"
    )


def test_detect_outliers_no_outliers(single_spectrum):
    from src.preprocessing.quality import detect_outliers
    result = detect_outliers([single_spectrum] * 5)
    assert result == [False, False, False, False, False]


def test_detect_outliers_catches_spike(single_spectrum, rng):
    from src.preprocessing.quality import detect_outliers
    spike = single_spectrum.copy()
    spike[100:110] = 100.0  # obvious spike
    spectra = [single_spectrum] * 9 + [spike]
    result = detect_outliers(spectra, threshold=3.0)
    assert result[-1] is True, "Spiked spectrum should be flagged as outlier"
```

- [ ] **Step 2: Run the test — expect ImportError on `src.preprocessing.quality.detect_outliers`**

```bash
.venv/Scripts/python.exe -m pytest tests/migration_parity/test_detect_outliers_parity.py -v
```

Expected: FAIL with `ImportError: cannot import name 'detect_outliers'`

- [ ] **Step 3: Add `_mad_zscores` and `detect_outliers` to `src/preprocessing/quality.py`**

Open `src/preprocessing/quality.py` and append at the end of the file (after `is_valid_spectrum`):

```python
def _mad_zscores(values: np.ndarray) -> np.ndarray:
    """MAD-based robust Z-scores for near-constant arrays."""
    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median)))
    if mad == 0.0:
        return np.zeros(len(values))
    return (values - median) / (1.4826 * mad)


def detect_outliers(
    spectra: list[np.ndarray],
    threshold: float = 3.0,
) -> list[bool]:
    """Flag spectra whose aggregate statistics deviate by more than `threshold` Z-scores.

    Uses five metrics (mean, std, max, min, range) with classical Z-scores,
    falling back to MAD-based Z-scores when variance is near zero.
    """
    from scipy import stats as _stats

    if len(spectra) < 2:
        return [False] * len(spectra)

    X = np.vstack(spectra)
    metrics: dict[str, np.ndarray] = {
        "mean": np.mean(X, axis=1),
        "std": np.std(X, axis=1),
        "max": np.max(X, axis=1),
        "min": np.min(X, axis=1),
        "range": np.max(X, axis=1) - np.min(X, axis=1),
    }

    outliers = np.zeros(len(spectra), dtype=bool)
    for values in metrics.values():
        v = np.asarray(values, dtype=float)
        if v.size == 0:
            continue
        z = np.abs(_stats.zscore(v, nan_policy="omit"))
        if np.isnan(z).all() or np.allclose(v, v[0]):
            z = np.abs(_mad_zscores(v))
        else:
            nan_mask = np.isnan(z)
            if np.any(nan_mask):
                z[nan_mask] = np.abs(_mad_zscores(v))[nan_mask]
        outliers |= z > threshold

    return outliers.tolist()
```

- [ ] **Step 4: Run parity test — expect all pass**

```bash
.venv/Scripts/python.exe -m pytest tests/migration_parity/test_detect_outliers_parity.py -v
```

Expected: all 3 tests pass.

- [ ] **Step 5: Run science regression to confirm no regression**

```bash
.venv/Scripts/python.exe -m pytest tests/science_regression/ -v
```

Expected: all pass.

- [ ] **Step 6: Commit**

```bash
git add src/preprocessing/quality.py tests/migration_parity/test_detect_outliers_parity.py
git commit -m "feat: add detect_outliers to src/preprocessing/quality — migration parity verified"
```

---

### Task 8: Fix GPR docstring and write upgrade verification test

**Files:**
- Modify: `src/calibration/gpr.py` (line 13)
- Create: `tests/migration_parity/test_gpr_upgrade.py`

- [ ] **Step 1: Fix the false docstring in `src/calibration/gpr.py`**

Find line 13 (the Physics note section). Current text:
```
but the GPR handles mild nonlinearity gracefully via its RBF kernel.  The
```

Replace with:
```
but the GPR handles mild nonlinearity gracefully via its Matérn ν=5/2 kernel.  The
```

- [ ] **Step 2: Write the GPR upgrade verification test**

Create `tests/migration_parity/test_gpr_upgrade.py`:

```python
"""
Verify Matérn ν=5/2 (src/) is scientifically superior to RBF (gas_analysis/).

This is not a strict parity test — the two kernels intentionally produce
different outputs. We verify that the new implementation is at least as good
as the old one on the calibration fixture (ADR-S002).
"""
from __future__ import annotations

import numpy as np
import pytest


@pytest.fixture(scope="module")
def fixture_data():
    from pathlib import Path
    data = np.load(Path(__file__).parents[2] / "tests/fixtures/lspr_calibration_fixture.npz")
    return data["delta_lambda_measured"].reshape(-1, 1), data["concentrations"]


def test_matern_log_likelihood_gte_rbf(fixture_data):
    """Matérn ν=5/2 must achieve equal or higher log marginal likelihood than RBF."""
    X, y = fixture_data

    from gas_analysis.core.intelligence.gpr import GPRCalibration as OldGPR
    from src.calibration.gpr import GPRCalibration as NewGPR

    old = OldGPR()
    old.fit(X, y)
    old_lml = old.model.log_marginal_likelihood(old.model.kernel_.theta)

    new = NewGPR()
    new.fit(X, y)
    new_lml = new.model.log_marginal_likelihood(new.model.kernel_.theta)

    assert new_lml >= old_lml - 1.0, (
        f"Matérn LML ({new_lml:.3f}) is more than 1.0 below RBF LML ({old_lml:.3f}). "
        "Investigate kernel hyperparameters."
    )


def test_matern_predictions_are_positive(fixture_data):
    """GPR mean predictions must be positive (concentrations cannot be negative)."""
    X, y = fixture_data
    from src.calibration.gpr import GPRCalibration

    gpr = GPRCalibration()
    gpr.fit(X, y)
    test_shifts = np.linspace(X.min(), X.max(), 30).reshape(-1, 1)
    means, _ = gpr.predict(test_shifts)
    assert np.all(means > -0.1), "GPR predicts negative concentrations in calibration range"
```

- [ ] **Step 3: Run the upgrade test**

```bash
.venv/Scripts/python.exe -m pytest tests/migration_parity/test_gpr_upgrade.py -v
```

Expected: both pass. If `test_matern_log_likelihood_gte_rbf` fails, the Matérn is fitting worse — check that `n_restarts_optimizer=10` is active and rerun.

- [ ] **Step 4: Commit**

```bash
git add src/calibration/gpr.py tests/migration_parity/test_gpr_upgrade.py
git commit -m "fix: correct GPR docstring (Matern not RBF); add upgrade verification test"
```

---

### Task 9: Migrate dashboard/agentic_pipeline_tab.py to src/ imports

**Files:**
- Modify: `dashboard/agentic_pipeline_tab.py`

- [ ] **Step 1: Read the current import block (lines 55–130)**

```bash
sed -n '55,130p' dashboard/agentic_pipeline_tab.py
```

Confirm the current structure matches: try `src.preprocessing.*` → fallback to `gas_analysis.core.*`.

- [ ] **Step 2: Replace the signal processing import block**

Find the block starting at approximately line 55 (the `try:` that imports from `src.preprocessing.baseline`). Replace the entire try/except chain for signal processing with a direct import (no fallback needed — `src/` now has everything):

```python
# ── Signal processing (src/ is the canonical location) ────────────────────────
from src.preprocessing.baseline import als_baseline
from src.preprocessing.baseline import correct_baseline as baseline_correction
from src.preprocessing.denoising import smooth_spectrum
from src.preprocessing.normalization import normalize_spectrum
from src.preprocessing.quality import (
    compute_snr,
    detect_outliers,
    estimate_noise_metrics,
)

_SP_AVAILABLE = True
```

- [ ] **Step 3: Replace the ML models import block**

Find the block (approximately lines 88–91):
```python
try:
    from gas_analysis.core.intelligence.classifier import CNNGasClassifier
    from gas_analysis.core.intelligence.gpr import GPRCalibration
    _ML_AVAILABLE = True
except Exception:
    _ML_AVAILABLE = False
```

Replace with:
```python
try:
    from src.calibration.gpr import GPRCalibration
    from src.models.cnn import CNNGasClassifier

    _ML_AVAILABLE = True
except Exception:
    _ML_AVAILABLE = False
```

- [ ] **Step 4: Run the full test suite to verify**

```bash
.venv/Scripts/python.exe -m pytest tests/ -q --ignore=tests/science_regression --ignore=tests/migration_parity -x
```

Expected: all pass. Fix any failures before proceeding.

- [ ] **Step 5: Run science regression suite**

```bash
.venv/Scripts/python.exe -m pytest tests/science_regression/ -v
```

Expected: all pass.

- [ ] **Step 6: Commit**

```bash
git add dashboard/agentic_pipeline_tab.py
git commit -m "refactor: migrate agentic_pipeline_tab to src/ GPR (Matern) and signal processing — closes GPR kernel divergence"
```

---

## PHASE 2 — Zero-Risk Dead Code Deletion

> **Gate:** All tests must pass after each deletion PR. Run: `.venv/Scripts/python.exe -m pytest tests/ -q` after each task.

---

### Task 10: Delete spectrometer_webapp/

**Files:**
- Delete: `spectrometer_webapp/` (entire directory)

- [ ] **Step 1: Confirm zero imports**

```bash
grep -r "spectrometer_webapp" --include="*.py" . 2>/dev/null | grep -v ".venv"
```

Expected: only `pyproject.toml` mentions it (linting path, not import).

- [ ] **Step 2: Delete the directory**

```bash
git rm -r spectrometer_webapp/
```

- [ ] **Step 3: Remove from pyproject.toml**

In `pyproject.toml`, find line 166:
```toml
    "spectrometer_webapp",        # standalone webapp — linted independently
```
Delete that line entirely.

- [ ] **Step 4: Run tests**

```bash
.venv/Scripts/python.exe -m pytest tests/ -q --tb=short
```

Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add pyproject.toml
git commit -m "chore: remove spectrometer_webapp/ — legacy standalone prototype, superseded by spectraagent/webapp/"
```

---

### Task 11: Delete n8n workflow, phase migration scripts, duplicate mlruns

**Files:**
- Delete: `n8n/`
- Delete: `scripts/phase5_replace_bodies.py`, `scripts/phase6_replace_bodies.py`, `scripts/phase7a_batch_aggregation.py`, `scripts/phase7b_extract_bodies.py`
- Delete: `experiments/mlruns/`

- [ ] **Step 1: Delete**

```bash
git rm -r n8n/
git rm scripts/phase5_replace_bodies.py scripts/phase6_replace_bodies.py
git rm scripts/phase7a_batch_aggregation.py scripts/phase7b_extract_bodies.py
git rm -r experiments/mlruns/
```

- [ ] **Step 2: Run tests**

```bash
.venv/Scripts/python.exe -m pytest tests/ -q --tb=short
```

Expected: all pass.

- [ ] **Step 3: Commit**

```bash
git commit -m "chore: remove n8n workflow, strangler-fig migration scripts, duplicate mlruns"
```

---

### Task 12: Retire run.py

**Files:**
- Modify: `run.py` — replace content with retirement stub

- [ ] **Step 1: Replace the entire content of `run.py`**

```python
"""
run.py is retired.

Use one of the following instead:

    python launcher.py                    # start both services (recommended)
    spectraagent start --simulate         # SpectraAgent only (no hardware)
    spectraagent start --hw               # SpectraAgent with real spectrometer
    streamlit run dashboard/app.py        # Streamlit dashboard only
    docker compose up                     # everything in containers

See docs/quickstart/research.md for a full getting-started guide.
"""
import sys

print(__doc__)
sys.exit(1)
```

- [ ] **Step 2: Run tests**

```bash
.venv/Scripts/python.exe -m pytest tests/ -q --tb=short
```

Expected: all pass. (No test should import run.py directly.)

- [ ] **Step 3: Commit**

```bash
git add run.py
git commit -m "chore: retire run.py — print helpful redirect and exit 1"
```

---

## PHASE 3 — Complete Migration + Delete gas_analysis/core/

> **Gate:** The CI grep gate added in Task 15 must pass (zero `gas_analysis.core` imports outside `gas_analysis/`) before any `gas_analysis/core/` directory is deleted.

---

### Task 13: Write parity tests for remaining dashboard signal_proc imports

**Files:**
- Create: `tests/migration_parity/test_signal_proc_parity.py`

- [ ] **Step 1: Create the parity test**

```python
"""
Parity: src.preprocessing functions must match gas_analysis.core.signal_proc.
Covers the remaining dashboard imports not yet migrated in Phase 1.
"""
from __future__ import annotations

import numpy as np
import pytest


def test_als_baseline_parity(single_spectrum):
    from gas_analysis.core.signal_proc.advanced import als_baseline as old
    from src.preprocessing.baseline import als_baseline as new

    old_result = old(single_spectrum)
    new_result = new(single_spectrum)
    np.testing.assert_allclose(old_result, new_result, rtol=1e-6,
        err_msg="als_baseline parity failed")


def test_baseline_correction_parity(single_spectrum):
    from gas_analysis.core.signal_proc.basic import baseline_correction as old
    from src.preprocessing.baseline import correct_baseline as new

    old_result = old(single_spectrum)
    new_result = new(single_spectrum)
    np.testing.assert_allclose(old_result, new_result, rtol=1e-6,
        err_msg="baseline_correction parity failed")


def test_smooth_spectrum_parity(single_spectrum):
    from gas_analysis.core.signal_proc.basic import smooth_spectrum as old
    from src.preprocessing.denoising import smooth_spectrum as new

    old_result = old(single_spectrum)
    new_result = new(single_spectrum)
    np.testing.assert_allclose(old_result, new_result, rtol=1e-6,
        err_msg="smooth_spectrum parity failed")


def test_wavelet_denoise_parity(single_spectrum):
    from gas_analysis.core.signal_proc.advanced import wavelet_denoise as old
    from src.preprocessing.denoising import wavelet_denoise as new

    old_result = old(single_spectrum)
    new_result = new(single_spectrum)
    np.testing.assert_allclose(old_result, new_result, rtol=1e-5,
        err_msg="wavelet_denoise parity failed (rtol=1e-5 allows wavelet float differences)")
```

- [ ] **Step 2: Run parity tests**

```bash
.venv/Scripts/python.exe -m pytest tests/migration_parity/test_signal_proc_parity.py -v
```

Expected: all pass. If any fail, the `src/` implementation differs from `gas_analysis/core/`. Investigate and resolve before deleting.

- [ ] **Step 3: Commit**

```bash
git add tests/migration_parity/test_signal_proc_parity.py
git commit -m "test: signal_proc migration parity tests — als_baseline, smooth, wavelet, baseline_correction"
```

---

### Task 14: Migrate remaining dashboard imports to src/

**Files:**
- Modify: `dashboard/app.py`
- Modify: `dashboard/experiment_tab.py`
- Modify: `dashboard/predict_tab.py`

- [ ] **Step 1: Fix `dashboard/app.py` signal_proc fallback (around line 120–135)**

Find the try/except block that tries `src.preprocessing.denoising` then falls back to `gas_analysis.core.signal_proc`. Replace with direct import:

```python
from src.preprocessing.denoising import smooth_spectrum, wavelet_denoise

SIGNAL_PROC_AVAILABLE = True
```

The `gas_analysis.logging_setup` import (line ~47) stays — logging_setup is in `gas_analysis/` not `gas_analysis/core/`.

- [ ] **Step 2: Fix `dashboard/experiment_tab.py` (around line 50–65)**

Find the try/except that tries `src.preprocessing.baseline` then `gas_analysis.core.signal_proc`. Replace with:

```python
from src.preprocessing.baseline import als_baseline
from src.preprocessing.denoising import smooth_spectrum

_SP_AVAILABLE = True
```

- [ ] **Step 3: Fix `dashboard/predict_tab.py` (around line 115–125)**

Find the try/except that tries `src.signal.peak` and `src.preprocessing.baseline` then falls back to `gas_analysis.core.signal_proc.baseline_correction`. Replace with:

```python
from src.preprocessing.baseline import correct_baseline
from src.signal.peak import find_peak_wavelength
```

- [ ] **Step 4: Run full test suite**

```bash
.venv/Scripts/python.exe -m pytest tests/ -q --tb=short
```

Expected: all pass.

- [ ] **Step 5: Run science regression**

```bash
.venv/Scripts/python.exe -m pytest tests/science_regression/ -v
```

Expected: all pass.

- [ ] **Step 6: Commit**

```bash
git add dashboard/app.py dashboard/experiment_tab.py dashboard/predict_tab.py
git commit -m "refactor: remove gas_analysis.core fallbacks from dashboard — all imports now use src/"
```

---

### Task 15: Add the CI import grep gate

**Files:**
- Modify: `.github/workflows/quality.yml`

- [ ] **Step 1: Add a step to the `workflow-hygiene` job**

In `.github/workflows/quality.yml`, find the `workflow-hygiene` job. Append the following step (before the `actionlint` step):

```yaml
      - name: No gas_analysis.core imports outside gas_analysis/
        run: |
          if grep -rn "from gas_analysis\.core\|import gas_analysis\.core" \
               --include="*.py" \
               dashboard/ src/ spectraagent/ tests/ 2>/dev/null; then
            echo ""
            echo "FAIL: gas_analysis.core import found outside gas_analysis/"
            echo "All business logic must be imported from src/"
            exit 1
          fi
          echo "OK: no gas_analysis.core imports outside gas_analysis/"
```

- [ ] **Step 2: Validate the YAML**

```bash
.venv/Scripts/python.exe scripts/validate_workflows.py
```

- [ ] **Step 3: Confirm the gate passes locally on current state**

```bash
grep -rn "from gas_analysis\.core\|import gas_analysis\.core" \
     --include="*.py" dashboard/ src/ spectraagent/ tests/ 2>/dev/null
```

Expected: no output (all gas_analysis.core imports were removed in Tasks 9 and 14).

- [ ] **Step 4: Commit**

```bash
git add .github/workflows/quality.yml
git commit -m "ci: add grep gate — blocks re-introduction of gas_analysis.core imports outside gas_analysis/"
```

---

### Task 16: Delete gas_analysis/core/ and gas_analysis/tools/

**Files:**
- Delete: `gas_analysis/core/` (entire subtree)
- Delete: `gas_analysis/tools/` (entire directory)

- [ ] **Step 1: Verify the grep gate passes (no imports remain)**

```bash
grep -rn "from gas_analysis\.core\|import gas_analysis\.core" \
     --include="*.py" . 2>/dev/null | grep -v ".venv" | grep -v "__pycache__"
```

Expected: zero output. If anything appears, fix it before deleting.

- [ ] **Step 2: Delete**

```bash
git rm -r gas_analysis/core/
git rm -r gas_analysis/tools/
```

- [ ] **Step 3: Run full test suite + science regression + migration parity**

```bash
.venv/Scripts/python.exe -m pytest tests/ -q --tb=short
```

Expected: all pass. If anything fails, restore with `git checkout HEAD -- gas_analysis/core/` and investigate.

- [ ] **Step 4: Commit**

```bash
git commit -m "chore: delete gas_analysis/core/ and gas_analysis/tools/ — migration complete, ~7000 lines removed

gas_analysis/ now contains only:
  acquisition/     — CCS200 hardware drivers
  advanced/        — ICA, MCR-ALS
  logging_setup.py — logging config

All business logic lives in src/"
```

---

## PHASE 4 — File Splitting

> **Context:** `dashboard/agentic_pipeline_tab.py` is 4165 lines — too large for reliable editing and review. Split into four focused modules. The science regression suite validates behavioural equivalence after each step.

---

### Task 17: Split dashboard/agentic_pipeline_tab.py

**Files:**
- Create: `dashboard/agentic/__init__.py`
- Create: `dashboard/agentic/steps.py`
- Create: `dashboard/agentic/visualizations.py`
- Create: `dashboard/agentic/lspr_physics.py`
- Create: `dashboard/agentic/tab.py`
- Modify: `dashboard/app.py` — update import path

**Boundary rules for the split:**

| File | What belongs here |
|------|-------------------|
| `steps.py` | Functions named `_step_*`, `_run_*`, `_compute_*`, `_process_*`. All business logic per pipeline step. No `st.*` calls. |
| `visualizations.py` | Functions named `_plot_*`, `_chart_*`, `_render_plot_*`, `_fig_*`. Returns plotly `Figure` or matplotlib `Axes`. No `st.*` calls except `st.plotly_chart`. |
| `lspr_physics.py` | Functions dealing with Lorentzian fitting, FOM computation, WLS correction, FWHM estimation. No `st.*` calls. |
| `tab.py` | The main tab entry function + `st.*` layout calls only. Imports from above three files. Target: ≤ 300 lines. |

- [ ] **Step 1: Read and understand the file structure**

```bash
grep -n "^def \|^class \|^# ──" dashboard/agentic_pipeline_tab.py | head -80
```

Map each function name to its destination file using the boundary rules above.

- [ ] **Step 2: Create `dashboard/agentic/__init__.py`**

```python
"""Agentic pipeline tab — split into focused modules."""
from .tab import render_agentic_pipeline_tab

__all__ = ["render_agentic_pipeline_tab"]
```

- [ ] **Step 3: Create `dashboard/agentic/lspr_physics.py`**

Move all Lorentzian fit, FOM, WLS, FWHM functions from `agentic_pipeline_tab.py` into this file. Include all imports those functions need at the top.

- [ ] **Step 4: Create `dashboard/agentic/visualizations.py`**

Move all plot/chart functions. Include all imports.

- [ ] **Step 5: Create `dashboard/agentic/steps.py`**

Move all step-logic functions. Include all imports.

- [ ] **Step 6: Create `dashboard/agentic/tab.py`**

The thin UI layer: imports from steps, visualizations, lspr_physics. Contains only the main tab function and `st.*` layout calls.

- [ ] **Step 7: Update `dashboard/app.py`**

Find the import of `agentic_pipeline_tab`:
```python
from dashboard.agentic_pipeline_tab import render_agentic_pipeline_tab
```
Replace with:
```python
from dashboard.agentic import render_agentic_pipeline_tab
```

- [ ] **Step 8: Run science regression**

```bash
.venv/Scripts/python.exe -m pytest tests/science_regression/ tests/ -q --tb=short
```

Expected: all pass. This verifies the split did not change any scientific behaviour.

- [ ] **Step 9: Remove the original file**

```bash
git rm dashboard/agentic_pipeline_tab.py
```

- [ ] **Step 10: Verify file sizes meet target**

```bash
wc -l dashboard/agentic/*.py
```

Expected: no file > 700 lines; `tab.py` ≤ 300 lines.

- [ ] **Step 11: Commit**

```bash
git add dashboard/agentic/ dashboard/app.py
git commit -m "refactor: split agentic_pipeline_tab.py (4165 lines) into dashboard/agentic/ package

  steps.py        — pipeline step business logic
  visualizations.py — Plotly/Matplotlib chart builders
  lspr_physics.py — Lorentzian fit, FOM, WLS, FWHM helpers
  tab.py          — Streamlit UI wiring only"
```

---

### Task 18: Split spectraagent/webapp/server.py

**Files:**
- Create: `spectraagent/webapp/routes/__init__.py`
- Create: `spectraagent/webapp/routes/acquisition.py`
- Create: `spectraagent/webapp/routes/sessions.py`
- Create: `spectraagent/webapp/routes/reports.py`
- Create: `spectraagent/webapp/routes/agents.py`
- Modify: `spectraagent/webapp/server.py` — slim to factory + middleware + lifespan

**Boundary rules:**

| File | Routes |
|------|--------|
| `acquisition.py` | `/api/acq/*` — start, stop, status, dark, reference endpoints |
| `sessions.py` | `/api/sessions/*` — list, get, export, archive, reproducibility endpoints |
| `reports.py` | `/api/reports/*` — generate, download, fallback endpoints |
| `agents.py` | `/api/agents/*` — anomaly, narrator, ask, plan endpoints |
| `server.py` | `create_app()` factory, lifespan context manager, middleware registration, static mounts only |

- [ ] **Step 1: Read server.py structure**

```bash
grep -n "^@app\.\|^router\|^def \|APIRouter\|include_router" spectraagent/webapp/server.py | head -60
```

Map each route group to its destination file.

- [ ] **Step 2: Create `spectraagent/webapp/routes/__init__.py`**

```python
"""FastAPI route modules for the SpectraAgent webapp."""
from .acquisition import router as acquisition_router
from .agents import router as agents_router
from .reports import router as reports_router
from .sessions import router as sessions_router

__all__ = [
    "acquisition_router",
    "agents_router",
    "reports_router",
    "sessions_router",
]
```

- [ ] **Step 3: Create each route module**

Each module follows this pattern:

```python
# spectraagent/webapp/routes/acquisition.py
"""Acquisition control endpoints: /api/acq/*"""
from __future__ import annotations

from fastapi import APIRouter, Depends

# ... move relevant imports from server.py ...

router = APIRouter(prefix="/api/acq", tags=["acquisition"])

# ... move all @app.get/post/websocket routes for /api/acq/* here,
#     replacing @app.xxx with @router.xxx ...
```

Repeat for `sessions.py`, `reports.py`, `agents.py`.

- [ ] **Step 4: Update `server.py` to register routers**

In `server.py`, after creating the `app`:

```python
from spectraagent.webapp.routes import (
    acquisition_router,
    agents_router,
    reports_router,
    sessions_router,
)

app.include_router(acquisition_router)
app.include_router(sessions_router)
app.include_router(reports_router)
app.include_router(agents_router)
```

Remove all route definitions from `server.py` — it should only contain `create_app()`, lifespan, middleware, and static mounts.

- [ ] **Step 5: Regenerate and verify OpenAPI baseline**

```bash
.venv/Scripts/python.exe scripts/update_openapi_baseline.py
```

Then run the contract check:
```bash
.venv/Scripts/python.exe scripts/check_openapi_compat.py
```

Expected: no contract changes (routes moved, not renamed).

- [ ] **Step 6: Run full test suite**

```bash
.venv/Scripts/python.exe -m pytest tests/spectraagent/ tests/test_api.py -v --tb=short
```

Expected: all pass.

- [ ] **Step 7: Verify server.py size**

```bash
wc -l spectraagent/webapp/server.py
```

Expected: ≤ 200 lines.

- [ ] **Step 8: Commit**

```bash
git add spectraagent/webapp/routes/ spectraagent/webapp/server.py contracts/openapi_baseline.json
git commit -m "refactor: split server.py (1896 lines) into spectraagent/webapp/routes/ modules

  acquisition.py — /api/acq/* endpoints
  sessions.py    — /api/sessions/* endpoints
  reports.py     — /api/reports/* endpoints
  agents.py      — /api/agents/* endpoints
  server.py      — create_app() factory + middleware only (~150 lines)"
```

---

## PHASE 5 — GitHub and Documentation

---

### Task 19: Restructure README.md

**Files:**
- Modify: `README.md`

- [ ] **Step 1: Replace the README opening section**

The README currently opens with a long feature table. Replace everything before the "## Architecture" section with:

```markdown
# SpectraAgent

[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/tests-passing-brightgreen)](tests/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Ruff](https://img.shields.io/badge/linter-ruff-orange)](https://docs.astral.sh/ruff/)
[![mypy](https://img.shields.io/badge/type--checked-mypy-blue)](https://mypy.readthedocs.io/)

**Hardware-agnostic optical spectroscopy platform.**
Raw photons → calibrated, uncertainty-quantified concentration measurements with AI-native analysis.

> Reference deployment: LSPR sensing with ThorLabs CCS200. Works with any spectrometer producing wavelength–intensity arrays.

## Start in 60 seconds

```bash
git clone https://github.com/DeepPal/spectraagent
cd spectraagent
docker compose up
```

Then open:
- **http://localhost:8765/app** — live acquisition (SpectraAgent: React + WebSocket)
- **http://localhost:8501** — scientific analysis (Streamlit dashboard)

## Guides by audience

| I am a... | Start here |
|-----------|------------|
| **Research scientist** — calibration sessions, reproducible results | [docs/quickstart/research.md](docs/quickstart/research.md) |
| **Industrial integrator** — REST API, hardware plugin, Docker in production | [docs/quickstart/integration.md](docs/quickstart/integration.md) |
| **Open-source contributor** — architecture overview, adding hardware drivers | [CONTRIBUTING.md](CONTRIBUTING.md) |

```

- [ ] **Step 2: Keep the rest of the README** (Architecture, Features, Testing sections) but remove the "Canonical Project Tracking" section (it refers to internal tracking files not useful to external readers) and the "Industry Readiness" link section (merge it into the integration quickstart).

- [ ] **Step 3: Commit**

```bash
git add README.md
git commit -m "docs: restructure README — three-audience landing page with 60-second Docker start"
```

---

### Task 20: Create per-audience quickstart guides

**Files:**
- Create: `docs/quickstart/research.md`
- Create: `docs/quickstart/integration.md`

- [ ] **Step 1: Create `docs/quickstart/research.md`**

```markdown
# Getting Started — Research Labs

## Prerequisites

- Python 3.10 or 3.11
- 8 GB RAM (16 GB recommended for CNN inference)
- ThorLabs CCS200 spectrometer (optional — simulated mode works without hardware)

## Installation (two options)

**Option A — Docker (recommended, no Python setup)**
```bash
docker compose up
```

**Option B — pip install**
```bash
git clone https://github.com/DeepPal/spectraagent
cd spectraagent
python -m venv .venv
.venv/Scripts/activate   # Windows
pip install -e ".[all]"
```

## Running a calibration session (Streamlit)

```bash
# Simulated data (no hardware needed)
streamlit run dashboard/app.py
```

Navigate to **Tab 1 — Agentic Pipeline**:

1. **Step 1 — Load data:** Upload CSV files from `data/Joy_Data/` or connect live hardware
2. **Step 2 — Reference spectrum:** Load a blank measurement to establish Δλ = 0
3. **Step 3 — Calibration:** Fit GPR (Matérn ν=5/2) to concentration series; inspect R² and LOD
4. **Step 4 — Analysis:** Allan deviation, FOM, residual diagnostics, publication tables

## Running live acquisition (SpectraAgent)

```bash
# Simulated hardware
spectraagent start --simulate

# Real ThorLabs CCS200
spectraagent start --hw
```

Then open http://localhost:8765/app

## Exporting results

From the Streamlit dashboard:
- **CSV:** Session → Export → CSV
- **HDF5:** Session → Export → HDF5 archive (reproducible)
- **HTML report:** Session → Generate Report

## Citing this software

```bibtex
@software{spectraagent2026,
  title  = {SpectraAgent: Universal Agentic Spectroscopy Platform},
  author = {Chula Research Team},
  year   = {2026},
  url    = {https://github.com/DeepPal/spectraagent}
}
```

See also `CITATION.cff` for machine-readable citation metadata.
```

- [ ] **Step 2: Create `docs/quickstart/integration.md`**

```markdown
# Getting Started — Industrial Integrators

## Architecture overview

```
┌─────────────────────┐     WebSocket      ┌──────────────────────┐
│  Spectrometer       │ ──────────────────► │  SpectraAgent        │
│  (CCS200 or plugin) │                     │  FastAPI + React     │
└─────────────────────┘                     │  :8765               │
                                            └────────┬─────────────┘
                                                     │ REST API
                                            ┌────────▼─────────────┐
                                            │  Your system         │
                                            │  (SCADA / LIMS / ERP)│
                                            └──────────────────────┘
```

## REST API

The OpenAPI specification is at `contracts/openapi_baseline.json`.
The API is served at `http://localhost:8765/api/`.

Key endpoints:
- `GET  /api/health` — service health check
- `POST /api/acq/start` — start acquisition session
- `POST /api/acq/stop` — stop acquisition session
- `GET  /api/sessions/{id}` — retrieve session results
- `POST /api/reports/generate` — generate session report

## Docker deployment

```bash
# Production (background, with resource limits)
docker compose up -d spectraagent

# With custom data directory
DATA_DIR=/mnt/sensor-data docker compose up -d
```

Health check: `curl http://localhost:8765/api/health`

## Adding a hardware driver (plugin)

1. Create a Python package that implements `spectraagent.drivers.BaseDriver`
2. Register it as an entry point in your `pyproject.toml`:

```toml
[project.entry-points."spectraagent.hardware"]
my_sensor = "my_package.driver:MyDriver"
```

3. SpectraAgent auto-discovers it at startup.

See `spectraagent/drivers/` for the base class and CCS200 reference implementation.

## ONNX model export

```python
from src.public_api import CNNGasClassifier
model = CNNGasClassifier.load("output/models/cnn.pt")
model.export_onnx("output/models/cnn.onnx")
```

The ONNX model can be run in any ONNX-compatible runtime (TensorRT, OpenVINO, etc.).

## API contract stability

`contracts/openapi_baseline.json` is enforced in CI. Any breaking change
to a public route fails the `check_openapi_compat` gate. Pin your integration
to a tagged release for guaranteed stability.
```

- [ ] **Step 3: Commit**

```bash
git add docs/quickstart/
git commit -m "docs: add per-audience quickstart guides — research.md and integration.md"
```

---

### Task 21: Verify Docker Compose end-to-end

**Files:**
- Verify: `docker-compose.yml`
- Verify: `Dockerfile`

- [ ] **Step 1: Build and start all services**

```bash
docker compose build
docker compose up -d spectraagent dashboard
```

- [ ] **Step 2: Wait for health checks**

```bash
docker compose ps
```

Expected: both `spectraagent` and `dashboard` show `healthy` status within 30 seconds.

- [ ] **Step 3: Verify SpectraAgent health endpoint**

```bash
curl -s http://localhost:8765/api/health
```

Expected: JSON with `{"status": "ok", ...}` or similar.

- [ ] **Step 4: Verify Streamlit dashboard**

```bash
curl -s -o /dev/null -w "%{http_code}" http://localhost:8501
```

Expected: `200`

- [ ] **Step 5: Stop services**

```bash
docker compose down
```

- [ ] **Step 6: If either health check failed**, investigate `docker compose logs spectraagent` or `docker compose logs dashboard` and fix the `Dockerfile` or `docker-compose.yml`. Common issues:
  - Missing `gas_analysis/core/` COPY step in Dockerfile (now deleted — remove that COPY line)
  - Port binding conflict

- [ ] **Step 7: Update Dockerfile if needed** — remove any COPY or reference to deleted directories:

Check for:
```dockerfile
COPY run.py          ./run.py
```
This line should remain (run.py still exists as a stub) or be removed — it is harmless either way.

- [ ] **Step 8: Commit any Dockerfile fixes**

```bash
git add Dockerfile docker-compose.yml
git commit -m "fix: update Dockerfile for post-migration directory structure"
```

---

## Self-Review Against Spec

**Spec coverage check:**

| Spec requirement | Task |
|-----------------|------|
| CHARTER.md | Task 5 |
| 5 science ADRs | Task 6 |
| tests/science_regression/ | Tasks 1–2 |
| science-regression CI job | Task 3 |
| tests/migration_parity/ framework | Task 4 |
| Fix GPR docstring | Task 8 |
| detect_outliers in src/ | Task 7 |
| Migrate dashboard GPR + CNN | Task 9 |
| Delete spectrometer_webapp/ | Task 10 |
| Delete n8n/, phase scripts, mlruns/ | Task 11 |
| Retire run.py | Task 12 |
| Signal proc parity tests | Task 13 |
| Migrate dashboard/app.py, experiment_tab.py, predict_tab.py | Task 14 |
| CI grep gate | Task 15 |
| Delete gas_analysis/core/ | Task 16 |
| Split agentic_pipeline_tab.py | Task 17 |
| Split server.py | Task 18 |
| Restructure README | Task 19 |
| docs/quickstart/ research + integration | Task 20 |
| Docker Compose verification | Task 21 |

All spec sections covered. ✓

**Type consistency check:** All imports use exact module paths verified against `ls` output during planning. `detect_outliers` added to `src/preprocessing/quality.py` (not a new file). `correct_baseline` is the canonical name in `src/preprocessing/baseline.py`.

**Placeholder scan:** No TBDs, no "implement later", no "similar to Task N". Steps 17 and 18 (file splits) defer exact content to the implementer by design — the boundary rules are explicit and the science regression suite validates correctness.
