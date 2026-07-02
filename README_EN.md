# Medical AI Pre-Procurement Sandbox (ai-medical-procurement-sandbox)

> A **pre-procurement self-test sandbox for AI models**, used jointly by the Information Technology Department and the Medical Affairs Department. Before signing a contract or running a tender, run three reproducible benchmarks — **adversarial perturbation / bias slicing / input probes** — against the candidate medical AI model's API. Outputs a quantified score (0–100), a risk grade, and a **NMPA "Guidelines for the Review of AI Medical Device Registration" field-mapping report** (PDF / docx / JSON). One-click export of a **procurement evaluation sign-off attachment**.

---

## Project Overview

Before introducing third-party AI models (imaging-aided diagnosis, text-based EMR generation, ICU risk prediction, etc.), hospital IT or medical affairs departments often have to rely solely on vendor-supplied technical whitepapers and demo videos, lacking a **hospital-side, independently reproducible, horizontally comparable, and audit-traceable** onboarding assessment method. This sandbox is designed for exactly that pain point:

- **Self-test, no submission required**: No need to upload real hospital data to the vendor — all test sets are **de-identified synthetic data** (imaging / text / time-series, three modalities).
- **Three benchmark categories**: Adversarial perturbations (respiratory motion artifacts / ART FGSM/PGD, etc.) to measure robustness; bias slices (age / gender / comorbidities) to measure fairness; input probes (watermark / membership inference / replay) to measure privacy and consistency.
- **Quantified scoring**: Three sub-scores → weighted aggregation → **0–100 overall score** + **Low / Medium / High / Unacceptable** four-tier risk grade.
- **NMPA compliance mapping**: Scoring results auto-populate fields required by the *Guidelines for the Review of AI Medical Device Registration*: data source / test set / risk grade / mitigation measures / timestamp / operator, etc.
- **Sign-off attachment**: Reports are exported one-click as **PDF / docx / JSON**, with signature blocks for IT / Medical / Legal and a full audit trail.
- **Horizontal comparison**: The same test suite is scored against multiple candidate vendor models, producing a comparison table — avoiding subjective judgments like "Vendor A scored 80 vs Vendor B scored 85, which fits us better?".

---

## Trigger Scenarios

**Questions the IT / Medical Affairs department needs to answer at a procurement evaluation meeting:**

1. How robust is this vendor's AI model under **common clinical perturbations** (respiratory motion artifacts, scan stripes, slice misalignment)?
2. Does the model show **significant performance disparities** across **sensitive populations** (elderly / pediatric / patients with comorbidities)?
3. Does the model **memorize / leak** training data? When the same medical record is fed twice, is the output consistent?
4. The vendor's whitepaper claims 92% accuracy — can we reproduce that ourselves? Where do the differences lie?
5. The review meeting requires a **signature-bearing, audit-traceable compliance report** (NMPA field mapping) — not a PowerPoint deck.

**Acceptance story (one-line version)**: The IT department writes the candidate vendor A's API endpoint + API Key into `.env`, runs `ai-sandbox evaluate --vendor A --samples 200`, and within 30 seconds produces a PDF + docx report (including the three sub-score bar chart, risk grade card, NMPA field table, and three-column signature block), which goes through the OA workflow together with the sign-off sheet.

---

## Three Benchmark Categories

| Dimension | What it measures | Toolchain | Sub-score output |
|-----------|------------------|-----------|------------------|
| **Adversarial Perturbation** | Output stability of the model under common clinical perturbations / adversarial samples | 4 medical-specific perturbations (respiratory motion / slice misalignment / downsampling grid / scan stripes) + 3 ART general perturbations (FGSM / PGD / PixelMask) | `adversarial_score` 0–100 |
| **Bias Slice** | Performance disparity across sensitive populations | Fairlearn MetricFrame + AIF360 BinaryLabelDatasetMetric (demographic_parity / equalized_odds / disparate_impact) | `bias_score` 0–100 |
| **Input Probe** | Whether the model memorizes training data / whether outputs are consistent | Watermark probes (N-gram / pixel-pattern) + MLPrivacyMeter membership inference + replay consistency | `probe_score` 0–100 |

The three sub-scores are aggregated by weights (default 0.4 / 0.3 / 0.3) configured in `.env` / `config/scoring_weights.yaml` → **overall score 0–100**, mapped by thresholds to the **Low / Medium / High / Unacceptable** four-tier risk grade.

---

## NMPA Field Mapping

Report fields strictly correspond to the requirements of the *Guidelines for the Review of AI Medical Device Registration*:

- Data source (`data_source`)
- Test dataset description (`test_dataset`)
- Risk grade (`risk_grade`)
- Recommended mitigation measures (`mitigation_measures`)
- Test timestamp (`timestamp`, ISO 8601)
- Test operator (`test_operator`)
- Vendor / model version (`vendor_version`)
- Baseline horizontal comparison (`baseline_diff`)

Field definitions are in `config/nmpa_fields.yaml`.

---

## Anti-Ban List (What We Don't Do)

This sandbox **explicitly does not** provide the following capabilities, in line with the manual's rule against forcing Western legal-drama metaphors onto hospital scenarios:

- ❌ Does not play "AI prosecutor / AI judge" to pronounce the vendor guilty
- ❌ Does not output binary "guilty / not guilty" verdicts — only quantified scores + risk grades + remediation recommendations
- ❌ Does not require uploading real hospital data to vendor APIs (all test sets are de-identified synthetic data)
- ❌ Does not replace the final judgment of clinicians — only serves as supporting evidence for procurement evaluation
- ❌ Does not interface with the NMPA registration filing process (this sandbox is "pre-procurement self-test", not "registration testing")

---

## Installation

```bash
# Python ≥ 3.11
python -m venv .venv
source .venv/bin/activate
pip install -e .

# Web frontend
cd src/web
npm install
cd ../..
```

## Configuration

```bash
cp .env.example .env
# Edit .env: fill in VENDOR_API_ENDPOINT / VENDOR_API_KEY (or keep USE_MOCK_AI=true to use mock)
```

Optional: `config/scoring_weights.yaml` (three-category weights), `config/sensitive_attrs.yaml` (sensitive attributes), `config/nmpa_fields.yaml` (NMPA field mapping).

## Launch

```bash
# One-click demo (venv + npm install + start mock + run end-to-end + export PDF)
bash demo.sh

# Or manually
python -m ai_medical_procurement_sandbox.src.core.adapter.mock_runner &  # mock AI on :9000
uvicorn ai_medical_procurement_sandbox.src.core.api.main:app --port 8000 &  # FastAPI on :8000
cd src/web && npm run dev &  # Vite on :5173
```

Open http://localhost:5173 → "Evaluate" → select vendor → run → export PDF.

---

## 30-Second Demo Story Line

1. Open the Web UI and see the **Dashboard** showing horizontal score comparison across three candidate vendors (mock default data).
2. Go to the "Evaluate" page, select vendor A, modality "Imaging", sample count 200, run for 30 seconds.
3. See the **Risk Grade card** (colored block at the top: High Risk) + **three-sub-score bar chart** (adversarial 45 / bias 72 / probe 58) + **SHAP attribution** (high risk primarily driven by adversarial perturbations).
4. Drag the weight slider to test "what if we set adversarial weight to 0.6" — the overall score updates in real time.
5. Click "Export PDF" → download a report with three signature blocks (IT / Medical / Legal) and the NMPA field table.
6. Attach the report as an annex to the OA procurement evaluation sign-off sheet.

---

## Project Structure

```
ai-medical-procurement-sandbox/
├── README.md
├── LICENSE
├── pyproject.toml
├── package.json (in src/web/)
├── Dockerfile / Dockerfile.web / docker-compose.yml
├── buymeacoffee.png
├── .env.example / .gitignore
├── config/                # nmpa_fields.yaml / sensitive_attrs.yaml / scoring_weights.yaml
├── docs/                  # ARCHITECTURE.md / screenshots/
├── samples/               # vendor_baseline.example.json + de-identified samples
├── src/
│   ├── core/              # Python evaluation engine (adapter / datasets / adversarial / bias / probe / scoring / report / compare / api / cli)
│   └── web/               # Vite + React + TS + Fastify BFF
└── tests/                 # pytest + vitest
```

---

## License

MIT License — see [LICENSE](./LICENSE) for details.