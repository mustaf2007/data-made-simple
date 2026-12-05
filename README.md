# Data Made Simple

**Data Made Simple** is a Streamlit-based data intelligence workspace for uploading, exploring, cleaning, analyzing, modeling and reporting on CSV and Excel datasets.

## Run locally

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Current capabilities

- CSV and Excel upload, preview and blank-record preservation
- Session-local workspace with optional private cloud dataset restore when Supabase is configured
- Dataset profiling, missing-value and duplicate checks
- Deterministic descriptive analysis, missingness, duplicates and correlations
- Interactive Plotly visualizations
- Regression and classification using scikit-learn with holdout evaluation
- Exploratory linear-trend time-series baseline with CSV export (not a validated production forecasting model)
- Predictions using fitted models
- Built-in key-free local assistant for supported dataset questions, with optional Abacus AI chat completion fallback
- Markdown, Excel and PDF report exports
- Optional private saved reports and dashboard snapshots with Supabase
- Five selectable interface themes: Light, Dark, Forest, Ocean and Violet
- Local SQLite metadata and query history
- Optional Supabase email/password authentication, PostgreSQL metadata, private Storage and role-based administration

## Optional integrations

### AI assistant

The built-in assistant works without an API key and answers supported questions using local Python and pandas calculations (including dataset dimensions, column names and types, missing values, duplicates, descriptive statistics and correlations). These local calculations do not send dataset content to an external AI provider.

Optionally set `ABACUSAI_API_KEY` in the environment or Streamlit Community Cloud Secrets to enable Abacus AI for broader natural-language assistance. Never commit credentials. When enabled, the external provider receives a compact dataset profile and a small sample, not the entire file. Do not include confidential or personal data unless your deployment and provider arrangements permit it. If the external provider fails, the app falls back to supported local analysis.

### Supabase

1. Create a Supabase project.
2. Run `supabase/schema.sql` in its SQL Editor.
3. Configure email verification and redirect URLs in Supabase Auth.
4. Add `SUPABASE_URL` and `SUPABASE_ANON_KEY` to Streamlit Community Cloud Secrets (or `.streamlit/secrets.toml` locally).
5. Optionally add `ABACUSAI_API_KEY` for AI functionality.
6. Register through the app.
7. Promote the first administrator in Supabase SQL Editor:

   ```sql
   update public.profiles set role = 'ADMIN' where id = '<auth-user-uuid>';
   ```

Use only the Supabase anon/publishable key in app secrets. Never expose the `service_role` key in the app or repository. Keep Row Level Security enabled and review policies before production use.

## Deploy to Streamlit Community Cloud

1. Publish this project to a GitHub repository (suggested repository name: `data-made-simple`).
2. In Streamlit Community Cloud, create a new app and select that repository, branch and `app.py`.
3. Add required secrets in the app settings. Supabase credentials are needed only if using the cloud backend; the Abacus key is optional.
4. Deploy and verify authentication, uploads, analysis and downloads in the live environment.

## Important scope and verification notes

This is a Streamlit migration and managed-backend adaptation, not a byte-for-byte port of the original Next.js application. The original project used NextAuth, Prisma/PostgreSQL, cloud object storage and Next.js API routes. This build does not yet provide complete parity for every original workflow.

The Supabase integration has not been connected to a real Supabase project in this environment. Live authentication, database permissions, Storage policies and deployment therefore remain unverified. Private cloud dataset restoration and basic saved-report/dashboard management screens are now implemented, but still require validation against a real Supabase project. Dashboard snapshots currently save the selected dataset and overview configuration; they are not a full drag-and-drop dashboard builder. Signed download links and a persistent browser authentication layer are not implemented. Streamlit session state is not a substitute for persistent browser authentication.

The original project's ML page used simulated metrics and predictions; this migration replaces those with fitted scikit-learn models and holdout metrics. The exploratory forecasting baseline is not a validated production time-series model.

## Tests

```bash
pytest -q
```

## Interface design

The interface uses a sidebar workspace, responsive Streamlit-native components and five selectable palettes (Light, Dark, Forest, Ocean and Violet). Theme selection is session-local. Streamlit does not directly reproduce the original React component system or animation primitives.

## Continuous integration

GitHub Actions runs Python compilation and the automated test suite on pushes to `main`/`master` and on pull requests. The workflow is defined in `.github/workflows/tests.yml`.

## Data Cleaning Studio

The Data Cleaning Studio provides preview-first, non-destructive cleaning. It supports exact or selected-column duplicate handling, missing-value removal or imputation (mean, median, mode, or a constant), text trimming and case standardization, and optional IQR-based outlier capping. Users review a cleaning audit and before/after preview, then create a separate cleaned dataset or download a preview as CSV. The original uploaded dataset remains unchanged. Statistical outlier capping is optional and should be used only when justified by the data context.
