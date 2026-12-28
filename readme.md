# PakNutrition AI — Streamlit Community Cloud

A free-tier, CPU-only RAG application for the scanned **Food Composition Table for Pakistan (2001)**. Ask questions in English, Urdu or Roman Urdu, compare foods, calculate portions, explore traditional food recipes and verify PDF page references.

This release replaces the previous Flask/Render deployment with **Streamlit Community Cloud**. No Render account, web-service payment, Flask, Gunicorn, paid vector database, external embedding service or paid tunnel is required.

## 1. Three project files

| File | Purpose |
| --- | --- |
| `app.py` | Embedded book data, local vector embeddings, FAISS, Groq and Streamlit interface |
| `requirements.txt` | Free Python dependencies |
| `readme.md` | Local testing and free cloud deployment instructions |

The book data is embedded in the Python file: 198 main food entries, 19 nutrient columns, 17 traditional dishes, 9 supplementary profiles and OCR excerpts of the recipes and reference sections. You do not need to upload the original PDF to GitHub. Keep it locally to verify citations.

## 2. Architecture

```mermaid
flowchart TD
    A[Embedded Food Composition Table] --> B[271 structured records and OCR chunks]
    B --> C[Local TF-IDF and feature-hash embeddings]
    C --> D[FAISS index created and cached at app startup]
    Q[Question in Streamlit] --> E[Query vector and food-name matching]
    E --> D
    D --> F[Relevant book evidence]
    Q --> G[Deterministic ranking and portion calculations]
    F --> H[Grounded prompt]
    G --> H
    H --> I[Groq API]
    I --> J[Streamlit answer with PDF references]
```

The embeddings are built on CPU from the embedded source using word and character features and TF-IDF hashing, rather than a downloaded neural embedding model. This saves memory, startup time and API costs. FAISS uses normalized vectors and inner-product search, with exact food/alias matching. The immutable index is cached using `st.cache_resource`, so Streamlit does not rebuild it for every chat interaction. A process restart rebuilds the index without requiring persistent storage.

The question, selected source chunks and any calculation evidence are sent to Groq. The model is instructed to answer only from the book. Each response displays retrieved records and page numbers for verification. Chat history stays in the current Streamlit session; no external database is used.

## 3. Obtain a free Groq key

1. Open [Groq Console](https://console.groq.com/).
2. Sign in, use the free plan and create a key at [API Keys](https://console.groq.com/keys).
3. Copy the key privately.
4. The default Groq model is `openai/gpt-oss-20b`. If it is unavailable on your account, select an available free-plan model in the sidebar.

Do not upgrade to a paid plan or add payment details if you want to remain free. The app does not automatically switch providers or paid models. Groq free usage is rate-limited and depends on account/model availability. If your quota is exhausted, wait for the applicable limit to reset.

**Never commit an actual API key to GitHub.** Use Streamlit Cloud Secrets or the password field in the app sidebar.

## 4. Replace the old GitHub files (website only)

If you already uploaded the original project:

1. Open your existing GitHub repository (for example, `paknutrition-ai`).
2. Click **Add file → Upload files**.
3. Drag in the three updated files with exactly these names: `app.py`, `requirements.txt`, `readme.md`.
4. Ensure they are in the root of the repository, not a nested folder.
5. Write a commit message such as `Convert app to Streamlit Community Cloud`.
6. Click **Commit changes**.

If you have not created a repository, click **+ → New repository** and create one first. You can use a public repository for an easy demo. Do not initialize a separate README if you intend to upload exactly the three provided files. Upload them through the empty repository's file-upload option.

The updated files replace the old Flask version. No Git command is necessary.

## 5. Deploy on Streamlit Community Cloud (free)

1. Open [share.streamlit.io](https://share.streamlit.io/).
2. Sign in or create a Community Cloud account, then connect your GitHub account when asked.
3. Choose **Create app** and the option to deploy an existing GitHub repository.
4. Enter your deployment information:

| Setting | Value |
| --- | --- |
| Repository | Your GitHub username/paknutrition-ai |
| Branch | `main` (or your repository's actual branch) |
| Main file path | `app.py` |
| App URL | Choose an available name |

5. Open **Advanced settings**. Select a supported Python version; Python 3.12 is recommended.
6. In the **Secrets** box, paste TOML configuration:

```toml
GROQ_API_KEY = "gsk_REPLACE_WITH_YOUR_ACTUAL_KEY"
GROQ_MODEL = "openai/gpt-oss-20b"
```

Replace the example key with yours. Keep the quotes. Never paste the private key in GitHub or in this README.

**Optional safer public demo:** Leave the secrets box empty if you want each visitor to provide their own free key. If you configure a shared deployment key, visitor questions consume that key's Groq quota. You can also add or edit the secrets later from the deployed app's settings. The sidebar model field and optional private key field allow overrides.

7. Save Advanced settings and click **Deploy**.
8. Wait for the dependency installation and app startup.
9. Check for the **FAISS ready · 271 indexed records** status in the sidebar.
10. Ask a sample question and confirm the answer includes book evidence. The deployed URL normally uses the `.streamlit.app` domain.

There is **no build command, start command, secret file or Render port setting**. Community Cloud automatically installs the requirements and runs the selected Streamlit file.

Community Cloud is a free hosting service, but usage/resource limits and inactivity behavior still apply. It is not guaranteed to be an always-on production host. No paid upgrade is needed for this demonstration if your account remains on the free plans.

Official documentation:
- [Streamlit Community Cloud](https://docs.streamlit.io/deploy/streamlit-community-cloud)
- [Deploy a Streamlit app](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app)
- [Streamlit Cloud Secrets](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/secrets-management)
- [Groq model availability](https://console.groq.com/docs/models)
- [Groq rate limits](https://console.groq.com/docs/rate-limits)

## 6. Optional local Windows test

Open PowerShell inside the folder containing the three files:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py --self-test
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open the Local URL printed in your terminal (usually `http://localhost:8501`) and enter a free Groq key in the sidebar. Stop the server with Ctrl+C.

You can also use `streamlit run app.py` if Streamlit is installed and available on your PATH.

## 7. Optional free Google Colab backend test

Colab is not needed for Streamlit deployment. You can still verify the index, retrieval and calculations using a free CPU notebook, with no external tunnel or API usage:

```python
from google.colab import files
files.upload()  # Select the three files.
```

```python
%pip install -r /content/requirements.txt
!python /content/app.py --self-test
```

The offline tests use real FAISS and mock the Groq call. For the actual interactive website, use Streamlit Community Cloud or the local Streamlit server rather than relying on Colab's temporary web proxy. Colab sessions may stop when idle; this guide does not require ngrok, LocalTunnel or another tunnel.

## 8. Try these questions

| Question | Intended behavior |
| --- | --- |
| How many calories are in 100 g boiled rice? | Specific main row: 163 kcal, PDF 13–14 |
| How many calories are in 200 g cooked rice? | 163 × 2 = 326 kcal |
| Compare protein and calcium in cow milk and buffalo milk. | Find the two milk varieties |
| Which fruit has the highest vitamin C? | Full fruit category comparison: guava, 217 mg per 100 g, PDF 29–30 |
| Which traditional dish has the highest protein? | Ranking over the traditional dishes |
| How many calories are in 100 g biryani? | Traditional profile: 197 kcal, PDF 57 |
| What is the recipe for biryani? | Recipe appendix, PDF 65 |
| Chawal mein calories kitni hain? | Roman Urdu search |
| What is the nutritional composition of palak? | Local-name matching |
| Who won a football match yesterday? | Outside-book question; should decline |

Source identifiers: F = main food table; D = traditional dishes; S = supplementary profiles; P = OCR excerpts. PDF page numbers refer to the PDF viewer, not necessarily the printed page number. Expand the book evidence panel to see the records sent to the model.

## 9. Troubleshooting

| Problem | Solution |
| --- | --- |
| No API key | Add one in the sidebar or Streamlit Secrets |
| Authentication failed | Check your free Groq API key |
| Groq limit reached | Wait for the free quota reset; do not upgrade if you want free-only use |
| Model not found | Change model ID to one supported by your Groq account |
| ModuleNotFoundError | Check that the updated requirements file is in the repository root |
| App is running the old Flask version | Confirm the latest GitHub commit replaced the previous Python file |
| Python dependency build fails | Choose a supported Python 3.12 version and redeploy |
| No answer or poor match | Specify exact food, preparation, nutrient and grams; verify PDF source |
| App is sleeping | Open the app and allow it to wake or reboot it in Community Cloud |

## 10. Limits and responsible use

- The source is a historical scanned 2001 food composition reference, not a clinical or up-to-date nutrition database. Source tables were transcribed and have not been independently verified cell by cell. Inaccurate/unclear OCR, typographical errors and unusual entries can remain. The unreadable statistical appendix image on PDF page 68 is not reliably transcribed.
- Missing values are kept distinct from zero. The book's reported unit is preserved. Iodine ppm is a concentration, not an amount to multiply by serving size.
- Exact portion calculations need an edible weight in grams. Raw, boiled, fried and prepared dishes are distinct records. For global single-nutrient rankings, the app scans eligible rows instead of using only the top retrieved excerpts.
- RAG reduces hallucinations but does not eliminate them. Verification against the cited source is necessary; the app cannot promise a correct response to every question.
- Historical data is not medical advice, individualized dietary advice, disease treatment or infant-feeding guidance.
- Queries and excerpts go to Groq when a question is submitted. Do not enter sensitive personal health information. No API key is stored in the repository or CSV, and visitor credentials are not part of the chat history or the cached index. A public deployment key shares your quota with visitors; use per-user keys if needed.
- The offline self-test and Streamlit UI test do not consume Groq credits; live Groq usage and actual cloud deployment require your account.

## 11. Update your app

Commit changes to the three files via GitHub. Streamlit Community Cloud automatically picks up revisions, or use the app's management controls to reboot when needed. The FAISS index rebuilds upon process restart.

---
Source: user-provided scanned *Food Composition Table for Pakistan* (2001).
