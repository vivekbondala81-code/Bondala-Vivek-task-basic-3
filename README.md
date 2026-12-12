# Combat Online Plagiarism with AI — TextMatch

Local educational NLP pipeline for screening potential text overlap among supplied reference documents. No internet crawling, automatic source discovery, model downloads or external API keys. Scores are lexical heuristics, not plagiarism probabilities or a misconduct verdict. Verify attribution, quotations and context manually.

## Setup (Python 3.11 or 3.12)

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python evaluate.py
python -m unittest discover -s tests -v
jupyter notebook
```
Open `plagiarism_checker.ipynb` and run all cells. All results are reproducible using included `data/cases.json`. To start the local app:

```bash
python app.py
```
Open http://127.0.0.1:8000. Click Load examples or paste your text and references separated by a line containing `---`. Set threshold and click Check similarity. Download JSON and inspect passage evidence. Interactive API docs at http://127.0.0.1:8000/docs. For CLI export, run (shell wildcard expansion differs by platform; name explicit files on Windows):

```bash
python cli.py --query data/query.txt --sources data/references/01_exact_copy.txt data/references/03_partial_copy.txt --out outputs/custom
```

## Method
1. Validate text (**3 words minimum**, 8,000 characters maximum per text), 1–15 named sources and threshold 0–100.
2. NFKC Unicode normalization, casefold, NLTK regex tokenization. Preserve words including negation; punctuation removed for comparison.
3. Fit pairwise word TF-IDF (1–2 grams) and character TF-IDF (3–5 grams) independently to each document pair; calculate cosine similarity as percentages. Pairwise fitting prevents other sources changing scores but is not corpus-calibrated.
4. Compute RapidFuzz whole-document ratio. Document score = 0.55 × word cosine + 0.30 × character cosine + 0.15 × fuzzy ratio.
5. Compare comparable-length sentence spans and overlapping windows (8–32 words) with RapidFuzz. Eight consecutive exact normalized words qualify as a 100-point passage. Show longest exact span and best passage pair. A high local match does not mean the whole document was copied.
6. Review score = maximum of document score and passage score; normalized identical texts score 100. Flag when rounded score >= adjustable threshold (default 75). The threshold is heuristic, not calibrated.
7. Export CSV and JSON, score charts, sensitivity sweep and confusion matrix. CSV export guards formula-like text fields.

## Dataset and results
Original manually authored query and 12 references, including 7 review-worthy overlap cases (even an attributed quotation and deep paraphrase) and 5 negative cases. Labels represent review-worthy similarity, not misconduct. No external benchmark used. This is a small demonstration, not a held-out benchmark; threshold sweep is descriptive only.

At threshold 75: 6 true positives, 5 true negatives, 0 false positives, 1 false negative (deep paraphrase). Accuracy 91.67%, precision 100%, recall 85.71%, F1 0.9231. An attributed quote is flagged; legitimate citation must be considered manually. Deep paraphrase is missed. No claims of generalization, semantic understanding, plagiarism probability, or production reliability. Scores depend on the text and heuristic. Test on independent examples and benchmark data before practical deployment.

![Scores](outputs/01_similarity_scores.png)
![Application](outputs/web_app_screenshot.png)

16 unit/API tests passed. Notebook executed. Screenshot is Chromium rendering of actual FastAPI test response; live browser network interaction and file download were not exercised. The API binds to localhost only, has no authentication or rate limiting, and is not production hardened. Never paste confidential texts into public services. Local reports contain passages; keep them private if needed.

## File map
`checker.py` similarity pipeline, `cli.py` file input and reports, `evaluate.py` charts and evaluation, `app.py` API, `static/index.html` UI, `data/` original sample texts, `tests/` tests, `outputs/` generated results. No starter URL was supplied, so this is an independent implementation for the current task.

## GitHub submission
Create public repo `plagiarism-checker-task3`. Review files before uploading; do not publish private documents or reports. Run `git init`, `git add .`, `git commit -m "NLP document similarity screening"`, `git branch -M main`, `git remote add origin https://github.com/YOUR_USERNAME/plagiarism-checker-task3.git`, `git push -u origin main`. Submit the actual published repository URL. Publication remains pending.

## References
- https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html
- https://scikit-learn.org/stable/modules/metrics.html
- https://rapidfuzz.github.io/RapidFuzz/Usage/fuzz.html
- https://www.nltk.org/api/nltk.tokenize.html
- https://fastapi.tiangolo.com/tutorial/
- https://docs.github.com/en/get-started
