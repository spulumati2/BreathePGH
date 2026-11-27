# Publish this repository to GitHub

## Browser method
1. Sign in to GitHub and create a public repository named `BreathePGH` without adding a README or license.
2. Extract this ZIP.
3. In the new repository, choose **Add file → Upload files** and upload the extracted contents (not the enclosing folder).
4. Commit with message: `Initial reproducible BreathePGH research pipeline`.
5. In **About**, add: `Explainable ML for next-day Pittsburgh air-quality risk using public data.`
6. Add topics: `data-science`, `machine-learning`, `air-quality`, `pittsburgh`, `python`, `student-research`.

## Command-line method
```bash
git init
git add .
git commit -m "Initial reproducible BreathePGH research pipeline"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/BreathePGH.git
git push -u origin main
```

Before publicizing results, run the pipeline, inspect every output, replace placeholder language with your actual findings, and commit generated charts selectively.
