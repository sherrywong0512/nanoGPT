# Interactive course provenance

This five-module course is an **AI-assisted** learning artifact created before the Learning Lab CLI. It uses real GPT concepts and code excerpts from a small local mini-GPT implementation plus nanoGPT reading notes.

It is **not a line-for-line mirror** of every file in the current `karpathy/nanoGPT` fork. In particular, some data-loading examples use the earlier beginner-friendly `data_utils.py` flow instead of nanoGPT's memmap data scripts.

Use the course to build intuition, then verify exact behavior against the repository's `model.py`, `train.py`, `sample.py`, and the reproducible experiments. The course alone is not evidence that the learner can run or explain the code.

Build from this directory:

```bash
bash build.sh
```

Then open `index.html` together with the same-directory `styles.css` and `main.js`.

