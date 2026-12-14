# Intelligent Spell Checker with Knowledge Graph-Assisted Multilingual Correction

**NLP Applications – Assignment 1 (Problem Statement 5)**  
M.Tech in Artificial Intelligence & Machine Learning | BITS Pilani WILP

A web-based, context-aware spell-checking application built with Python and Flask, extended with a lightweight multilingual Knowledge Graph for domain-specific clinical correction.

---

## Overview

### Task A — Intelligent Context-Aware Spell Checker
- **Web Interface:** Interactive HTML/JavaScript frontend backed by a Flask API that highlights detected errors, displays ranked suggestions with confidence scores, lets users accept/reject/override corrections, and logs original and corrected text to both the UI and terminal.
- **Error Detection & Candidate Generation:** Detects non-word and real-word contextual errors using Damerau-Levenshtein edit distance (insertions, deletions, substitutions, transpositions) and Double Metaphone phonetic matching.
- **Contextual Ranking & Protection:** Combines lexical/phonetic similarity with a smoothed Bigram Language Model (trained on the NLTK Brown corpus) and Zipf frequency priors. Protects proper nouns, abbreviations, and domain-specific terms, and retains the original word when confidence is below threshold.
- **Evaluation:** Benchmarked against a conventional dictionary + edit-distance baseline across a labelled 30-sentence dataset spanning 6 error categories.

### Task B — Knowledge Graph-Assisted Multilingual Correction
- **Domain & Languages:** Healthcare and clinical communication in **English (`en`)** and **Spanish (`es`)**.
- **Knowledge Graph (`NetworkX`):** Contains 22 medical entities (conditions, medications, symptoms, specialties, biomarkers), 4 relationship types (`TREATS`, `SYMPTOM_OF`, `MANAGED_BY`, `DIAGNOSED_BY`), clinical aliases/abbreviations, and multilingual labels.
- **Experimental Comparison:** Evaluates **Strategy 1** (Lexical + Contextual) vs. **Strategy 2** (Lexical + Contextual + KG Semantic Coherence) on a labelled 20-sentence clinical and code-switched dataset.

---

## Repository Structure

```text
nlp-applications/
├── README.md
├── requirements.txt
├── app.py                  # Flask backend API (Task A)
├── spell_checker.py        # Baseline & Intelligent Spell Checkers (Task A)
├── kg_spell_checker.py     # Healthcare Multilingual KG & Strategy 2 (Task B)
├── eval_task_a.py          # 30-sentence benchmark: Baseline vs. Proposed
├── eval_task_b.py          # 20-sentence benchmark: Strategy 1 vs. Strategy 2
└── templates/
    └── index.html          # Interactive web frontend
