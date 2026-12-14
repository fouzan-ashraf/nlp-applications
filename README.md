# NLP Applications

Coursework, assignments, and applied Natural Language Processing (NLP) projects developed as part of the **M.Tech in Artificial Intelligence & Machine Learning** program (**BITS Pilani WILP**).

---

## Projects & Assignments

### Assignment 1: Intelligent Spell Checker with Knowledge Graph-Assisted Multilingual Correction
A web-based, context-aware spell-checking system extended with a lightweight multilingual Knowledge Graph for domain-specific correction.

#### Task A — Intelligent Context-Aware Spell Checker
- **Web Interface:** Interactive HTML/JavaScript frontend backed by a Python Flask API displaying highlighted errors, ranked suggestions, and confidence scores on both the UI and terminal.
- **Error Detection & Candidate Generation:** Detects both non-word and real-word contextual errors using Damerau-Levenshtein edit distance (insertions, deletions, substitutions, transpositions) and Double Metaphone phonetic matching.
- **Contextual Ranking & Protection:** Combines lexical/phonetic similarity with a smoothed Bigram Language Model (trained on the NLTK Brown corpus) and Zipf frequency priors. Protects proper nouns, abbreviations, and domain terminology, and retains the original token when confidence falls below threshold.
- **Evaluation:** Benchmarked against a conventional dictionary + edit-distance baseline across a labelled 30-sentence dataset covering 6 error categories.

#### Task B — Knowledge Graph-Assisted Multilingual Correction
- **Domain & Languages:** Healthcare and clinical communication in **English (`en`)** and **Spanish (`es`)**.
- **Knowledge Graph (`NetworkX`):** Models 22 medical entities (conditions, medications, symptoms, specialties, biomarkers), 4 semantic relationship types (`TREATS`, `SYMPTOM_OF`, `MANAGED_BY`, `DIAGNOSED_BY`), clinical aliases/abbreviations, and multilingual labels.
- **Experimental Comparison:** Evaluates **Strategy 1** (Lexical + Contextual) vs. **Strategy 2** (Lexical + Contextual + KG Semantic Coherence) on a labelled 20-sentence clinical & code-switched dataset.

---

## Repository Structure

```text
nlp-applications/
├── README.md
└── intelligent_spell_checker/
    ├── requirements.txt
    ├── app.py                  # Flask backend API (Task A)
    ├── spell_checker.py        # Baseline & Intelligent Spell Checkers (Task A)
    ├── kg_spell_checker.py     # Healthcare Multilingual KG & Strategy 2 (Task B)
    ├── eval_task_a.py          # 30-sentence benchmark: Baseline vs. Proposed
    ├── eval_task_b.py          # 20-sentence benchmark: Strategy 1 vs. Strategy 2
    └── templates/
        └── index.html          # Interactive web frontend
