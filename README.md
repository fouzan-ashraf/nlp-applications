# Intelligent Spell Checker with Knowledge Graph-Assisted Multilingual Correction

**Course:** Natural Language Processing (NLP) Applications (AIMLCZG519)  
**Assignment:** Assignment 1 — Problem Statement 5  
**Group:** Group 65  
**Program:** M.Tech in Artificial Intelligence & Machine Learning | BITS Pilani WILP

A web-based, context-aware spell-checking workbench built with Python, Flask, NetworkX, NLTK, and vanilla HTML/CSS/JavaScript. The system detects both non-word and real-word contextual spelling errors using statistical language modeling, phonetic indexing, lexical semantics, and ML-based candidate filtering, and extends into domain-specific multilingual correction (English and Spanish) via a Healthcare Knowledge Graph.

---

## Group 65 — Team Members & Contributions

| Member Name | BITS ID | Key Contributions |
| :--- | :--- | :--- |
| **Fouzan Ashraf** | `2025ab05236` | System architecture, core NLP spell-checking engine (`spell_checker.py`), Flask REST API backend (`app.py`), and end-to-end integration |
| **Ganesh Kumar P** | `2025aa05244` | Healthcare multilingual Knowledge Graph & Strategy 2 engine (`kg_spell_checker.py`) and literature synthesis |
| **Chanchal R** | `2025aa05494` | Labelled evaluation datasets (`eval_task_a.py` & `eval_task_b.py`), quantitative benchmarking, Perturbation Experiment (perturbation_experiment.py), Error analysis, and metric verification |
| **Chirag Maheshwari** | `2025aa05580` | Interactive web frontend workbench & SVG Knowledge Graph explorer (`templates/index.html`), virtual lab testing, and technical documentation |

---

## Table of Contents

1. [Assignment Scope & Deliverables](#assignment-scope--deliverables)
2. [System Architecture](#system-architecture)
3. [Core NLP & Knowledge Graph Implementation](#core-nlp--knowledge-graph-implementation)
4. [Web Application Functionality](#web-application-functionality)
5. [REST API Reference](#rest-api-reference)
6. [Repository Structure](#repository-structure)
7. [Virtual Lab Setup & Installation](#virtual-lab-setup--installation)
8. [Execution Instructions](#execution-instructions)
9. [Evaluation Datasets & Metrics](#evaluation-datasets--metrics)
10. [Tech Stack & Troubleshooting](#tech-stack--troubleshooting)

---

## Assignment Scope & Deliverables

* **Problem Statement 5 — Task A (Intelligent Spell Checker):**
  * Web-based frontend and Flask backend supporting multi-sentence input, highlighted error spans, ranked correction suggestions, interactive user controls (accept, reject, choose alternatives), and terminal logging of original text, corrected text, and candidate ranking scores.
  * Multi-signal error detection and ranking combining Damerau-Levenshtein edit distance ($\le 2$), Double Metaphone phonetic similarity, Lidstone-smoothed Bigram Language Model, Zipf frequency priors, WordNet Wu-Palmer semantic coherence, ML profanity filtering, proper noun/acronym/domain protection, and confidence thresholding.
  * Evaluated against a conventional dictionary + edit-distance baseline across a labelled 30-sentence benchmark covering 6 error categories.
* **Problem Statement 5 — Task B (Knowledge Graph-Assisted Multilingual Correction):**
  * Domain-specific **Healthcare Knowledge Graph** (`NetworkX.DiGraph`) with **22 clinical entities**, **19 directed edges** across **4 semantic relationship types** (`TREATS`, `SYMPTOM_OF`, `MANAGED_BY`, `DIAGNOSED_BY`), **English (`en`)** and **Spanish (`es`)** labels for all entities, and clinical abbreviations/aliases.
  * Evaluates **Strategy 1** (Lexical + Contextual) vs. **Strategy 2** (Lexical + Contextual + KG Semantic Coherence) on a labelled 20-sentence dataset spanning clinical and English–Spanish code-switched categories, alongside KG perturbation experiments.

---

## System Architecture

The application follows a modular three-tier architecture separating the interactive browser workbench, the Flask REST API layer, and the dual-mode NLP + Knowledge Graph inference engines:

```text
+-----------------------------------------------------------------------------------+
|                        Web Frontend (templates/index.html)                        |
|  - Spell Workbench (Task A / Task B Mode Switcher, Presets, Random Generator)     |
|  - Interactive Highlighting, Candidate Score Bars, Accept/Reject/Copy Controls    |
|  - Live Evaluation Benchmarks & JSON/CSV Report Exporter                          |
|  - Interactive SVG Healthcare Knowledge Graph Explorer (EN / ES)                  |
+-----------------------------------------+-----------------------------------------+
                                          | JSON over HTTP (REST API)
                                          v
+-----------------------------------------------------------------------------------+
|                           Flask Backend Server (app.py)                           |
|  - Endpoints: /api/check, /api/samples, /api/random, /api/benchmark, /api/kg      |
|  - Terminal Audit Logger (Original Text, Corrected Text, Ranking Score Breakdown) |
+-------------------+---------------------------------------------+-----------------+
                    |                                             |
                    v                                             v
+---------------------------------------+   +---------------------------------------+
|   Task A Engine (spell_checker.py)    |   |  Task B Engine (kg_spell_checker.py)  |
| 1. Regex Tokenizer & Span Preserver   |   | 1. Context Entity Extractor (EN/ES)   |
| 2. Guardrail Filter (Proper Nouns,    |   | 2. NetworkX Healthcare KG (22 Nodes,  |
|    Abbreviations, Domain Terms)       |   |    19 Directed Edges, Spanish Labels, |
| 3. Error Detector (Non-Word &         |   |    Clinical Aliases/Abbreviations)    |
|    Real-Word Confusion Sets)          |   | 3. 1-Hop Graph Coherence Scorer       |
| 4. Candidate Generator (Damerau-      |   |    (TREATS, SYMPTOM_OF, MANAGED_BY,   |
|    Levenshtein <= 2 + Metaphone)      |   |    DIAGNOSED_BY)                      |
| 5. ML Safety Filter (Profanity Check) |   | 4. Hybrid Lexical + Context + KG      |
| 6. Ranker (Bigram LM + WordNet WuP)   |   |    Reranker (gamma = 0.35)            |
+---------------------------------------+   +---------------------------------------+
```

### End-to-End Request Pipeline

1. **Input & Tokenization:** Multi-sentence text submitted from the UI is tokenized into word spans, numbers, punctuation, and whitespace so original formatting and capitalization are preserved during reconstruction.
2. **Protection Guardrails:** Before running error detection, tokens matching domain terminology (`API`, `GPU`, `NLP`, `Kubernetes`, etc.), all-caps acronyms (`len >= 2`), mid-sentence proper nouns, or exact Knowledge Graph entities/aliases (in Task B mode) are exempted from modification.
3. **Detection & Candidate Generation:** Unknown tokens trigger non-word candidate generation (edit distance + phonetic neighbors), while known tokens belonging to real-word confusion sets trigger contextual substitution checks.
4. **Scoring & Thresholding:** Candidates are filtered for appropriateness and ranked using a weighted combination of lexical/phonetic similarity, smoothed bigram language model probability, WordNet semantic relatedness, and (in Task B) Knowledge Graph edge connectivity. If the top candidate does not exceed confidence thresholds, the original word is retained.
5. **Dual Output:** Results are returned to the frontend for interactive review and simultaneously logged to the server terminal.

---

## Core NLP & Knowledge Graph Implementation

### 1. Task A — Intelligent Context-Aware Spell Checker (`spell_checker.py`)

* **Vocabulary Construction:** Built from the union of the NLTK `words` corpus and unigrams extracted from the NLTK `brown` corpus (~50,000+ clean English word forms). Relying on curated corpora rather than noisy web frequencies prevents common web typos (such as `recieve` or `seperate`) from being treated as valid dictionary words.
* **Non-Word & Real-Word Error Detection:**
  * *Non-Word Errors:* Any unprotected alphabetic token absent from `self.vocab` is flagged as a non-word error.
  * *Real-Word Contextual Errors:* Known words belonging to homophone and contextual confusion sets (e.g., `{their, there, they're}`, `{affect, effect}`, `{to, too, two}`, `{desert, dessert}`, `{from, form}`, `{morning, mourning}`) are evaluated against their surrounding sentence context.
* **Candidate Generation (Edit Distance & Phonetics):**
  * Generates all single-edit strings (`_edits1`) covering insertions, deletions, substitutions, and adjacent transpositions, intersected with the valid vocabulary.
  * Queries a pre-indexed Double Metaphone phonetic lookup table (`jellyfish.metaphone`) for phonetically equivalent words within Damerau-Levenshtein distance $\le 2$ (e.g., recovering `school` from `skool`).
  * Expands to Damerau-Levenshtein distance 2 (`_edits2`) when fewer than 3 candidates are found.
* **ML-Based Candidate Safety Filtering (`_filter_inappropriate`):**
  * Uses the pretrained `alt-profanity-check` classifier (`predict_prob`) to score candidate suggestions and automatically exclude offensive or inappropriate dictionary neighbors (probability $\ge 0.65$) without relying on hardcoded word lists.
* **Multi-Signal Candidate Ranking:** Each candidate $c$ for an input word $w$ in sentence $S = (w_1, \dots, w_n)$ is scored across three dimensions:
  1. **Lexical & Phonetic Similarity ($S_{\text{lex}}$):**
     $$S_{\text{lex}}(w, c) = 0.8 \cdot \left(1 - \frac{d_{\text{DL}}(w, c)}{\max(|w|, |c|)}\right) + 0.2 \cdot \mathbb{I}[\text{Metaphone}(w) = \text{Metaphone}(c)]$$
     where $d_{\text{DL}}$ is the Damerau-Levenshtein distance.
  2. **Local Bigram LM + Frequency Prior ($S_{\text{LM}}$):** Trained on the NLTK Brown corpus with Lidstone add-$k$ smoothing ($k = 0.05$):
     $$P(w_i \mid w_{i-1}) = \frac{\text{count}(w_{i-1}, w_i) + k}{\text{count}(w_{i-1}) + k \cdot |V|}$$
     Combined log-probabilities from left and right bigrams ($P(c \mid w_{i-1})$ and $P(w_{i+1} \mid c)$) are normalized to $[0, 1]$ (weight `0.65`) and blended with a normalized `wordfreq` Zipf frequency prior (weight `0.35`).
  3. **Sentence-Wide WordNet Semantic Coherence ($S_{\text{sem}}$):** Computes the average maximum Wu-Palmer similarity (`wup_similarity`) between the candidate's WordNet synsets and the synsets of surrounding content words (`len > 3`) in the sentence, helping disambiguate domain-consistent candidates (e.g., `salt` in *"The chef added fresh slt to the soup"*).
  4. **Combined Final Score ($S_{\text{final}}$):**
     $$S_{\text{ctx}} = 0.75 \cdot S_{\text{LM}} + 0.25 \cdot S_{\text{sem}}$$
     $$S_{\text{final}} = \alpha \cdot S_{\text{lex}} + \beta \cdot S_{\text{ctx}} \quad (\alpha = 0.55,\; \beta = 0.45)$$
* **Confidence-Based Correction Decisions:**
  * *Non-word threshold (`min_confidence = 0.42`):* If $S_{\text{final}} < 0.42$, the original word is retained rather than forcing a low-confidence edit.
  * *Real-word margin (`real_word_margin = 0.14`):* A real-word substitution is recommended only when $S_{\text{ctx}}(\text{candidate}) - S_{\text{ctx}}(\text{original}) \ge 0.14$, minimizing false alarms on valid sentences.

### 2. Task B — Healthcare Multilingual Knowledge Graph (`kg_spell_checker.py`)

* **Graph Schema (`NetworkX.DiGraph`):**
  * **22 Clinical Entities** across 5 semantic categories:
    * *Conditions (8):* `hypertension`, `diabetes`, `asthma`, `migraine`, `pneumonia`, `influenza`, `anemia`, `arthritis`
    * *Medications (7):* `metformin`, `insulin`, `lisinopril`, `albuterol`, `ibuprofen`, `paracetamol`, `amoxicillin`
    * *Symptoms (4):* `fever`, `cough`, `headache`, `dyspnea`
    * *Specialties (2):* `cardiology`, `pulmonology`
    * *Biomarkers (1):* `hemoglobin`
  * **Multilingual Labels & Clinical Aliases:** Every node stores English (`en`) and Spanish (`es`) labels (e.g., `fever` $\leftrightarrow$ `fiebre`, `asthma` $\leftrightarrow$ `asma`, `pneumonia` $\leftrightarrow$ `neumonia`) plus clinical abbreviations/brand aliases (`HTN`, `T2DM`, `hgb`, `salbutamol`, `tylenol`).
  * **19 Directed Semantic Edges** across 4 relation types: `TREATS`, `SYMPTOM_OF`, `MANAGED_BY`, and `DIAGNOSED_BY`.
* **Strategy 2 — KG-Enhanced Candidate Generation & Reranking:**
  1. Extracts exact KG entities present elsewhere in the input sentence as active context nodes $C_{\text{KG}}$.
  2. Expands candidate generation with all KG surface forms (English names, Spanish labels, and single-token aliases) within Damerau-Levenshtein distance $\le 2$.
  3. Assigns a **KG Semantic Score ($S_{\text{KG}}$)**:
     * `1.0` if the candidate shares a direct 1-hop semantic relation with any active context entity in the sentence (e.g., `(metformin)-[:TREATS]->(diabetes)`), surfacing the matched triple in the UI.
     * `0.35` if the candidate is a valid standalone KG entity without a direct 1-hop neighbor in the sentence.
     * `0.0` for non-KG candidates.
  4. Computes the unified Strategy 2 ranking score ($\gamma = 0.35$, threshold $0.45$):
     $$S_{\text{Strategy 2}} = (1 - \gamma) \cdot (\alpha S_{\text{lex}} + \beta S_{\text{ctx}}) + \gamma \cdot S_{\text{KG}}$$

---

## Web Application Functionality

The frontend (`templates/index.html`) is a self-contained single-page application (no external CDN dependencies) defaulting to a clean **Light Theme** with a persistent **Dark Theme** toggle in the top navigation bar.

### Tab 1: Spell Workbench

* **Dual-Engine Mode Switcher:** Switch live between **Task A: Context-Aware NLP** and **Task B: Healthcare KG (EN/ES)**.
* **Sample Library & Random Sentence Generator:** Includes 6 one-click sample presets (*Mixed Errors + Protected Terms*, *Real-Word Contextual*, *Heavy Multi-Error*, *Domain & Proper Nouns*, *Healthcare KG English*, *Healthcare KG EN + Spanish*) and a **Random Test Sentence** button drawing from the labelled evaluation datasets.
* **Real-Time Telemetry Strip:** Displays **Total Words**, **Errors Detected** (broken down by non-word, real-word, and KG entities), **Average Confidence**, and **Inference Latency (ms)**.
* **Color-Coded Error Highlights:** Highlights detected issues directly in the input passage—**Red** for non-word errors, **Amber** for real-word contextual errors, and **Purple** for KG-resolved clinical/multilingual entities. Clicking any highlight scrolls to and focuses its candidate card.
* **Interactive Candidate Cards & Score Bars:** Displays up to 5 ranked candidates per error with visual progress bars for **Lexical**, **Context**, and **KG Boost** scores, plus matched KG relation triples. Users can click any candidate to apply it, click **Keep Original** to reject, or use **Accept All**, **Reject All**, and **Copy Text** on the final output panel.
* **Live Task A Metrics Snapshot:** Displays a persistent summary strip of the 30-sentence Task A benchmark metrics at the bottom of the workbench.

### Tab 2: Evaluation Metrics & Benchmarks

* **Quantitative Comparison Table:** Computes and displays `TP` / `FP` / `FN` / `TN`, **Precision**, **Recall**, **F1-Score**, **$F_{0.5}$-Score**, **Correction Accuracy**, and **False Correction Rate** side-by-side for Task A (Baseline vs. Proposed) and Task B (Strategy 1 vs. Strategy 2).
* **Visual Comparison Charts & Formula Reference:** Renders dual-bar visual comparisons alongside mathematical definitions for all evaluation metrics.
* **Report Export:** One-click **Export JSON** and **Export CSV** buttons download sentence-level predictions and aggregate metrics for reporting.

### Tab 3: Healthcare KG Explorer

* **Interactive Visual Knowledge Graph:** Renders a 3-column SVG graph (`Medications` $\to$ `Conditions` $\to$ `Symptoms & Specialties/Biomarkers`). Clicking any node highlights its 1-hop neighborhood and directed edge labels (`TREATS`, `SYMPTOM_OF`, `MANAGED_BY`, `DIAGNOSED_BY`).
* **Entity Inspector & Live Workbench Integration:** Displays the selected node's English label, Spanish (`es`) translation, clinical aliases, and connected triples, with a **Test in Spell Workbench** button that loads a clinical test sentence in Task B mode.
* **Searchable Entity Directory:** Filter entities by category (`Medication`, `Condition`, `Symptom`, `Specialty`, `Biomarker`) or search by English name, Spanish label, or alias.

---

## REST API Reference

| Endpoint | Method | Parameters / Body | Description |
| :--- | :--- | :--- | :--- |
| `/` | `GET` | — | Serves the web frontend (`templates/index.html`). |
| `/api/check` | `POST` | `{"text": "...", "mode": "task_a" \| "task_b"}` | Runs spell checking, logs results to terminal, and returns tokens, errors, candidate scores, and latency stats. |
| `/api/samples` | `GET` | — | Returns curated multi-sentence sample presets for Task A and Task B. |
| `/api/random` | `GET` | `?mode=task_a` or `?mode=task_b` | Returns a random labelled sentence from `DATASET_TASK_A` or `DATASET_TASK_B`. |
| `/api/benchmark` | `GET` | `?refresh=0` or `?refresh=1` | Evaluates Task A (30 sentences) and Task B (20 sentences) and returns full confusion counts and metrics. |
| `/api/kg` | `GET` | — | Returns all 22 Healthcare KG nodes (with `en`/`es` labels and aliases) and 19 directed edges. |

---

## Repository Structure

```text
nlp-applications/
├── README.md                 # Group 65 documentation, architecture, setup & usage guide
├── requirements.txt          # Pinned Python package dependencies
├── app.py                    # Flask backend server, REST APIs, and terminal logger
├── spell_checker.py          # BaselineSpellChecker & IntelligentSpellChecker (Task A)
├── kg_spell_checker.py       # Healthcare Multilingual KG & KGEnhancedSpellChecker (Task B)
├── eval_task_a.py            # 30-sentence labelled dataset & Task A evaluation script
├── eval_task_b.py            # 20-sentence labelled dataset & Task B Strategy 1 vs. 2 script
├── Group65_NLP_Assignment1_PS5.pdf         # Final Technical Report
├── perturbation_experiment.py # Deterministic KG perturbation experiments (Task B, seed 42)
└── templates/
    └── index.html            # Interactive web UI (Workbench, Benchmarks, KG Explorer)
```

---

## Virtual Lab Setup & Installation

### 1. Clone the Repository

```bash
git clone https://github.com/fouzan-ashraf/nlp-applications.git
cd nlp-applications
```

### 2. Create and Activate a Virtual Environment

```bash
python -m venv venv

# Linux / macOS (Virtual Lab):
source venv/bin/activate

# Windows (Command Prompt / PowerShell):
venv\Scripts\activate
```

### 3. Install Python Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Download Required NLTK Language Resources

Download the `brown` corpus (bigram language model), `words` corpus (clean vocabulary), `wordnet` / `omw-1.4` (Wu-Palmer semantic similarity), and `punkt` / `punkt_tab` tokenizers:

```bash
python -c "import nltk; nltk.download('brown'); nltk.download('words'); nltk.download('wordnet'); nltk.download('omw-1.4'); nltk.download('punkt'); nltk.download('punkt_tab')"
```

**Optional (Local Virtual Lab Directory):** If your lab environment resets user home directories across sessions, download NLTK corpora into a local `./nltk_data` folder:

```bash
python -c "import nltk; [nltk.download(p, download_dir='./nltk_data') for p in ['brown','words','wordnet','omw-1.4','punkt','punkt_tab']]"
```

---

## Execution Instructions

### 1. Run the Web Application

Start the Flask server from the repository root:

```bash
python app.py
```

1. Open `http://127.0.0.1:5000` in your browser.
2. Enter multi-sentence text (or choose a **Quick Sample** / **Random Test Sentence**) and click **Analyze & Check Spelling**.
3. Inspect highlighted errors, ranked suggestions, and final corrected text in the browser, and verify the printed original/corrected text and candidate ranking logs in the terminal.

### 2. Run Command-Line Evaluation Benchmarks

#### Task A Evaluation (30 Sentences — Baseline vs. Proposed)

```bash
python eval_task_a.py
```

Computes token-level `TP`, `FP`, `FN`, `TN`, **Error Detection Precision**, **Recall**, **F1-Score**, **Correction Accuracy**, and **False Correction Rate** for both `BaselineSpellChecker` and `IntelligentSpellChecker`.

#### Task B Evaluation (20 Sentences — Strategy 1 vs. Strategy 2 with KG)

```bash
python eval_task_b.py
```

Compares **Strategy 1** (Lexical + Contextual) against **Strategy 2** (Lexical + Contextual + Healthcare Multilingual KG) across English clinical sentences, clinical abbreviations, and English-Spanish code-switched text, printing sentence-level results and KG relation traces.


#### Task B Knowledge Graph Perturbation Experiments (`perturbation_experiment.py`)

```bash
python perturbation_experiment.py
```

Deterministically evaluates how Strategy 2's exact-sentence accuracy on the 20-sentence Task B dataset responds when the Healthcare Knowledge Graph is modified (fixed SEED = 42 for exact reproducibility). It swaps a perturbed copy of the graph into KGEnhancedSpellChecker, rebuilds the surface-form index, and prints a comparison table across five regimes:

Unperturbed KG — Full 22 nodes, 19 directed edges, EN/ES labels, and clinical aliases (80.0%, 16/20).

Edge Removal (25%) — Randomly drops 5 of 19 directed edges (80.0%, 16/20, no change).

Edge Removal (50%) — Randomly drops 10 of 19 directed edges (80.0%, 16/20, no change).

Spanish / Alias Removal — Strips all Spanish (es) labels and clinical aliases (75.0%, 15/20, -5.0 pts).

Spurious Edge Injection — Injects 4 contradictory TREATS edges such as metformin -> asthma (80.0%, 16/20, no change).

---

## Evaluation Datasets & Metrics

### Labelled Evaluation Datasets

* **Task A (`eval_task_a.py` — 30 Sentences):** Balanced across 6 categories (5 sentences each):
  1. Non-word spelling errors (`recieve`, `independant`, `accomodate`, `goverment`, `seperate`)
  2. Real-word contextual errors (`their`/`there`, `too`/`to`, `affect`/`effect`, `desert`/`dessert`)
  3. Sentences containing multiple spelling errors
  4. Ambiguous correction candidates (`chare`, `brk`, `drss`, `clse`, `slt`)
  5. Proper nouns and domain-specific terminology (`BITS Pilani`, `Flask`, `API`, `Docker`, `Kubernetes`, `MRI`, `ECG`, `ICU`, `PyTorch`, `LLM`)
  6. Grammatically and orthographically correct sentences requiring no modification
* **Task B (`eval_task_b.py` — 20 Sentences):** Covers misspelled clinical terms (`metformn`, `amoxicilin`, `hypertnsion`, `hemoglobn`), ambiguous medical entities (`iboprofen`, `albutrol`, `insuln`), symptom-disease contexts (`fevr` + `influenza`, `cogh` + `pneumonia`), clinical aliases (`HTN`, `cardio`, `hgb`), English-Spanish code-switched sentences (`fiebr`, `metformna`, `asma`, `salbutmol`, `neumologia`, `neumona`), valid domain/multilingual sentences, and out-of-KG medical terms (`sarcoidosis`, `azithromycin`).

### Quantitative Evaluation Metrics

| Metric | Formula | Purpose |
| :--- | :--- | :--- |
| **Error-Detection Precision** | $\frac{TP}{TP + FP}$ | Measures the share of flagged words that are true spelling errors. |
| **Error-Detection Recall** | $\frac{TP}{TP + FN}$ | Measures the share of actual spelling errors successfully detected. |
| **Error-Detection F1-Score** | $\frac{2 \times \text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}$ | Harmonic mean balancing detection precision and recall. |
| **$F_{0.5}$-Score** | $\frac{1.25 \times \text{Precision} \times \text{Recall}}{0.25 \times \text{Precision} + \text{Recall}}$ | Precision-weighted score emphasizing minimal unnecessary edits. |
| **Correction Accuracy** | $\frac{\text{Exact Correct Fixes}}{\text{Total Actual Errors}}$ | Fraction of misspelled words replaced with the exact expected word. |
| **False Correction Rate (FCR)** | $\frac{FP}{FP + TN}$ | Fraction of valid words unnecessarily altered (lower is better). |

---

## Tech Stack & Troubleshooting

* **Backend & NLP:** Python 3.9+, Flask 3.0.3, NLTK 3.9.1 (`brown`, `words`, `wordnet`), Jellyfish 1.1.0 (Damerau-Levenshtein & Double Metaphone), `wordfreq` 3.1.1, NetworkX 3.3, `alt-profanity-check` 1.9.1
* **Frontend:** HTML5, CSS3 (Custom Properties for Light/Dark Themes), Vanilla JavaScript, Inline SVG Graph Renderer

### Common Troubleshooting

* **Port 5000 Already in Use:** Update `port=5000` in `app.py` (e.g., to `port=5001`) and navigate to `http://127.0.0.1:5001`.
* **Initial Startup Delay (~2–3 seconds):** At startup, `IntelligentSpellChecker` trains its bigram language model on the NLTK Brown corpus and constructs the Double Metaphone phonetic index in memory. Subsequent `/api/check` requests execute in a few milliseconds.
* **Browser Tab Icon Caching:** If the custom SVG NLP favicon does not appear immediately after updating `templates/index.html`, perform a hard refresh (`Ctrl + Shift + R` on Linux/Windows or `Cmd + Shift + R` on macOS).
