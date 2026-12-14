import random
import re
import time
from flask import Flask, render_template, request, jsonify
from spell_checker import BaselineSpellChecker, IntelligentSpellChecker
from kg_spell_checker import KGEnhancedSpellChecker
from eval_task_a import DATASET_TASK_A, tokenize_words
from eval_task_b import DATASET_TASK_B

app = Flask(__name__)

# Initialize engines once at startup
baseline_checker = BaselineSpellChecker()
intelligent_checker = IntelligentSpellChecker()
kg_checker = KGEnhancedSpellChecker(base_checker=intelligent_checker)
BENCHMARK_CACHE = None

SAMPLE_PRESETS = [
    {
        "id": "mixed",
        "label": "Mixed Errors + Protected Terms",
        "mode": "task_a",
        "text": "The team will recieve the report tomorrow. Their is a new GPU cluster at BITS Pilani, and we must seperate the logs before deploying the API."
    },
    {
        "id": "real_word",
        "label": "Real-Word Contextual",
        "mode": "task_a",
        "text": "Their is a positive affect on performance when you send the report too the manager. We will eat desert after dinner."
    },
    {
        "id": "multi_typo",
        "label": "Heavy Multi-Error",
        "mode": "task_a",
        "text": "Thier new adress is very diferent. The studnet forgot his notebok at skool after wrting a beatiful essay."
    },
    {
        "id": "protected",
        "label": "Domain & Proper Nouns (Clean)",
        "mode": "task_a",
        "text": "Dr. Chetana teaches NLP at BITS Pilani. We deployed PyTorch and Flask on Kubernetes using Docker."
    },
    {
        "id": "clinical_en",
        "label": "Healthcare KG (English)",
        "mode": "task_b",
        "text": "The patient takes metformn for diabetes and amoxicilin for pneumonia. Check hgb levels to rule out anemia."
    },
    {
        "id": "clinical_es",
        "label": "Healthcare KG (EN + Spanish)",
        "mode": "task_b",
        "text": "The patient has fiebr and needs paracetamol. She has asma and uses salbutmol, while he visited neumologia for neumona."
    }
]


def compute_metrics(dataset, checker_fn):
    """Computes Precision, Recall, F1, F0.5, Correction Accuracy, FCR, and TP/FP/FN/TN."""
    tp = fp = fn = tn = correct_fixes = total_err = 0
    rows = []

    for item in dataset:
        orig, exp = item[0], item[1]
        cat = item[-1]
        pred = checker_fn(orig)["corrected"]

        for o, e, p in zip(tokenize_words(orig), tokenize_words(exp), tokenize_words(pred)):
            actual = (o.lower() != e.lower())
            predicted = (o.lower() != p.lower())
            if actual:
                total_err += 1
                if predicted:
                    tp += 1
                    if p.lower() == e.lower():
                        correct_fixes += 1
                else:
                    fn += 1
            else:
                if predicted:
                    fp += 1
                else:
                    tn += 1

        rows.append({
            "category": cat,
            "original": orig,
            "expected": exp,
            "predicted": pred,
            "exact_match": pred.lower() == exp.lower()
        })

    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    f05 = (1.25 * prec * rec / (0.25 * prec + rec)) if (0.25 * prec + rec) else 0.0
    acc = correct_fixes / total_err if total_err else 0.0
    fcr = fp / (fp + tn) if (fp + tn) else 0.0
    exact_sents = sum(1 for r in rows if r["exact_match"])

    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "correct_fixes": correct_fixes,
        "total_errors": total_err,
        "precision": round(prec * 100, 2),
        "recall": round(rec * 100, 2),
        "f1": round(f1 * 100, 2),
        "f05": round(f05 * 100, 2),
        "accuracy": round(acc * 100, 2),
        "fcr": round(fcr * 100, 2),
        "exact_sentences": exact_sents,
        "exact_pct": round(exact_sents / len(dataset) * 100, 2),
        "rows": rows
    }


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/samples", methods=["GET"])
def get_samples():
    return jsonify({"presets": SAMPLE_PRESETS})


@app.route("/api/random", methods=["GET"])
def get_random_sentence():
    mode = request.args.get("mode", "task_a")
    if mode == "task_b":
        orig, exp, lang, cat = random.choice(DATASET_TASK_B)
        return jsonify({"text": orig, "expected": exp, "category": f"{cat} ({lang})", "mode": "task_b"})
    orig, exp, cat = random.choice(DATASET_TASK_A)
    return jsonify({"text": orig, "expected": exp, "category": cat, "mode": "task_a"})


@app.route("/api/check", methods=["POST"])
def check_spelling():
    data = request.get_json()
    text = data.get("text", "")
    mode = data.get("mode", "task_a")

    t0 = time.perf_counter()
    if mode == "task_b":
        result = kg_checker.check_text(text)
    else:
        result = intelligent_checker.check_text(text)
        result["kg_context_nodes"] = []
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)

    words = [t for t in result["tokens"] if re.match(r"^[A-Za-z']+$", t)]
    avg_conf = (
        round(sum(e["candidates"][0]["final_score"] for e in result["errors"]) / len(result["errors"]), 4)
        if result["errors"] else 1.0
    )

    result["mode"] = mode
    result["stats"] = {
        "word_count": len(words),
        "error_count": len(result["errors"]),
        "non_word_count": sum(1 for e in result["errors"] if e["error_type"] == "non-word"),
        "real_word_count": sum(1 for e in result["errors"] if e["error_type"] == "real-word"),
        "kg_entity_count": sum(1 for e in result["errors"] if e["error_type"] == "kg-entity"),
        "avg_confidence": avg_conf,
        "elapsed_ms": elapsed_ms
    }

    print("\n" + "=" * 65)
    print(f"MODE          : {mode.upper()} ({elapsed_ms} ms)")
    print(f"ORIGINAL TEXT : {result['original']}")
    print(f"CORRECTED TEXT: {result['corrected']}")
    print(f"ERRORS FOUND  : {len(result['errors'])}")
    for err in result["errors"]:
        top = err["candidates"][0]
        print(f"  - [{err['error_type']}] '{err['original']}' -> '{err['recommended']}' "
              f"(Final: {top['final_score']}, Lex: {top['lexical_score']}, Ctx: {top['context_score']})")
    print("=" * 65 + "\n")

    return jsonify(result)


@app.route("/api/kg", methods=["GET"])
def get_kg_data():
    nodes = [
        {
            "id": nid,
            "type": attrs.get("type", "Entity"),
            "en": attrs.get("labels", {}).get("en", nid),
            "es": attrs.get("labels", {}).get("es", ""),
            "aliases": attrs.get("aliases", [])
        }
        for nid, attrs in kg_checker.kg.nodes(data=True)
    ]
    edges = [
        {"source": u, "target": v, "relation": d.get("relation", "")}
        for u, v, d in kg_checker.kg.edges(data=True)
    ]
    return jsonify({"nodes": nodes, "edges": edges})


@app.route("/api/benchmark", methods=["GET"])
def run_benchmark():
    global BENCHMARK_CACHE
    force = request.args.get("refresh", "0") == "1"
    if BENCHMARK_CACHE is None or force:
        BENCHMARK_CACHE = {
            "task_a": {
                "baseline": compute_metrics(DATASET_TASK_A, baseline_checker.check_text),
                "proposed": compute_metrics(DATASET_TASK_A, intelligent_checker.check_text),
                "dataset_size": len(DATASET_TASK_A)
            },
            "task_b": {
                "strategy_1": compute_metrics(DATASET_TASK_B, intelligent_checker.check_text),
                "strategy_2": compute_metrics(DATASET_TASK_B, kg_checker.check_text),
                "dataset_size": len(DATASET_TASK_B)
            }
        }
    return jsonify(BENCHMARK_CACHE)


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
