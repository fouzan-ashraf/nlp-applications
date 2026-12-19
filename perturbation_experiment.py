"""Knowledge Graph perturbation experiments for Task B (Strategy 2).

Measures how Strategy 2's exact-sentence accuracy on the 20-sentence Task B
dataset degrades when the Healthcare KG is damaged. Each regime builds a
modified copy of the graph, swaps it into the KG-enhanced checker, and re-runs
the evaluation. All perturbations are deterministic (fixed seed) so the numbers
reproduce exactly.

Regimes:
  1. Unperturbed KG        -- full 22 nodes / 19 edges, EN/ES labels + aliases
  2. Edge Removal (25%)    -- drop ~25% of directed semantic edges
  3. Edge Removal (50%)    -- drop ~50% of directed semantic edges
  4. Spanish / Alias Removal -- drop every Spanish (es) label and clinical alias
  5. Spurious Edge Injection -- add contradictory TREATS edges (wrong drug->condition)

Run:  python perturbation_experiment.py
"""

import copy
import random

from spell_checker import IntelligentSpellChecker
from kg_spell_checker import build_healthcare_kg, KGEnhancedSpellChecker
from eval_task_b import DATASET_TASK_B

SEED = 42


def _rebuild_surface_index(checker):
    """Recompute the checker's surface-form lookup after its graph is swapped."""
    checker.surface_to_node = {}
    for node, data in checker.kg.nodes(data=True):
        checker.surface_to_node[node.lower()] = node
        for _, lbl in data.get("labels", {}).items():
            checker.surface_to_node[lbl.lower()] = node
        for alias in data.get("aliases", []):
            checker.surface_to_node[alias.lower()] = node
    checker.kg_terms = set(checker.surface_to_node.keys())


# --- Perturbations: each returns (perturbed_graph, description) ---------------

def perturb_none(graph):
    return copy.deepcopy(graph), "full 22 nodes / 19 edges, EN/ES labels & aliases"


def perturb_remove_edges(graph, frac):
    g = copy.deepcopy(graph)
    edges = sorted(g.edges())
    k = round(len(edges) * frac)
    to_remove = random.Random(SEED).sample(edges, k)
    g.remove_edges_from(to_remove)
    return g, f"removed {k}/{len(edges)} directed edges"


def perturb_remove_spanish_aliases(graph):
    g = copy.deepcopy(graph)
    for _, data in g.nodes(data=True):
        if "labels" in data and "es" in data["labels"]:
            del data["labels"]["es"]
        data["aliases"] = []
    return g, "removed all Spanish (es) labels and aliases"


def perturb_inject_spurious(graph):
    g = copy.deepcopy(graph)
    spurious = [
        ("metformin", "asthma", "TREATS"),
        ("albuterol", "diabetes", "TREATS"),
        ("lisinopril", "pneumonia", "TREATS"),
        ("amoxicillin", "migraine", "TREATS"),
    ]
    for u, v, rel in spurious:
        g.add_edge(u, v, relation=rel)
    return g, f"injected {len(spurious)} contradictory TREATS edges"


# --- Evaluation ---------------------------------------------------------------

def exact_sentence_accuracy(checker):
    """Fraction of Task B sentences corrected to exactly the expected string."""
    correct = 0
    for orig, exp, _lang, _cat in DATASET_TASK_B:
        pred = checker.check_text(orig)["corrected"]
        correct += int(pred.lower() == exp.lower())
    return correct, len(DATASET_TASK_B)


def run_regime(name, base_checker, base_graph, perturb_fn):
    graph, desc = perturb_fn(base_graph)
    checker = KGEnhancedSpellChecker(base_checker=base_checker)
    checker.kg = graph
    _rebuild_surface_index(checker)
    correct, total = exact_sentence_accuracy(checker)
    return {
        "name": name,
        "description": desc,
        "correct": correct,
        "total": total,
        "accuracy": correct / total,
    }


def main():
    base_checker = IntelligentSpellChecker()
    base_graph = build_healthcare_kg()

    regimes = [
        ("Unperturbed KG", perturb_none),
        ("Edge Removal (25%)", lambda g: perturb_remove_edges(g, 0.25)),
        ("Edge Removal (50%)", lambda g: perturb_remove_edges(g, 0.50)),
        ("Spanish / Alias Removal", perturb_remove_spanish_aliases),
        ("Spurious Edge Injection", perturb_inject_spurious),
    ]

    results = [run_regime(name, base_checker, base_graph, fn) for name, fn in regimes]
    baseline = results[0]["accuracy"]

    print("\nKnowledge Graph Perturbation Experiments (Task B, Strategy 2)")
    print("=" * 78)
    print(f"{'Perturbation Regime':<26}{'Sentence Accuracy':<20}{'Delta vs full KG':<16}{'Edges'}")
    print("-" * 78)
    for r in results:
        pct = f"{r['accuracy'] * 100:.1f}% ({r['correct']}/{r['total']})"
        delta = "--" if r is results[0] else f"{(r['accuracy'] - baseline) * 100:+.1f} pts"
        print(f"{r['name']:<26}{pct:<20}{delta:<16}{r['description']}")
    print("=" * 78)


if __name__ == "__main__":
    main()
