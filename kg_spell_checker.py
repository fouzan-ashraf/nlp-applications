import re
import networkx as nx
import jellyfish
from spell_checker import IntelligentSpellChecker, STRUCTURAL_WORDS_SKIP


def build_healthcare_kg():
    """
    Domain-specific Healthcare Knowledge Graph (22 entities, 4 relation types,
    multilingual English/Spanish labels, and clinical abbreviations/aliases).
    """
    G = nx.DiGraph()

    entities = [
        # Conditions (8)
        ("hypertension", {"type": "Condition", "labels": {"en": "hypertension", "es": "hipertension"}, "aliases": ["htn", "high blood pressure"]}),
        ("diabetes", {"type": "Condition", "labels": {"en": "diabetes", "es": "diabetes"}, "aliases": ["dm", "t2dm"]}),
        ("asthma", {"type": "Condition", "labels": {"en": "asthma", "es": "asma"}, "aliases": []}),
        ("migraine", {"type": "Condition", "labels": {"en": "migraine", "es": "migrana"}, "aliases": []}),
        ("pneumonia", {"type": "Condition", "labels": {"en": "pneumonia", "es": "neumonia"}, "aliases": []}),
        ("influenza", {"type": "Condition", "labels": {"en": "influenza", "es": "gripe"}, "aliases": ["flu"]}),
        ("anemia", {"type": "Condition", "labels": {"en": "anemia", "es": "anemia"}, "aliases": []}),
        ("arthritis", {"type": "Condition", "labels": {"en": "arthritis", "es": "artritis"}, "aliases": []}),

        # Medications (7)
        ("metformin", {"type": "Medication", "labels": {"en": "metformin", "es": "metformina"}, "aliases": ["glucophage"]}),
        ("insulin", {"type": "Medication", "labels": {"en": "insulin", "es": "insulina"}, "aliases": []}),
        ("lisinopril", {"type": "Medication", "labels": {"en": "lisinopril", "es": "lisinopril"}, "aliases": []}),
        ("albuterol", {"type": "Medication", "labels": {"en": "albuterol", "es": "salbutamol"}, "aliases": []}),
        ("ibuprofen", {"type": "Medication", "labels": {"en": "ibuprofen", "es": "ibuprofeno"}, "aliases": ["advil"]}),
        ("paracetamol", {"type": "Medication", "labels": {"en": "paracetamol", "es": "paracetamol"}, "aliases": ["acetaminophen", "tylenol"]}),
        ("amoxicillin", {"type": "Medication", "labels": {"en": "amoxicillin", "es": "amoxicilina"}, "aliases": ["amox"]}),

        # Symptoms (4)
        ("fever", {"type": "Symptom", "labels": {"en": "fever", "es": "fiebre"}, "aliases": ["pyrexia"]}),
        ("cough", {"type": "Symptom", "labels": {"en": "cough", "es": "tos"}, "aliases": []}),
        ("headache", {"type": "Symptom", "labels": {"en": "headache", "es": "cefalea"}, "aliases": []}),
        ("dyspnea", {"type": "Symptom", "labels": {"en": "dyspnea", "es": "disnea"}, "aliases": ["shortness of breath"]}),

        # Specialties / Biomarkers (3)
        ("cardiology", {"type": "Specialty", "labels": {"en": "cardiology", "es": "cardiologia"}, "aliases": ["cardio"]}),
        ("pulmonology", {"type": "Specialty", "labels": {"en": "pulmonology", "es": "neumologia"}, "aliases": []}),
        ("hemoglobin", {"type": "Biomarker", "labels": {"en": "hemoglobin", "es": "hemoglobina"}, "aliases": ["hb", "hgb"]}),
    ]

    for node_id, attrs in entities:
        G.add_node(node_id, **attrs)

    relations = [
        ("metformin", "diabetes", "TREATS"),
        ("insulin", "diabetes", "TREATS"),
        ("lisinopril", "hypertension", "TREATS"),
        ("albuterol", "asthma", "TREATS"),
        ("ibuprofen", "migraine", "TREATS"),
        ("ibuprofen", "arthritis", "TREATS"),
        ("paracetamol", "fever", "TREATS"),
        ("paracetamol", "headache", "TREATS"),
        ("amoxicillin", "pneumonia", "TREATS"),
        ("fever", "influenza", "SYMPTOM_OF"),
        ("fever", "pneumonia", "SYMPTOM_OF"),
        ("cough", "pneumonia", "SYMPTOM_OF"),
        ("cough", "asthma", "SYMPTOM_OF"),
        ("headache", "migraine", "SYMPTOM_OF"),
        ("dyspnea", "asthma", "SYMPTOM_OF"),
        ("hypertension", "cardiology", "MANAGED_BY"),
        ("asthma", "pulmonology", "MANAGED_BY"),
        ("pneumonia", "pulmonology", "MANAGED_BY"),
        ("anemia", "hemoglobin", "DIAGNOSED_BY"),
    ]

    for u, v, rel in relations:
        G.add_edge(u, v, relation=rel)

    return G


class KGEnhancedSpellChecker:
    """
    Strategy 2: Unified Task B engine incorporating Knowledge Graph entities,
    clinical aliases, multilingual (EN/ES) labels, 1-hop graph relationships,
    and multi-sentence real-word contextual error detection.
    """

    def __init__(self, base_checker=None, gamma=0.35):
        self.base_checker = base_checker or IntelligentSpellChecker()
        self.kg = build_healthcare_kg()
        self.gamma = gamma

        self.surface_to_node = {}
        for node, data in self.kg.nodes(data=True):
            self.surface_to_node[node.lower()] = node
            for _, lbl in data.get("labels", {}).items():
                self.surface_to_node[lbl.lower()] = node
            for alias in data.get("aliases", []):
                self.surface_to_node[alias.lower()] = node

        self.kg_terms = set(self.surface_to_node.keys())

    def extract_context_entities(self, tokens):
        found = set()
        for t in tokens:
            low = t.lower()
            if low in self.surface_to_node:
                found.add(self.surface_to_node[low])
        return found

    def kg_relation_score(self, candidate, context_nodes):
        """Returns (score, list_of_matched_relations) based on 1-hop KG connectivity."""
        low = candidate.lower()
        if low not in self.surface_to_node:
            return 0.0, []

        cand_node = self.surface_to_node[low]
        matched_rels = []
        for ctx_node in context_nodes:
            if ctx_node == cand_node:
                continue
            if self.kg.has_edge(cand_node, ctx_node):
                rel = self.kg[cand_node][ctx_node]["relation"]
                matched_rels.append(f"({cand_node})-[:{rel}]->({ctx_node})")
            elif self.kg.has_edge(ctx_node, cand_node):
                rel = self.kg[ctx_node][cand_node]["relation"]
                matched_rels.append(f"({ctx_node})-[:{rel}]->({cand_node})")

        if matched_rels:
            return 1.0, matched_rels
        return 0.35, [f"Entity({cand_node})"]

    def check_text(self, text):
        raw_tokens = re.findall(r"[A-Za-z']+|\d+|[^\w\s]|\s+", text)
        word_positions = [i for i, t in enumerate(raw_tokens) if re.match(r"^[A-Za-z']+$", t)]
        sentence_words = [raw_tokens[i].lower() for i in word_positions]
        context_nodes = self.extract_context_entities([raw_tokens[i] for i in word_positions])

        errors = []
        corrected_tokens = list(raw_tokens)

        for pos_idx, tok_idx in enumerate(word_positions):
            tok = raw_tokens[tok_idx]
            low = tok.lower()

            if low in self.kg_terms:
                continue

            is_start = (pos_idx == 0) or (
                tok_idx > 0 and any(p in "".join(raw_tokens[word_positions[pos_idx - 1] + 1:tok_idx]) for p in ".!?")
            )
            if self.base_checker._is_protected(tok, is_start):
                continue

            prev_w = raw_tokens[word_positions[pos_idx - 1]].lower() if pos_idx > 0 else "<s>"
            next_w = raw_tokens[word_positions[pos_idx + 1]].lower() if pos_idx + 1 < len(word_positions) else "</s>"

            is_known = (low in self.base_checker.vocab)

            if not is_known:
                cands = set(self.base_checker.generate_candidates(low, is_real_word=False))
                kg_cands = [
                    term for term in self.kg_terms
                    if " " not in term and term != low and jellyfish.damerau_levenshtein_distance(low, term) <= 2
                ]
                cands.update(self.base_checker._filter_inappropriate(kg_cands))

                if not cands:
                    continue

                scored = []
                for cand in cands:
                    lex = self.base_checker.lexical_similarity(low, cand)
                    lm_ctx = self.base_checker.lm.context_score(prev_w, cand, next_w)
                    sem_ctx = self.base_checker.semantic_context_score(cand, sentence_words)
                    ctx = round(0.75 * lm_ctx + 0.25 * sem_ctx, 4)
                    kg_score, kg_rels = self.kg_relation_score(cand, context_nodes)

                    base_score = self.base_checker.alpha * lex + self.base_checker.beta * ctx
                    final = round((1 - self.gamma) * base_score + self.gamma * kg_score, 4)

                    scored.append({
                        "candidate": cand,
                        "lexical_score": lex,
                        "context_score": ctx,
                        "kg_score": kg_score,
                        "kg_relations": kg_rels,
                        "final_score": final
                    })

                scored.sort(key=lambda x: x["final_score"], reverse=True)
                best = scored[0]

                if best["final_score"] < 0.45:
                    continue

                rec = best["candidate"].capitalize() if tok[0].isupper() else best["candidate"]
                corrected_tokens[tok_idx] = rec
                errors.append({
                    "token_index": tok_idx,
                    "original": tok,
                    "error_type": "kg-entity" if best["kg_score"] > 0 else "non-word",
                    "recommended": rec,
                    "candidates": scored[:5]
                })

            elif low in self.base_checker.confusion_map or (len(low) >= 4 and low not in STRUCTURAL_WORDS_SKIP):
                cands = self.base_checker.generate_candidates(low, is_real_word=True)
                if not cands:
                    continue

                orig_lm = self.base_checker.lm.context_score(prev_w, low, next_w)
                orig_sem = self.base_checker.semantic_context_score(low, sentence_words)
                orig_ctx = round(0.75 * orig_lm + 0.25 * orig_sem, 4)

                ranked = self.base_checker.rank_candidates(low, cands, prev_w, next_w, sentence_words)[:5]
                margin = self.base_checker.real_word_margin if low in self.base_checker.confusion_map else (self.base_checker.real_word_margin + 0.04)

                if orig_ctx < 0.62 and ranked and (ranked[0]["context_score"] - orig_ctx) >= margin:
                    for r in ranked:
                        kg_s, kg_r = self.kg_relation_score(r["candidate"], context_nodes)
                        r["kg_score"] = kg_s
                        r["kg_relations"] = kg_r

                    rec = ranked[0]["candidate"].capitalize() if tok[0].isupper() else ranked[0]["candidate"]
                    corrected_tokens[tok_idx] = rec
                    errors.append({
                        "token_index": tok_idx,
                        "original": tok,
                        "error_type": "real-word",
                        "recommended": rec,
                        "original_context_score": orig_ctx,
                        "candidates": ranked
                    })

        return {
            "original": text,
            "corrected": "".join(corrected_tokens),
            "tokens": raw_tokens,
            "errors": errors,
            "kg_context_nodes": sorted(list(context_nodes))
            }
