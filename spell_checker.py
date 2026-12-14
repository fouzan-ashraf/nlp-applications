import warnings
warnings.filterwarnings("ignore", message="No WordNet synset found.*")
import os
import re
import math
import zipfile
from collections import Counter, defaultdict
import nltk
from nltk.corpus import brown, words as nltk_words, wordnet as wn
import jellyfish
from wordfreq import zipf_frequency
from profanity_check import predict_prob

# Curated domain terms & abbreviations to protect from false corrections
DEFAULT_DOMAIN_TERMS = {
    "api", "apis", "cpu", "gpu", "nlp", "llm", "llms", "rag", "flask", "python",
    "covid", "mri", "ct", "ecg", "ekg", "icu", "dna", "rna", "sql", "json",
    "http", "https", "oauth", "kubernetes", "docker", "pytorch", "tensorflow",
    "metformin", "ibuprofen", "paracetamol", "hypertension", "bradycardia",
    "pilani", "bits", "wilp", "mtech", "aiml", "asap", "fyi", "ceo", "cto"
}

# Common real-word confusion sets (homophones & frequent contextual typos)
CONFUSION_SETS = [
    {"their", "there", "they're"},
    {"to", "too", "two"},
    {"your", "you're"},
    {"its", "it's"},
    {"then", "than"},
    {"affect", "effect"},
    {"accept", "except"},
    {"here", "hear"},
    {"peace", "piece"},
    {"weather", "whether"},
    {"principal", "principle"},
    {"loose", "lose"},
    {"from", "form"},
    {"desert", "dessert"},
    {"stationary", "stationery"},
    {"write", "right"},
    {"know", "no"},
    {"new", "knew"},
    {"buy", "by"},
    {"for", "four"},
    {"morning", "mourning"},
    {"night", "knight"},
    {"week", "weak"},
    {"meet", "meat"},
    {"see", "sea"},
    {"sun", "son"},
    {"one", "won"},
    {"ate", "eight"},
    {"wait", "weight"},
    {"wear", "where"},
    {"which", "witch"},
    {"sight", "site", "cite"},
    {"role", "roll"},
    {"brake", "break"},
    {"plain", "plane"},
    {"passed", "past"},
    {"quiet", "quite"},
    {"dairy", "diary"},
    {"angel", "angle"},
    {"advice", "advise"},
    {"breath", "breathe"},
    {"later", "latter"},
    {"wander", "wonder"},
    {"compliment", "complement"},
    {"ensure", "insure"},
    {"council", "counsel"}
]

# High-frequency structural words excluded from open-ended real-word substitution
# unless explicitly listed in CONFUSION_SETS
STRUCTURAL_WORDS_SKIP = {
    "that", "this", "with", "have", "they", "them", "what", "when", "where",
    "which", "whom", "whose", "will", "would", "could", "should", "about",
    "after", "before", "into", "over", "under", "again", "further", "once",
    "both", "each", "more", "most", "other", "some", "such", "only", "same",
    "very", "just", "going", "being", "having", "doing", "been", "were", "was"
}

_CORPORA_READY = False


def ensure_nltk_corpora():
    """
    Ensures required NLTK corpora are downloaded, extracted, and eagerly loaded
    on the main thread before Flask spawns worker threads.
    """
    global _CORPORA_READY
    if _CORPORA_READY:
        return

    required = [
        ("corpora/brown", "brown"),
        ("corpora/words", "words"),
        ("corpora/wordnet", "wordnet"),
        ("corpora/omw-1.4", "omw-1.4"),
    ]

    for resource_path, pkg_name in required:
        try:
            nltk.data.find(resource_path)
        except LookupError:
            nltk.download(pkg_name, quiet=True)
            for base_dir in nltk.data.path:
                zip_path = os.path.join(base_dir, "corpora", f"{pkg_name}.zip")
                extract_dir = os.path.join(base_dir, "corpora")
                target_folder = os.path.join(extract_dir, pkg_name)
                if os.path.isfile(zip_path) and not os.path.isdir(target_folder):
                    with zipfile.ZipFile(zip_path, "r") as zf:
                        zf.extractall(extract_dir)
                    break

    brown.ensure_loaded()
    nltk_words.ensure_loaded()
    wn.ensure_loaded()
    _CORPORA_READY = True


def build_confusion_map():
    cmap = defaultdict(set)
    for group in CONFUSION_SETS:
        for w in group:
            cmap[w].update(group - {w})
    return cmap


class LanguageModel:
    """Smoothed Unigram + Bigram Language Model trained on NLTK Brown corpus."""

    def __init__(self):
        ensure_nltk_corpora()
        self.unigrams = Counter()
        self.bigrams = Counter()
        self.vocab_size = 0
        self.total_tokens = 0
        self._train()

    def _train(self):
        for sent in brown.sents():
            tokens = ["<s>"] + [w.lower() for w in sent if w.isalpha()] + ["</s>"]
            for i, tok in enumerate(tokens):
                self.unigrams[tok] += 1
                self.total_tokens += 1
                if i > 0:
                    self.bigrams[(tokens[i - 1], tok)] += 1
        self.vocab_size = len(self.unigrams)

    def bigram_prob(self, prev_w, curr_w):
        k = 0.05
        count_bg = self.bigrams[(prev_w, curr_w)]
        count_prev = self.unigrams[prev_w]
        return (count_bg + k) / (count_prev + k * self.vocab_size)

    def context_score(self, prev_w, candidate, next_w):
        """Returns normalized local bigram + frequency prior score in [0, 1]."""
        p_left = self.bigram_prob(prev_w, candidate)
        p_right = self.bigram_prob(candidate, next_w)
        freq_prior = zipf_frequency(candidate, "en") / 8.0
        log_ctx = 0.5 * (math.log(p_left + 1e-9) + math.log(p_right + 1e-9))
        norm_ctx = max(0.0, min(1.0, (log_ctx + 14.0) / 12.0))
        return round(0.65 * norm_ctx + 0.35 * min(1.0, freq_prior), 4)


class BaselineSpellChecker:
    """Conventional dictionary + Damerau-Levenshtein edit distance spell checker."""

    def __init__(self):
        ensure_nltk_corpora()
        self.vocab = set(w.lower() for w in nltk_words.words())

    def _edits1(self, word):
        letters = "abcdefghijklmnopqrstuvwxyz"
        splits = [(word[:i], word[i:]) for i in range(len(word) + 1)]
        deletes = [L + R[1:] for L, R in splits if R]
        transposes = [L + R[1] + R[0] + R[2:] for L, R in splits if len(R) > 1]
        replaces = [L + c + R[1:] for L, R in splits if R for c in letters]
        inserts = [L + c + R for L, R in splits for c in letters]
        return set(deletes + transposes + replaces + inserts)

    def _edits2(self, word):
        return {e2 for e1 in self._edits1(word) for e2 in self._edits1(e1)}

    def check_text(self, text):
        tokens = re.findall(r"[A-Za-z']+|\d+|[^\w\s]|\s+", text)
        results = []
        corrected_tokens = []

        for idx, tok in enumerate(tokens):
            if not tok.isalpha():
                corrected_tokens.append(tok)
                continue
            low = tok.lower()
            if low in self.vocab:
                corrected_tokens.append(tok)
                continue

            cands = (self._edits1(low) & self.vocab) or (self._edits2(low) & self.vocab)
            if cands:
                best = sorted(
                    cands,
                    key=lambda w: (
                        jellyfish.damerau_levenshtein_distance(low, w),
                        -zipf_frequency(w, "en")
                    )
                )[0]
                if tok[0].isupper():
                    best = best.capitalize()
                results.append({
                    "token": tok,
                    "index": idx,
                    "recommended": best,
                    "candidates": list(cands)[:5]
                })
                corrected_tokens.append(best)
            else:
                corrected_tokens.append(tok)

        return {
            "original": text,
            "corrected": "".join(corrected_tokens),
            "errors": results
        }


class IntelligentSpellChecker:
    """
    Context-aware spell checker using:
    - Damerau-Levenshtein edit distance (insertions, deletions, substitutions, transpositions)
    - Double Metaphone phonetic similarity
    - Smoothed Bigram Language Model + Zipf frequency prior
    - WordNet Wu-Palmer semantic coherence across sentence content words
    - ML-based candidate safety filtering (alt-profanity-check)
    - Proper noun, abbreviation, and domain-term protection
    - Confidence threshold to retain original word when evidence is weak
    """

    def __init__(self, alpha=0.55, beta=0.45, real_word_margin=0.14, min_confidence=0.42):
        ensure_nltk_corpora()

        self.lm = LanguageModel()
        self.vocab = set(w.lower() for w in nltk_words.words()) | set(self.lm.unigrams.keys())
        self.domain_terms = set(DEFAULT_DOMAIN_TERMS)
        self.confusion_map = build_confusion_map()
        self._synset_cache = {}

        self.alpha = alpha
        self.beta = beta
        self.real_word_margin = real_word_margin
        self.min_confidence = min_confidence

        self.phonetic_index = defaultdict(set)
        for w in self.vocab:
            if w.isalpha() and len(w) > 2 and zipf_frequency(w, "en") >= 2.5:
                code = jellyfish.metaphone(w)
                self.phonetic_index[code].add(w)

    def _is_protected(self, token, is_sentence_start):
        low = token.lower()
        if low in self.domain_terms:
            return True
        if token.isupper() and len(token) >= 2:
            return True
        if not is_sentence_start and token[0].isupper() and low not in self.confusion_map:
            return True
        if len(token) <= 1:
            return True
        return False

    def _edits1(self, word):
        letters = "abcdefghijklmnopqrstuvwxyz"
        splits = [(word[:i], word[i:]) for i in range(len(word) + 1)]
        deletes = [L + R[1:] for L, R in splits if R]
        transposes = [L + R[1] + R[0] + R[2:] for L, R in splits if len(R) > 1]
        replaces = [L + c + R[1:] for L, R in splits if R for c in letters]
        inserts = [L + c + R for L, R in splits for c in letters]
        return set(deletes + transposes + replaces + inserts)

    def _edits2(self, word):
        return {e2 for e1 in self._edits1(word) for e2 in self._edits1(e1)}

    def _filter_inappropriate(self, candidates, threshold=0.65):
        """Uses a pretrained ML classifier to filter profane/derogatory suggestions."""
        if not candidates:
            return []
        probs = predict_prob(candidates)
        return [w for w, p in zip(candidates, probs) if p < threshold]

    def generate_candidates(self, word, is_real_word=False):
        low = word.lower()
        if is_real_word:
            cands = set(self.confusion_map.get(low, set()))
            if len(low) >= 4 and low not in STRUCTURAL_WORDS_SKIP:
                p_code = jellyfish.metaphone(low)
                for pw in self.phonetic_index.get(p_code, set()):
                    if pw != low and jellyfish.damerau_levenshtein_distance(low, pw) <= 2 and zipf_frequency(pw, "en") >= 3.5:
                        cands.add(pw)
                for e1 in (self._edits1(low) & self.vocab):
                    if e1 != low and zipf_frequency(e1, "en") >= 4.2:
                        cands.add(e1)
            cands.discard(low)
            return self._filter_inappropriate(list(cands))

        cands = set()
        e1 = self._edits1(low) & (self.vocab | self.domain_terms)
        cands.update(e1)

        p_code = jellyfish.metaphone(low)
        for pw in self.phonetic_index.get(p_code, set()):
            if jellyfish.damerau_levenshtein_distance(low, pw) <= 2:
                cands.add(pw)

        if len(cands) < 3:
            e2 = self._edits2(low) & (self.vocab | self.domain_terms)
            cands.update(e2)

        cands.discard(low)
        return self._filter_inappropriate(list(cands))

    def lexical_similarity(self, w1, w2):
        dist = jellyfish.damerau_levenshtein_distance(w1, w2)
        max_len = max(len(w1), len(w2), 1)
        edit_sim = 1.0 - (dist / max_len)
        phon_sim = 1.0 if jellyfish.metaphone(w1) == jellyfish.metaphone(w2) else 0.0
        return round(0.8 * edit_sim + 0.2 * phon_sim, 4)

    def _get_synsets(self, word):
        if word not in self._synset_cache:
            try:
                raw = wn.synsets(word)[:2]
                self._synset_cache[word] = [s for s in raw if s is not None]
            except Exception:
                self._synset_cache[word] = []
        return self._synset_cache[word]

    def semantic_context_score(self, candidate, sentence_words):
        """Computes average max WordNet Wu-Palmer similarity against sentence content words."""
        cand_synsets = self._get_synsets(candidate)
        if not cand_synsets:
            return 0.0

        scores = []
        for w in sentence_words:
            if w == candidate or len(w) <= 3:
                continue
            w_synsets = self._get_synsets(w)
            if not w_synsets:
                continue
            try:
                best_sim = max(
                    (cs.wup_similarity(ws) or 0.0)
                    for cs in cand_synsets
                    for ws in w_synsets
                )
                if best_sim > 0:
                    scores.append(best_sim)
            except Exception:
                continue

        return round(sum(scores) / len(scores), 4) if scores else 0.0

    def rank_candidates(self, original_word, candidates, prev_w, next_w, sentence_words=None):
        low = original_word.lower()
        scored = []
        for cand in candidates:
            lex = self.lexical_similarity(low, cand)
            lm_ctx = self.lm.context_score(prev_w, cand, next_w)
            sem_ctx = self.semantic_context_score(cand, sentence_words or [])
            ctx = round(0.75 * lm_ctx + 0.25 * sem_ctx, 4)
            final = round(self.alpha * lex + self.beta * ctx, 4)
            scored.append({
                "candidate": cand,
                "lexical_score": lex,
                "context_score": ctx,
                "final_score": final
            })
        scored.sort(key=lambda x: x["final_score"], reverse=True)
        return scored

    def check_text(self, text):
        raw_tokens = re.findall(r"[A-Za-z']+|\d+|[^\w\s]|\s+", text)
        word_positions = [i for i, t in enumerate(raw_tokens) if re.match(r"^[A-Za-z']+$", t)]
        sentence_words = [raw_tokens[i].lower() for i in word_positions]

        errors = []
        corrected_tokens = list(raw_tokens)

        for pos_idx, tok_idx in enumerate(word_positions):
            tok = raw_tokens[tok_idx]
            low = tok.lower()

            is_start = (pos_idx == 0) or (
                tok_idx > 0 and any(p in "".join(raw_tokens[word_positions[pos_idx - 1] + 1:tok_idx]) for p in ".!?")
            )

            if self._is_protected(tok, is_start):
                continue

            prev_w = raw_tokens[word_positions[pos_idx - 1]].lower() if pos_idx > 0 else "<s>"
            next_w = raw_tokens[word_positions[pos_idx + 1]].lower() if pos_idx + 1 < len(word_positions) else "</s>"

            is_known = (low in self.vocab)

            if not is_known:
                cands = self.generate_candidates(low, is_real_word=False)
                if not cands:
                    continue
                ranked = self.rank_candidates(low, cands, prev_w, next_w, sentence_words)[:5]
                best = ranked[0]

                if best["final_score"] < self.min_confidence:
                    continue

                rec = best["candidate"].capitalize() if tok[0].isupper() else best["candidate"]
                corrected_tokens[tok_idx] = rec
                errors.append({
                    "token_index": tok_idx,
                    "original": tok,
                    "error_type": "non-word",
                    "recommended": rec,
                    "candidates": ranked
                })

            elif low in self.confusion_map or (len(low) >= 4 and low not in STRUCTURAL_WORDS_SKIP):
                cands = self.generate_candidates(low, is_real_word=True)
                if not cands:
                    continue

                orig_lm = self.lm.context_score(prev_w, low, next_w)
                orig_sem = self.semantic_context_score(low, sentence_words)
                orig_ctx = round(0.75 * orig_lm + 0.25 * orig_sem, 4)

                ranked = self.rank_candidates(low, cands, prev_w, next_w, sentence_words)[:5]
                margin = self.real_word_margin if low in self.confusion_map else (self.real_word_margin + 0.04)

                if orig_ctx < 0.62 and ranked and (ranked[0]["context_score"] - orig_ctx) >= margin:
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
            "errors": errors
        }
