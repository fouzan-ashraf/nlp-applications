import re
from spell_checker import BaselineSpellChecker, IntelligentSpellChecker

# 30 labelled sentences covering all 6 required categories
DATASET_TASK_A = [
    # 1. Non-word spelling errors (5)
    ("I will recieve the package tomorrow.", "I will receive the package tomorrow.", "non-word"),
    ("She is an independant researcher.", "She is an independent researcher.", "non-word"),
    ("Please accomodate the new guests.", "Please accommodate the new guests.", "non-word"),
    ("The goverment announced a new policy.", "The government announced a new policy.", "non-word"),
    ("We need to seperate the files.", "We need to separate the files.", "non-word"),

    # 2. Real-word contextual errors (5)
    ("Their is a book on the table.", "There is a book on the table.", "real-word"),
    ("I want to go too the market.", "I want to go to the market.", "real-word"),
    ("The medicine had a positive affect on him.", "The medicine had a positive effect on him.", "real-word"),
    ("Please send the form too my office.", "Please send the form to my office.", "real-word"),
    ("We will eat desert after dinner.", "We will eat dessert after dinner.", "real-word"),

    # 3. Multiple spelling errors (5)
    ("Thier new adress is very diferent.", "Their new address is very different.", "multiple"),
    ("The studnet forgot his notebok at skool.", "The student forgot his notebook at school.", "multiple"),
    ("She wrtoe a beatiful poem abot nature.", "She wrote a beautiful poem about nature.", "multiple"),
    ("He recieve a mesage form his freind.", "He receive a message from his friend.", "multiple"),
    ("The compnay laucnhed a inovative prodcut.", "The company launched a innovative product.", "multiple"),

    # 4. Ambiguous correction candidates (5)
    ("He sat on the chare near the window.", "He sat on the chair near the window.", "ambiguous"),
    ("The dog began to brk loudly.", "The dog began to bark loudly.", "ambiguous"),
    ("She wore a red drss to the party.", "She wore a red dress to the party.", "ambiguous"),
    ("Please clse the door behind you.", "Please close the door behind you.", "ambiguous"),
    ("The chef added fresh slt to the soup.", "The chef added fresh salt to the soup.", "ambiguous"),

    # 5. Proper nouns and domain-specific terminology (5)
    ("Dr. Chetana teaches NLP at BITS Pilani.", "Dr. Chetana teaches NLP at BITS Pilani.", "domain-proper"),
    ("We deployed the Flask API using Docker and Kubernetes.", "We deployed the Flask API using Docker and Kubernetes.", "domain-proper"),
    ("The patient underwent an MRI and ECG in the ICU.", "The patient underwent an MRI and ECG in the ICU.", "domain-proper"),
    ("PyTorch and TensorFlow are popular for LLM training.", "PyTorch and TensorFlow are popular for LLM training.", "domain-proper"),
    ("Rahul visited Hyderabad and Bengaluru last week.", "Rahul visited Hyderabad and Bengaluru last week.", "domain-proper"),

    # 6. Correct sentences requiring no modification (5)
    ("The weather is pleasant today.", "The weather is pleasant today.", "correct"),
    ("Natural language processing enables machines to understand text.", "Natural language processing enables machines to understand text.", "correct"),
    ("She completed her assignment before the deadline.", "She completed her assignment before the deadline.", "correct"),
    ("There are five apples in the basket.", "There are five apples in the basket.", "correct"),
    ("They went to the library to study for the exam.", "They went to the library to study for the exam.", "correct"),
]


def tokenize_words(text):
    return re.findall(r"[A-Za-z']+", text)


def evaluate(checker, name):
    tp = fp = fn = tn = 0
    correct_fixes = 0
    total_actual_errors = 0

    for orig, exp, cat in DATASET_TASK_A:
        res = checker.check_text(orig)
        pred = res["corrected"]

        o_toks = tokenize_words(orig)
        e_toks = tokenize_words(exp)
        p_toks = tokenize_words(pred)

        for o, e, p in zip(o_toks, e_toks, p_toks):
            actual_err = (o.lower() != e.lower())
            pred_err = (o.lower() != p.lower())

            if actual_err:
                total_actual_errors += 1
                if pred_err:
                    tp += 1
                    if p.lower() == e.lower():
                        correct_fixes += 1
                else:
                    fn += 1
            else:
                if pred_err:
                    fp += 1
                else:
                    tn += 1

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    corr_acc = correct_fixes / total_actual_errors if total_actual_errors else 0.0
    fcr = fp / (fp + tn) if (fp + tn) else 0.0

    print(f"\n--- {name} ---")
    print(f"TP={tp}, FP={fp}, FN={fn}, TN={tn}")
    print(f"Error Detection Precision : {precision:.4f}")
    print(f"Error Detection Recall    : {recall:.4f}")
    print(f"Error Detection F1-Score  : {f1:.4f}")
    print(f"Correction Accuracy       : {corr_acc:.4f}")
    print(f"False Correction Rate     : {fcr:.4f}")


if __name__ == "__main__":
    print("Evaluating Task A (30 Sentences)...")
    evaluate(BaselineSpellChecker(), "Baseline (Dictionary + Edit Distance)")
    evaluate(IntelligentSpellChecker(), "Proposed Intelligent Spell Checker")
