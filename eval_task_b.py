from spell_checker import IntelligentSpellChecker
from kg_spell_checker import KGEnhancedSpellChecker

# 20 labelled Healthcare + English/Spanish sentences
DATASET_TASK_B = [
    # Misspelled domain terminology (4)
    ("The patient takes metformn for diabetes.", "The patient takes metformin for diabetes.", "en", "domain-term"),
    ("Doctor prescribed amoxicilin for pneumonia.", "Doctor prescribed amoxicillin for pneumonia.", "en", "domain-term"),
    ("He suffers from severe hypertnsion and visits cardiology.", "He suffers from severe hypertension and visits cardiology.", "en", "domain-term"),
    ("Low hemoglobn indicates anemia.", "Low hemoglobin indicates anemia.", "en", "domain-term"),

    # Misspelled named entities with multiple plausible candidates (3)
    ("Take iboprofen for the migraine.", "Take ibuprofen for the migraine.", "en", "ambiguous-entity"),
    ("Use albutrol for asthma relief.", "Use albuterol for asthma relief.", "en", "ambiguous-entity"),
    ("The nurse administered insuln for diabetes.", "The nurse administered insulin for diabetes.", "en", "ambiguous-entity"),

    # Context-dependent words (2)
    ("The patient has a high fevr and influenza.", "The patient has a high fever and influenza.", "en", "context-dependent"),
    ("Persistent cogh is a symptom of pneumonia.", "Persistent cough is a symptom of pneumonia.", "en", "context-dependent"),

    # Entities with abbreviations or aliases (3)
    ("Patient with HTN was referred to cardio.", "Patient with HTN was referred to cardio.", "en", "alias-correct"),
    ("Take paracetmol or tylenol for fever.", "Take paracetamol or tylenol for fever.", "en", "alias-error"),
    ("Check hgb levels to rule out anemia.", "Check hgb levels to rule out anemia.", "en", "alias-correct"),

    # Multilingual English + Spanish code-switched sentences (4)
    ("The patient has fiebr and needs paracetamol.", "The patient has fiebre and needs paracetamol.", "en-es", "multilingual-error"),
    ("Doctor prescribed metformna for diabetes.", "Doctor prescribed metformina for diabetes.", "en-es", "multilingual-error"),
    ("She has asma and uses salbutmol.", "She has asma and uses salbutamol.", "en-es", "multilingual-error"),
    ("He visited neumologia for neumona.", "He visited neumologia for neumonia.", "en-es", "multilingual-error"),

    # Correct domain-specific and multilingual sentences (2)
    ("The patient has hipertension and visits cardiologia.", "The patient has hipertension and visits cardiologia.", "en-es", "correct-multilingual"),
    ("Dyspnea and cough are managed by pulmonology.", "Dyspnea and cough are managed by pulmonology.", "en", "correct-domain"),

    # Out-of-KG entities (2)
    ("The patient was diagnosed with sarcoidosis.", "The patient was diagnosed with sarcoidosis.", "en", "out-of-kg"),
    ("Doctor recommended azithromycin for the infection.", "Doctor recommended azithromycin for the infection.", "en", "out-of-kg"),
]


def run_comparison():
    s1 = IntelligentSpellChecker()
    s2 = KGEnhancedSpellChecker(base_checker=s1)

    s1_exact = 0
    s2_exact = 0

    for idx, (orig, exp, lang, cat) in enumerate(DATASET_TASK_B, 1):
        r1 = s1.check_text(orig)
        r2 = s2.check_text(orig)

        ok1 = (r1["corrected"].lower() == exp.lower())
        ok2 = (r2["corrected"].lower() == exp.lower())
        s1_exact += int(ok1)
        s2_exact += int(ok2)

        print(f"\n[{idx}] ({lang} | {cat})")
        print(f"  Original : {orig}")
        print(f"  Expected : {exp}")
        print(f"  Strat 1  : {r1['corrected']}  {'[OK]' if ok1 else '[MISS]'}")
        print(f"  Strat 2  : {r2['corrected']}  {'[OK]' if ok2 else '[MISS]'}")
        if r2["errors"]:
            top = r2["errors"][0]["candidates"][0]
            print(f"  KG Trace : '{r2['errors'][0]['original']}' -> '{top['candidate']}' "
                  f"(Lex={top['lexical_score']}, Ctx={top['context_score']}, KG={top['kg_score']}, "
                  f"Final={top['final_score']}, Rels={top['kg_relations']})")

    print("\n" + "=" * 60)
    print(f"Strategy 1 (Lexical + Contextual) Exact Sentence Accuracy : {s1_exact}/20 ({s1_exact/20:.1%})")
    print(f"Strategy 2 (Lexical + Contextual + KG) Exact Accuracy     : {s2_exact}/20 ({s2_exact/20:.1%})")
    print("=" * 60)


if __name__ == "__main__":
    run_comparison()
