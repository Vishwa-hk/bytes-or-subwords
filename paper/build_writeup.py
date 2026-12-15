"""Group write-up for the shared Google Drive (teacher's request), as a plain report document (doc_style.py).
Covers: problem statement, plan, novelty, contributions, datasets (links, description, split sizes),
proposed methodology, drawbacks addressed, what is new. Builds Group_Writeup.docx next to this script."""
from pathlib import Path

from doc_style import PlainDoc, LEFT

OUT = Path(__file__).with_name("Group_Writeup.docx")
d = PlainDoc(numbered_refs=False)  # teacher's brief needs no reference list

d.title("Group Write-Up: Byte-Level vs. Subword Encoders for Noisy, Code-Mixed Indian Text",
        "Deep Learning AAT, Topic 13 — Problem Statement, Datasets and Proposed Methodology")
d.authors(["Vishwa H", "Varun T", "Vikhyaath M"])
d.columns(2)

d.lead_para("Summary", (
    "Indian social-media text mixes Hindi or Kannada with English, is mostly typed in Roman script and is "
    "spelled inconsistently. Subword tokenizers of multilingual encoders break such words into many rare "
    "pieces, while tokenizer-free encoders read raw characters or bytes and should be less affected, at a "
    "higher compute cost. This write-up sets out our problem statement and plan of work. It describes the "
    "two code-mixed datasets we use, with their sources and split sizes. It then presents our proposed "
    "methodology: a controlled comparison of five encoders under graded, code-mixing-aware noise, and "
    "Noise-Aware Fine-Tuning (NAFT), a training-time modification with no inference cost. Finally it "
    "states the novelty and contributions, the drawbacks of existing work that the method addresses, and "
    "what is new in it."))
d.lead_para("Index Terms", "code-mixing, tokenization-free models, ByT5, CANINE, MuRIL, robustness, noisy "
            "text, sentiment analysis")

# --------------------------------------------------------------------------- I
d.h1("Problem Statement")
d.para("A large share of Indian social-media text is *code-mixed*: one sentence switches between an Indian "
       "language and English, as in \"movie bahut acchi thi, must watch\". It is mostly typed in Roman script "
       "rather than the native script, and spelling is phonetic and inconsistent, so the same word appears as "
       "*pyaar*, *pyar* or *pyaaar*. On top of this come keyboard typos, elongations (\"sooo goood\"), chat "
       "shortcuts (\"gr8\", \"2 u\") and occasional switches into Devanagari or Kannada script in the middle of a "
       "sentence {cite:winata23}.")
d.para("Today's multilingual encoders, such as XLM-R {cite:conneau20}, MuRIL {cite:khanuja21} and IndicBERT v2 "
       "{cite:doddapaneni23}, read text through a *subword tokenizer* {cite:sennrich16,kudo18}. Its vocabulary "
       "is learned from mostly clean text. A common word becomes one or two pieces, but a misspelled or "
       "unusually romanized word is broken into many rare pieces, and a single typo can change the whole "
       "segmentation. *Tokenizer-free* encoders, namely ByT5 {cite:xue22}, which reads UTF-8 bytes, and CANINE "
       "{cite:clark22}, which reads Unicode characters, have no such vocabulary. A typo changes only one or two "
       "of their input units, so they should be more robust. However, their sequences are three to five times "
       "longer, which makes them slower and more memory-hungry.")
d.para("The problem we address is therefore the following. On noisy, code-mixed Indian text, are "
       "tokenizer-free encoders really more robust than subword encoders, including those pre-trained "
       "specifically on Indian languages? What does the robustness cost in speed and memory? Can a change "
       "to how the cheaper subword models are trained give them comparable robustness?")

# --------------------------------------------------------------------------- II
d.h1("Objectives and Plan of Work")
d.para("We will carry out a controlled comparison in which only the input representation differs between "
       "models. The work proceeds in seven stages:")
d.items([
    ("Baselines", "fine-tune three subword and two tokenizer-free encoders on Hindi–English and "
     "Kannada–English sentiment classification, using one shared classification head and one training recipe."),
    ("Noise benchmark", "build a seeded generator with five noise families and apply it to both test sets at "
     "three rates, giving fixed noisy test sets that are identical for every model."),
    ("Robustness measurement", "evaluate every model on clean and noisy data and report the full degradation "
     "curve (macro-F1 against noise rate) per noise family."),
    ("Proposed method", "train every model with Noise-Aware Fine-Tuning and compare it with its baseline."),
    ("Ablations", "vary NAFT's corruption probability, hold each noise family out of training, and compare "
     "class-weighted with unweighted loss."),
    ("Explainability", "attribute predictions to words with Integrated Gradients {cite:sundararajan17} and "
     "categorise the cases where noise changes a prediction."),
    ("Efficiency and statistics", "record parameters, input length, latency, memory and training time. Run "
     "three seeds per configuration and test differences for significance {cite:dror18}."),
], numbered=True)
d.para("The deliverables are an IEEE-format paper and Colab notebooks that reproduce every reported number.")

# --------------------------------------------------------------------------- III
d.h1("Novelty")
d.para("Byte-level and subword models have been compared before, but mostly on clean benchmarks and "
       "high-resource languages; the closest study {cite:sun23} finds subword models still more practical "
       "overall. No prior work compares them on *Romanized, code-mixed Indian text*, against "
       "*Indian-language* subword encoders, under *controlled and graded* noise.", lead="Unstudied setting")
d.para("Most robustness studies use generic random character edits {cite:chai24,aliakbarzadeh25}. Our noise "
       "models the variation Indian users actually produce: romanization respellings, mid-sentence switches "
       "into native script, social-media orthography and keyboard typos. The respelling rules use word lists "
       "extracted from real code-mixed data.", lead="Code-mixing-aware noise")
d.para("Robustness is measured as a full degradation curve over five noise families and three rates, with "
       "three seeds and significance tests, instead of a single noisy test score.", lead="Curves, not points")
d.para("Beyond asking which family of models is more robust, we test whether a training-time change can give "
       "cheap subword models the robustness of expensive byte models at no inference cost.",
       lead="A remedy, not only a comparison")

# --------------------------------------------------------------------------- IV
d.h1("Contributions")
d.items([
    "A reproducible, seeded noise generator for code-mixed Indian text (five families, three rates) and fixed "
    "noisy versions of two public test sets.",
    "A controlled comparison of two tokenizer-free and three subword encoders on Hindi–English and "
    "Kannada–English, covering clean accuracy, robustness per noise family and compute cost, over three "
    "seeds with statistical tests.",
    "Noise-Aware Fine-Tuning (NAFT), a training-time augmentation with no inference cost, evaluated on all "
    "five encoders with ablations that include noise families held out of training.",
    "A word-level explainability analysis showing how noise shifts each model's attributions, with "
    "categorised failure cases.",
    "Practical guidance on when the extra cost of byte-level encoders is justified for Indian-language "
    "applications.",
], numbered=True)

# --------------------------------------------------------------------------- V
d.h1("Datasets")
d.h2("D1: SentiMix Hindi–English")
d.para("The SemEval-2020 Task 9 corpus {cite:patwa20} contains 20,000 tweets in Hindi–English code-mixed form, "
       "mostly in Roman script. Each tweet is labelled *positive*, *neutral* or *negative*, and every token "
       "carries a language tag (Hindi, English or other). We use these tags to build the Hindi and English "
       "word lists for the noise generator, and we use the official test labels as our test set.")
d.para("*Link:* https://zenodo.org/records/3974927", indent=False, align=LEFT)
d.para("*Task page:* https://ritual-uh.github.io/sentimix2020/", indent=False, align=LEFT, after=2)
d.h2("D2: DravidianCodeMix Kannada–English")
d.para("The Kannada portion of DravidianCodeMix {cite:chakravarthi22,hande20} contains 7,671 YouTube comments in "
       "Kannada–English code-mixed form, written in a mix of Roman and Kannada script. It has five classes: "
       "*Positive*, *Negative*, *Mixed_feelings*, *unknown_state* and *not-Kannada*. The classes are strongly "
       "imbalanced, and 29% of test comments are mostly in Kannada script. D2 is a harder, low-resource "
       "counterpart to D1.")
d.para("*Link:* https://zenodo.org/records/4750858", indent=False, align=LEFT, after=2)
d.h2("Splits and Class Distribution")
d.table("Number of Instances per Split",
        ["Dataset", "Train", "Valid", "Test", "Total"],
        [["D1 SentiMix (hi–en)", "14,000", "3,000", "3,000", "20,000"],
         ["D2 DCM (kn–en)", "6,136", "767", "768", "7,671"]],
        widths=[1.3, 0.55, 0.5, 0.5, 0.6])
d.table("Class Distribution of D1 (SentiMix)",
        ["Class", "Train", "Valid", "Test"],
        [["negative", "4,102", "890", "900"], ["neutral", "5,264", "1,128", "1,100"],
         ["positive", "4,634", "982", "1,000"]])
d.table("Class Distribution of D2 (DravidianCodeMix Kannada)",
        ["Class", "Train", "Valid", "Test"],
        [["Positive", "2,813", "347", "358"], ["Negative", "1,182", "158", "144"],
         ["not-Kannada", "918", "111", "107"], ["unknown_state", "676", "80", "86"],
         ["Mixed_feelings", "547", "71", "73"]])
d.para("D1 is roughly balanced, with a largest-to-smallest class ratio of 1.3, and is trained with the plain "
       "cross-entropy loss. D2 is skewed, with a ratio of 5.1, so it uses a loss weighted by inverse class "
       "frequency. On both datasets we report macro-F1, which weights every class equally. Preprocessing is "
       "minimal: user mentions become *@user*, links become *URL*, and the mis-encoded characters in the "
       "official SentiMix test file are repaired.")

# --------------------------------------------------------------------------- VI
d.h1("Proposed Methodology")
d.h2("Encoders Compared")
d.table("Encoders and Their Input Units",
        ["Model", "Family", "Input unit", "Params"],
        [["XLM-R-base", "Subword", "SentencePiece", "278M"],
         ["MuRIL-base", "Subword (Indic)", "WordPiece", "238M"],
         ["IndicBERT v2", "Subword (Indic)", "WordPiece", "278M"],
         ["CANINE-S", "Tokenizer-free", "Character", "132M"],
         ["ByT5-small", "Tokenizer-free", "UTF-8 byte", "218M"]],
        widths=[1.1, 0.9, 0.85, 0.55])
d.para("Every encoder receives the same head: mean pooling over its output vectors, dropout of 0.1 and one "
       "linear layer. Differences in results can therefore be traced to the encoder and its input "
       "representation, not to the classifier.")
d.h2("Noise Generator")
d.para("The generator corrupts a chosen fraction *p* of the words in a sentence using one of five families:")
d.items([
    ("KEY", "keyboard typos, i.e. substitution, insertion, deletion or swap of neighbouring QWERTY keys."),
    ("ROM", "romanization variants of Indian-language words (aa↔a, ee↔i, w↔v, z↔j, nahi→nhi); English "
     "words are left unchanged."),
    ("SCR", "script mixing, rewriting a romanized word in Devanagari or Kannada script mid-sentence."),
    ("SOC", "social-media orthography: elongation, random capitalisation and chat shortcuts (2, u, gr8)."),
    ("MIX", "a family chosen at random for each corrupted word."),
])
d.para("Each family is applied at *p* = 0.1, 0.2 and 0.3 with a fixed seed, giving fifteen noisy versions of "
       "each test set that are shared by all models.")
d.h2("Noise-Aware Fine-Tuning (NAFT)")
d.para("During fine-tuning, each training sentence is corrupted on the fly with probability *q* = 0.5. A noise "
       "family is drawn at random and a rate is drawn uniformly from [0, 0.3]. The label is kept unchanged. "
       "Every epoch therefore shows the model a different corrupted variant of each sentence, and it learns "
       "to map broken segmentations to the correct label. Nothing changes at inference time: there is no "
       "extra model, normaliser or transliterator and no added latency. NAFT builds on evidence that "
       "training on noise improves robustness {cite:stickland23,kartik24}, but targets code-mixed Indian "
       "text and is applied identically to byte, character and subword encoders.")
d.h2("Training and Evaluation")
d.para("Subword encoders and CANINE use AdamW {cite:loshchilov19} with linear warm-up and decay and fp16 mixed "
       "precision. ByT5 uses Adafactor {cite:shazeer18} in fp32, since T5 models are unstable in fp16. The "
       "effective batch size is 32. Training runs for up to four epochs (three for ByT5) with early stopping "
       "on validation macro-F1, and learning rates come from a small documented grid search.",
       lead="Optimisation")
d.para("Macro-F1 is the primary metric, supported by accuracy, per-class precision and recall, and confusion "
       "matrices. Robustness is the drop ΔF1 = F1(clean) − F1(noisy) for each family and rate.",
       lead="Metrics")
d.para("NAFT probability *q* ∈ {0.25, 0.5, 0.75}; each noise family held out of NAFT and tested alone; "
       "class-weighted against unweighted loss on D2.", lead="Ablations")
d.para("Three seeds per configuration, reported as mean ± standard deviation, with Wilcoxon signed-rank and "
       "paired bootstrap tests. Parameters, input length, latency, peak memory and training time are logged "
       "for every run on a single 16 GB GPU.", lead="Statistics and cost")

# --------------------------------------------------------------------------- VII
d.h1("Drawbacks Addressed")
d.table("Drawbacks of Existing Work and How the Proposed Method Addresses Them",
        ["Drawback", "How it is addressed"],
        [["Subword tokenizers fragment misspelled and romanized words; one typo can change the whole input.",
          "NAFT exposes the model to such fragmented inputs during training; fragmentation is also measured "
          "on clean and noisy text."],
         ["Byte and character models are robust in principle but much slower.",
          "Exact speed and memory costs are measured, and NAFT is tested as a zero-inference-cost alternative."],
         ["Robustness is usually one noisy score from one run.",
          "Degradation curves over 5 families × 3 rates, three seeds and significance tests."],
         ["Generic character noise does not reflect how Indian users write.",
          "Code-mixing-aware noise built from word lists extracted from real data."],
         ["Indian-language encoders and low-resource pairs such as Kannada–English are rarely included.",
          "MuRIL and IndicBERT v2 are compared, on a second, imbalanced Kannada–English dataset."],
         ["Augmentation methods are seldom checked for overfitting to their own noise.",
          "A held-out-family ablation trains without one noise type and tests on exactly that type."]],
        widths=[1.55, 1.75])

# --------------------------------------------------------------------------- VIII
d.h1("What Is New in the Proposed Method")
d.para("NAFT's corruptions are designed for code-mixed Indian text, namely romanization respellings, "
       "native-script switches and social-media orthography, not generic character edits.",
       lead="Domain-specific noise")
d.para("Each example receives a fresh random family and strength on every pass, so the model sees a broad, "
       "changing range of corruptions instead of one fixed augmented copy.", lead="Stochastic family and rate")
d.para("No extra model or preprocessing step is needed at test time, so the deployed model is exactly as "
       "fast as before.", lead="Zero inference cost")
d.para("The same procedure is applied to byte, character and subword encoders, so we can ask whether training "
       "closes the gap between the two families and not only which family is better.",
       lead="Architecture-agnostic")
d.para("Holding noise families out of training checks that NAFT teaches general robustness rather than "
       "memorising the generator.", lead="Tested for generalisation")

d.save(OUT)
