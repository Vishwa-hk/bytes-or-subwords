"""Review 1 deliverable: research proposal + annotated reading list, as a plain report document (doc_style.py).
Builds Review1_Proposal_and_Reading_List.docx next to this script."""
from pathlib import Path

from doc_style import PlainDoc

OUT = Path(__file__).with_name("Review1_Proposal_and_Reading_List.docx")
d = PlainDoc()

d.title("Review 1: Research Proposal and Annotated Reading List",
        "Deep Learning AAT, Topic 13 — Byte-Level vs. Subword Models for Noisy and Code-Mixed Text")
d.authors(["Vishwa H", "Varun T", "Vikhyaath M"])
d.columns(2)

d.lead_para("Summary", (
    "We propose a controlled study of whether tokenizer-free encoders (ByT5, CANINE) are more robust than "
    "subword encoders (XLM-R, MuRIL, IndicBERT v2) on noisy, code-mixed Hindi–English and Kannada–English "
    "text. We also propose noise-aware fine-tuning as a zero-inference-cost way to make subword encoders "
    "robust. This document states the research question and hypotheses, data, method, evaluation, SDG "
    "alignment and plan, followed by an annotated reading list of twelve works from 2023 onwards."))

d.h1("Problem and Motivation")
d.para("Indian social-media text is code-mixed, with Hindi or Kannada and English in one sentence. It is mostly "
       "typed in Roman script and spelled phonetically (*pyaar*, *pyar*, *pyaaar*) {cite:winata23}. Subword "
       "tokenizers of multilingual encoders fragment such words into many rare pieces, and one typo can change "
       "the whole segmentation. Byte- and character-level encoders {cite:xue22,clark22} have no tokenizer and "
       "should be more robust, but they process sequences three to five times longer. Whether that robustness "
       "holds on Romanized code-mixed Indian text, against encoders pre-trained specifically on Indian "
       "languages {cite:khanuja21,doddapaneni23}, has not been measured under controlled noise.")

d.h1("Research Question and Hypotheses")
d.para("Are byte- and character-level encoders more robust than subword encoders to spelling noise, "
       "transliteration and code-mixing, and at what compute cost?", lead="Research question")
d.items([
    ("H1", "byte and character models lose less macro-F1 than subword models as the noise rate grows."),
    ("H2", "noise-aware fine-tuning closes most of that gap for subword models at zero inference cost."),
    ("H3", "the gap depends on the noise type, being largest for typos and script mixing and smallest for "
     "romanization variants."),
])

d.h1("Data")
d.para("SemEval-2020 Task 9 SentiMix {cite:patwa20}: Hindi–English tweets, three classes, official split of "
       "14,000 / 3,000 / 3,000 (Zenodo 3974927).", lead="D1")
d.para("DravidianCodeMix Kannada–English {cite:chakravarthi22,hande20}: YouTube comments, five imbalanced "
       "classes, split of 6,136 / 767 / 768 (Zenodo 4750858).", lead="D2")
d.para("Preprocessing is minimal: mention and URL placeholders and encoding repair. There is no spelling "
       "normalisation, because spelling variation is the object of study. Both datasets are public research "
       "corpora, and no raw user text is redistributed beyond the original licences.")

d.h1("Method")
d.para("Five encoders are fine-tuned with one shared head (mean pooling, dropout, linear layer). The subword "
       "encoders are XLM-R-base {cite:conneau20}, MuRIL-base and IndicBERT v2. The tokenizer-free ones are "
       "CANINE-S (characters) and the ByT5-small encoder (bytes).", lead="Baselines")
d.para("A seeded generator corrupts the test sets with five families: keyboard typos (KEY), romanization "
       "variants (ROM), script mixing into Devanagari or Kannada (SCR), social-media orthography (SOC) and "
       "their mixture (MIX). Each is applied at word rates *p* = 0.1, 0.2 and 0.3.", lead="Controlled noise")
d.para("In noise-aware fine-tuning (NAFT), each training example is corrupted on the fly with probability "
       "*q* = 0.5, using a random family and a rate drawn uniformly from [0, 0.3]. It adds no parameters and "
       "no inference cost.", lead="Proposed modification")
d.para("*q* ∈ {0.25, 0.5, 0.75}; one noise family held out of NAFT and tested on; class weighting on and off "
       "for D2.", lead="Ablations")

d.h1("Evaluation")
d.para("Macro-F1 is the primary metric, together with accuracy, per-class precision and recall, and confusion "
       "matrices. Robustness is reported as ΔF1 and retained ratio per noise family and rate. Every "
       "configuration uses three seeds (mean ± std) with significance tests {cite:dror18}. Efficiency covers "
       "parameters, sequence length, latency, peak GPU memory and training time. Integrated Gradients "
       "{cite:sundararajan17} attributions support the error analysis. Every run fits a 16 GB GPU with "
       "T4-compatible settings: fp16 mixed precision, and ByT5 in fp32 with Adafactor {cite:shazeer18}.")

d.h1("SDG Alignment")
d.para("The primary goal is SDG 10 (Reduced Inequalities): language technology that works as well for "
       "Romanized, code-mixed writers as for standard-script users. The secondary goal is SDG 16: robust "
       "moderation building blocks that are harder to evade by respelling. We do not claim that the model "
       "achieves either goal by itself.")

d.h1("Plan and Risks")
d.para("The plan runs from Review 2 (baselines, three seeds) to Review 3 (NAFT against baselines, with "
       "ablations), then Draft 2 and frozen code on 17 December. ByT5 is slow in fp32, which we mitigate "
       "with gradient accumulation and length-sorted batching. The small D2 test set (768 comments) gives "
       "noisier estimates, which we mitigate with three seeds and bootstrap confidence intervals.")

d.h1("Annotated Reading List (2023 Onwards)")
d.table("Reading List and Relevance to This Study",
        ["Work", "Relevance"],
        [["{cite:sun23} Sun *et al.*, 2023", "Compares CANINE and ByT5 with subword models and finds subword still "
          "more practical. Closest prior comparison, but not code-mixed and without graded noise."],
         ["{cite:petrov23} Petrov *et al.*, 2023", "The same content can need up to 15× more tokens across "
          "languages, which motivates the cost side of our study."],
         ["{cite:ahia23} Ahia *et al.*, 2023", "Token-count disparities make some languages costlier and weaker "
          "in commercial language models."],
         ["{cite:doddapaneni23} Doddapaneni *et al.*, 2023", "IndicBERT v2, an Indic-specific subword encoder "
          "and one of our baselines."],
         ["{cite:winata23} Winata *et al.*, 2023", "Survey of over 400 code-switching papers that frames the "
          "field."],
         ["{cite:zhang23} Zhang *et al.*, 2023", "Fine-tuned small models beat prompted LLMs on code-switched "
          "tasks, which justifies fine-tuned encoders."],
         ["{cite:mamta23} Mamta *et al.*, 2023", "Phonetic pre-training for Hinglish spelling variation; needs "
          "re-pretraining and does not consider byte models."],
         ["{cite:stickland23} Stickland *et al.*, 2023", "Noise augmentation with a contrastive loss improves "
          "multilingual robustness; related to NAFT."],
         ["{cite:chai24} Chai *et al.*, 2024", "Language models stay sensitive to character-level "
          "perturbations, and BPE-dropout helps."],
         ["{cite:husain24} Husain *et al.*, 2024", "Romanized Indic text cuts token fertility two to four "
          "times; relevant to Romanized input."],
         ["{cite:kartik24} Kartik *et al.*, 2024", "Perturbation-based joint training for noisy Hinglish "
          "translation; a different task, and not byte vs. subword."],
         ["{cite:limisiewicz24}, {cite:ahia24} Limisiewicz / Ahia *et al.*, 2024", "Fairer, shorter byte "
          "encodings for non-Latin scripts; a future direction for cheaper byte models."]],
        widths=[1.2, 2.15])

d.references()
d.save(OUT)
