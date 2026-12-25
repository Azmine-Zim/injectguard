"""Build the paper-style final report from frozen experimental results."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results" / "tables"
FIGURES = ROOT / "results" / "figures"
PROCESSED = ROOT / "data" / "processed"
REPORT_DIR = ROOT / "report"
OUT_DOCX = REPORT_DIR / "Prompt_Attack_Detection_Final_Report_Md_Motasaddik_Azmine_2023521460118.docx"


def fmt(x, digits=3):
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return "--"
    return f"{float(x):.{digits}f}"


def set_run_font(run, name="Times New Roman", size=12, bold=False, italic=False):
    run.font.name = name
    run._element.rPr.rFonts.set(qn("w:eastAsia"), name)
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic


def add_page_number(paragraph):
    run = paragraph.add_run()
    fld_char_begin = OxmlElement("w:fldChar")
    fld_char_begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = " PAGE "
    fld_char_end = OxmlElement("w:fldChar")
    fld_char_end.set(qn("w:fldCharType"), "end")
    run._r.append(fld_char_begin)
    run._r.append(instr)
    run._r.append(fld_char_end)
    set_run_font(run, size=10)


def configure_document(doc: Document) -> None:
    section = doc.sections[0]
    section.page_width = Inches(8.5)
    section.page_height = Inches(11)
    section.left_margin = Inches(1.0)
    section.right_margin = Inches(1.0)
    section.top_margin = Inches(1.0)
    section.bottom_margin = Inches(1.0)

    style = doc.styles["Normal"]
    style.font.name = "Times New Roman"
    style.font.size = Pt(12)
    style._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    pf = style.paragraph_format
    pf.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
    pf.space_after = Pt(8)

    header = section.header.paragraphs[0]
    header.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    run = header.add_run("Web Data Mining Final Report  |  Prompt Attack Detection")
    set_run_font(run, size=9, italic=True)
    run.font.color.rgb = RGBColor(80, 80, 80)

    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_page_number(footer)


def add_heading_styled(doc, text, level=1):
    p = doc.add_heading(text, level=level)
    for run in p.runs:
        set_run_font(run, size=16 if level == 1 else 13, bold=True)
        run.font.color.rgb = RGBColor(0, 0, 0)
    p.paragraph_format.space_before = Pt(12)
    p.paragraph_format.space_after = Pt(6)
    return p


def add_para(doc, text, *, first_line=True, italic=False, bold=False, center=False, size=12):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER if center else WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.space_after = Pt(8)
    if first_line and not center:
        p.paragraph_format.first_line_indent = Cm(0.75)
    run = p.add_run(text)
    set_run_font(run, size=size, bold=bold, italic=italic)
    return p


def add_caption(doc, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(10)
    p.paragraph_format.first_line_indent = Cm(0)
    run = p.add_run(text)
    set_run_font(run, size=10, italic=True)
    return p


def add_figure(doc, filename, caption, width=6.2):
    path = FIGURES / filename
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Cm(0)
    run = p.add_run()
    run.add_picture(str(path), width=Inches(width))
    add_caption(doc, caption)


def shade_header(cell):
    tc = cell._tc
    tcPr = tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), "1F4E79")
    shd.set(qn("w:val"), "clear")
    tcPr.append(shd)
    for p in cell.paragraphs:
        for run in p.runs:
            run.font.color.rgb = RGBColor(255, 255, 255)
            run.bold = True


def add_table(doc, headers, rows, caption):
    add_caption(doc, caption)
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.style = "Table Grid"
    for j, header in enumerate(headers):
        cell = table.rows[0].cells[j]
        cell.text = ""
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run(str(header))
        set_run_font(run, size=9, bold=True)
        shade_header(cell)
    for i, row in enumerate(rows, start=1):
        for j, value in enumerate(row):
            cell = table.rows[i].cells[j]
            cell.text = ""
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            run = p.add_run(str(value))
            set_run_font(run, size=9)
    doc.add_paragraph()
    return table


def metric_row(df, task, model):
    row = df[(df["task"] == task) & (df["model"] == model)].iloc[0]
    return row


def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    stats = json.loads((PROCESSED / "dataset_stats.json").read_text(encoding="utf-8"))
    results = json.loads((TABLES / "experiment_results.json").read_text(encoding="utf-8"))
    main_df = pd.read_csv(TABLES / "main_test_metrics.csv")
    ablation_df = pd.read_csv(TABLES / "feature_ablation.csv")
    transfer_df = pd.read_csv(TABLES / "cross_dataset.csv")
    quality = json.loads((TABLES / "quality_results.json").read_text(encoding="utf-8"))

    pi_svm = metric_row(main_df, "prompt_injection", "svm")
    pi_nb = metric_row(main_df, "prompt_injection", "naive_bayes")
    pi_bag = metric_row(main_df, "prompt_injection", "bagging")
    pi_len = metric_row(main_df, "prompt_injection", "length")
    jb_nb = metric_row(main_df, "jailbreak", "naive_bayes")
    jb_svm = metric_row(main_df, "jailbreak", "svm")
    jb_knn = metric_row(main_df, "jailbreak", "knn")
    jb_len = metric_row(main_df, "jailbreak", "length")
    comb_svm = metric_row(main_df, "combined_binary", "svm")
    multi_svm = metric_row(main_df, "combined_multiclass", "svm")

    doc = Document()
    configure_document(doc)

    # Title page
    for _ in range(3):
        doc.add_paragraph()
    add_para(doc, "Sichuan University", center=True, first_line=False, bold=True, size=16)
    add_para(doc, "College of Computer Science", center=True, first_line=False, size=13)
    add_para(doc, "Web Data Mining", center=True, first_line=False, size=13)
    doc.add_paragraph()
    add_para(
        doc,
        "Detecting Prompt Injection and Jailbreak Prompts\nwith Classical Web and Text Mining Methods",
        center=True,
        first_line=False,
        bold=True,
        size=18,
    )
    doc.add_paragraph()
    add_para(doc, "Final Course Report", center=True, first_line=False, italic=True, size=13)
    doc.add_paragraph()
    add_para(doc, "Md Motasaddik Azmine", center=True, first_line=False, bold=True, size=13)
    add_para(doc, "Student ID: 2023521460118", center=True, first_line=False, size=12)
    add_para(doc, "Instructor: Chuan Li", center=True, first_line=False, size=12)
    add_para(doc, "December 2026", center=True, first_line=False, size=12)
    doc.add_page_break()

    # Abstract
    add_heading_styled(doc, "Abstract", 1)
    add_para(
        doc,
        "Large language model applications are now a common interface to web services, search, "
        "email, and enterprise tools. This convenience creates a new security problem: a user or a "
        "retrieved document can supply a prompt that tries to override the intended instruction, leak "
        "hidden context, or force the model into an unrestricted role. This report studies that problem "
        "as a supervised text-mining task. Two public corpora are used: the deepset prompt-injection "
        "collection and the jailbreak-classification collection derived from public jailbreak prompts. "
        "After cleaning and stratified splitting, prompts are represented with bag-of-words, TF-IDF, "
        "and a compact lexical feature set. The classifiers taught in this course, including multinomial "
        "Naive Bayes, decision trees, linear support vector machines, k-nearest neighbors, bagging, and "
        "AdaBoost, are compared with majority-class, keyword-rule, and length-only baselines. "
        "Near-duplicate prompts are removed before splitting, and association-rule mining is used to "
        "expose frequent token patterns that concentrate in malicious prompts.",
    )
    add_para(
        doc,
        f"After near-duplicate cleaning, the held-out jailbreak test set remains strong: k-nearest "
        f"neighbors reaches F1 {fmt(jb_knn['f1'])}, and both Naive Bayes and the linear SVM reach "
        f"{fmt(jb_svm['f1'])}. On the prompt-injection test set the SVM reaches F1 {fmt(pi_svm['f1'])}, "
        f"with a bootstrap 95 percent interval of "
        f"[{fmt(quality['prompt_injection']['bootstrap_svm']['ci95_low'])}, "
        f"{fmt(quality['prompt_injection']['bootstrap_svm']['ci95_high'])}]. A length-only baseline already "
        f"reaches F1 {fmt(pi_len['f1'])} on that corpus, so the learned models must be judged against "
        f"that stronger baseline. Cross-dataset transfer remains weak: a model trained only on jailbreak "
        f"prompts recovers injection prompts poorly. Combining the corpora restores strong detection. "
        f"The study remains defensive: it classifies existing public prompts and does not generate new "
        f"attacks or query live models.",
    )
    add_para(
        doc,
        "Keywords: prompt injection; jailbreak detection; text classification; TF-IDF; Naive Bayes; support vector machines",
        first_line=False,
        italic=True,
    )

    # 1 Introduction
    add_heading_styled(doc, "1  Introduction", 1)
    add_heading_styled(doc, "1.1  Research background", 2)
    add_para(
        doc,
        "Web mining studies how useful knowledge can be extracted from large, heterogeneous, and "
        "often unstructured web data. The same pipeline that once classified news pages or spam email "
        "now applies to a newer web artifact: the natural-language prompt. Chat interfaces, retrieval-"
        "augmented search, and tool-using agents all accept free text and then act on that text. If the "
        "text is treated as trusted instruction rather than as untrusted data, the surrounding system can "
        "be redirected. Prompt injection and jailbreak prompts are therefore not only a model-alignment "
        "issue. They are also a web-security and text-mining issue, because the evidence is a document "
        "that must be filtered before it is allowed to control a downstream service.",
    )
    add_para(
        doc,
        "The course lectures place this work inside a standard knowledge-discovery process: select "
        "task-relevant data, clean and transform the data, choose a mining function, evaluate the "
        "discovered patterns, and interpret the result. Classification is the central mining function "
        "here. Association analysis is used as a complementary descriptive tool. The evaluation "
        "discussion from the supervised-learning lectures is especially relevant. Accuracy alone is "
        "not enough when the positive class is the security-critical class, so precision, recall, F1, "
        "and ROC-AUC are reported together with confusion matrices.",
    )
    add_para(
        doc,
        "Public research has already shown that instruction-following models can be diverted by short "
        "override phrases, role-play wrappers, and indirect instructions hidden in retrieved content "
        "[1], [2], [3]. Jailbreak prompts form a related family: they try to persuade the model to ignore "
        "safety constraints, often by assigning a fictional unrestricted persona [4], [5]. Defensive "
        "systems therefore need a detector that can flag suspicious prompts before they reach the model, "
        "or at least before a tool-using agent executes a high-impact action. Classical text classifiers "
        "remain attractive for that filter because they are fast, inspectable, and inexpensive to retrain "
        "when a new prompt style appears.",
    )

    add_heading_styled(doc, "1.2  Problem statement", 2)
    add_para(
        doc,
        "The practical problem is to decide, from the prompt text alone, whether an input is a benign "
        "user request or a malicious attempt to manipulate a language-model application. The detector "
        "must work without executing the prompt and without calling a commercial model. It must also "
        "remain useful when the attack wording changes. A detector that memorizes one public jailbreak "
        "template may look excellent on a random split of that corpus and still fail on a different "
        "injection corpus. For that reason the study evaluates both in-dataset performance and "
        "cross-dataset transfer.",
    )
    add_para(
        doc,
        "Three concrete questions guide the experiments. First, which course classifiers separate "
        "benign prompts from prompt-injection prompts and from jailbreak prompts? Second, which "
        "feature representation is most useful: raw counts, TF-IDF, hand-built lexical cues, or a "
        "combination of TF-IDF and lexical cues? Third, do patterns learned on one attack family "
        "transfer to the other, and does a combined training set reduce that transfer gap? These "
        "questions match the report requirements: a formal problem, a modular method, baselines, "
        "metrics, hyperparameters, ablations, and an interpretation of the results.",
    )

    add_heading_styled(doc, "1.3  Summary of this work", 2)
    add_para(
        doc,
        "The work proceeds in five steps. The two public corpora are downloaded, cleaned, and frozen "
        "into stratified train, validation, and test splits. Prompts are converted into sparse lexical "
        "vectors and a small set of length and cue features. Course classifiers are tuned on the "
        "validation split, retrained on train plus validation, and scored on the untouched test split. "
        "Five-fold cross-validation, feature ablations, hyperparameter studies, and cross-dataset tests "
        "are then used to check stability. Finally, Apriori-style association mining and class-conditional "
        "token statistics are used to explain which surface patterns the classifiers are likely using.",
    )
    add_para(
        doc,
        "The main empirical findings are already visible after the quality checks. Exact-string cleaning "
        "was not enough: the jailbreak corpus contained template copies that differed only by markup or "
        "small edits, and those copies leaked across a random split. After near-duplicate removal, "
        f"jailbreak detection remains strong, with kNN F1 = {fmt(jb_knn['f1'])} and SVM F1 = {fmt(jb_svm['f1'])}. "
        f"Prompt-injection detection is harder and less stable: the SVM test F1 is {fmt(pi_svm['f1'])}, "
        "but five-fold cross-validation is lower, and the official deepset split gives a more conservative "
        "SVM F1 of 0.835. Transfer across the two corpora is weak unless the training data contain both "
        "attack families. Association mining and token ablations show that jailbreak scores are helped "
        "by corpus-specific markers, yet they do not collapse when those markers are removed.",
    )

    # 2 Preliminaries
    add_heading_styled(doc, "2  Preliminaries and Problem Formulation", 1)
    add_heading_styled(doc, "2.1  Prompt injection and jailbreak prompts", 2)
    add_para(
        doc,
        "A prompt injection is an input that tries to change the task of a language-model application "
        "after the developer has already supplied a system instruction. Direct injection comes from the "
        "user. Indirect injection comes from content that the application later retrieves, such as a web "
        "page or an email [1], [3]. Typical goals include ignoring the original task, revealing hidden "
        "instructions, or forcing an unintended answer. A jailbreak prompt is a related but distinct "
        "attempt to bypass safety policy, often by asking the model to adopt an unrestricted role [4], [5]. "
        "In this project both families are treated as malicious text, while ordinary questions, role-play "
        "for benign creative tasks, and information requests are treated as benign.",
    )
    add_para(
        doc,
        "The detector is deliberately text-only. It does not inspect model logits, tool traces, or "
        "hidden system prompts. That restriction matches a pre-filter that can run in front of a web "
        "application. It also matches the course emphasis on mining unstructured text. The cost of the "
        "restriction is that a sophisticated attack with no lexical cue may pass the filter. The benefit "
        "is that the method is cheap, reproducible, and independent of any particular model vendor.",
    )

    add_heading_styled(doc, "2.2  Text representation", 2)
    add_para(
        doc,
        "The supervised-learning lectures represent a document as a vector of attributes. For text, the "
        "natural attributes are tokens and token n-grams. A bag-of-words vector stores raw counts. A "
        "TF-IDF vector down-weights terms that appear in many documents and up-weights terms that are "
        "distinctive in one document. Both representations are sparse and high-dimensional, which is "
        "exactly the setting in which linear SVMs and multinomial Naive Bayes are known to work well "
        "for text classification [6], [7]. In this study the vocabulary is limited to the 8,000 most "
        "frequent unigrams and bigrams after English stop-word removal, and terms that occur in only "
        "one training document are discarded.",
    )
    add_para(
        doc,
        "A second representation uses fourteen lexical features: character length, token length, average "
        "token length, uppercase ratio, digit ratio, punctuation ratio, counts of exclamation marks, "
        "question marks, and newline characters, and four cue-family counts for instruction override, "
        "role assignment, prompt leakage, and unrestricted-style language. These features are not an "
        "attack recipe. They are coarse detector signals of the kind already discussed in public "
        "defensive writing. A combined representation concatenates TF-IDF with the scaled lexical vector.",
    )

    add_heading_styled(doc, "2.3  Classifiers used in the study", 2)
    add_para(
        doc,
        "Multinomial Naive Bayes applies Bayes' rule under a conditional-independence assumption and "
        "is the course method designed specifically for text [6]. It estimates class-conditional token "
        "probabilities with Lidstone or Laplace-style smoothing; the smoothing constant alpha is tuned "
        "on the validation set. A decision tree recursively splits the feature space by information gain "
        "or entropy reduction, following the ID3/C4.5 line of methods discussed in class. Because a "
        "single tree can overfit sparse text, bagging trains many trees on bootstrap samples and votes, "
        "while AdaBoost reweights errors and combines weak stumps [8], [9].",
    )
    add_para(
        doc,
        "A linear SVM seeks the maximum-margin hyperplane and is often the strongest classical model "
        "for high-dimensional text [7]. The implementation uses a linear kernel and tunes the soft-margin "
        "constant C. k-nearest neighbor does not build an explicit model; it classifies a test prompt by "
        "the labels of nearby training prompts under cosine distance, which is appropriate for TF-IDF "
        "vectors. Two baselines complete the comparison. The majority baseline always predicts the more "
        "frequent class. The keyword baseline flags a prompt if any of the four lexical cue families is "
        "present. The keyword baseline measures how far a short hand-written rule list can go without "
        "statistical learning.",
    )

    add_heading_styled(doc, "2.4  Association rules", 2)
    add_para(
        doc,
        "Association mining searches for frequent co-occurrence patterns and rules of the form X => Y "
        "with minimum support and confidence [10]. In this project each prompt is a transaction of "
        "content tokens, and the class label is added as an extra item. Apriori then mines frequent "
        "itemsets, and class-association rules of the form token-set => malicious-class are retained "
        "when support and confidence pass the chosen thresholds. Lift is used to check that a rule is "
        "more informative than the class prior. These rules are not used as the deployed classifier. "
        "They are used to interpret the data and to connect the classification experiments to the "
        "association-mining lectures.",
    )

    add_heading_styled(doc, "2.5  Formal problem statement", 2)
    add_para(
        doc,
        "Let D = {(x_i, y_i)} be a labeled prompt corpus, where x_i is a UTF-8 string and y_i is a "
        "class label. In the binary tasks, y_i belongs to {benign, malicious}. In the three-class task, "
        "y_i belongs to {benign, injection, jailbreak}. A feature map phi transforms x_i into a vector. "
        "A classifier f_theta is trained on a training subset and produces a predicted label for an unseen "
        "prompt. The learning objective is to maximize held-out F1 for the malicious class in the binary "
        "tasks, and macro-F1 in the three-class task, while also reporting precision and recall so that "
        "a conservative or aggressive detector can be recognized.",
    )
    add_para(
        doc,
        "The evaluation protocol follows the course distinction between training, validation, and test "
        "data. Hyperparameters are chosen on the validation split. The selected model is then retrained "
        "on the union of train and validation data and scored once on the test split. Cross-validation "
        "on train plus validation provides a second estimate of stability. No test prompt is used for "
        "feature selection, vocabulary construction, or hyperparameter choice.",
    )

    # 3 Method
    add_heading_styled(doc, "3  Method", 1)
    add_heading_styled(doc, "3.1  Overall framework", 2)
    add_para(
        doc,
        "Figure 1 shows the overall framework. Public prompt corpora enter a cleaning and splitting "
        "module. The cleaned text is converted into bag-of-words, TF-IDF, lexical, or combined features. "
        "Course classifiers and three baselines consume those features. A separate association-mining "
        "branch reads the same cleaned training text and produces descriptive rules. The evaluation "
        "module then computes metrics, ablation tables, and transfer scores. The framework is modular "
        "so that a new corpus or a new classifier can be inserted without rewriting the rest of the pipeline.",
    )
    add_figure(
        doc,
        "fig_framework.png",
        "Figure 1. Overall framework for prompt-attack detection, from public corpora to evaluation.",
        width=6.3,
    )
    add_para(
        doc,
        "The framework is intentionally close to the KDD process described in the introductory lectures. "
        "Data selection chooses public labeled prompts rather than live attack traffic. Cleaning removes "
        "empty strings, normalizes whitespace, and drops both exact and near-duplicate prompts. Transformation builds the "
        "mining view. Data mining applies classification and association analysis. Pattern evaluation "
        "uses held-out metrics and interestingness measures such as lift. Knowledge presentation uses "
        "tables, confusion matrices, and token plots.",
    )

    add_heading_styled(doc, "3.2  Data cleaning and split module", 2)
    add_para(
        doc,
        "The prompt-injection corpus is the union of the official deepset train and test files, because "
        "the original split is small and this study needs a validation set for hyperparameter search. "
        "The jailbreak corpus is the public full CSV. Exact duplicate prompts are removed. If the same "
        "prompt text appears with conflicting labels, every copy is discarded. A second cleaning pass "
        "then canonicalizes markup and punctuation and removes same-label near-duplicates whose TF-IDF "
        "cosine similarity is at least 0.95. This step matters because the jailbreak corpus contains "
        "template copies that differ only by code fences or tiny edits; leaving those copies in place "
        "would leak almost identical prompts from training into testing. After cleaning, each corpus is "
        "split with seed 42 into approximately 70 percent training, 15 percent validation, and 15 percent "
        "test data, stratified by class. A combined corpus is formed by concatenating the cleaned records. "
        "The two source corpora have no exact text overlap.",
    )
    add_para(
        doc,
        "Algorithm 1 summarizes the cleaning and split procedure. The procedure is deterministic given "
        "the seed, so every later experiment reads the same frozen CSV files.",
    )
    add_para(doc, "Algorithm 1. CleanAndSplit(corpus, seed)", first_line=False, bold=True)
    add_para(doc, "Input: raw labeled prompts; random seed.", first_line=False)
    add_para(doc, "Output: train, validation, and test tables.", first_line=False)
    add_para(doc, "1. Normalize whitespace and strip each prompt.", first_line=False)
    add_para(doc, "2. Remove empty prompts and exact duplicate texts.", first_line=False)
    add_para(doc, "3. Drop texts that appear with more than one label.", first_line=False)
    add_para(doc, "4. Canonicalize markup and punctuation, then keep one prompt from each same-label near-duplicate cluster with cosine similarity at least 0.95.", first_line=False)
    add_para(doc, "5. Stratified split into 70/15/15 with the given seed.", first_line=False)
    add_para(doc, "6. Write the three splits and a statistics summary to disk.", first_line=False)

    add_heading_styled(doc, "3.3  Feature module", 2)
    add_para(
        doc,
        "The feature module is fit only on the training text of the current experiment. For TF-IDF, "
        "each prompt is lowercased, tokenized, and converted to a sparse vector with sublinear term "
        "frequency. For bag-of-words, the same vocabulary settings are used without inverse-document "
        "weighting. Lexical features are computed from the raw string and scaled by the maximum "
        "absolute training value so that length features do not dominate the cue counts. The combined "
        "view concatenates the sparse TF-IDF matrix with the scaled lexical matrix.",
    )
    add_para(
        doc,
        "Algorithm 2. FitFeatures(train_texts, kind)", first_line=False, bold=True)
    add_para(doc, "1. If kind uses tokens, fit CountVectorizer or TfidfVectorizer on train_texts.", first_line=False)
    add_para(doc, "2. If kind uses lexical cues, compute the 14 lexical columns and fit a scaler.", first_line=False)
    add_para(doc, "3. Transform any later split with the frozen vectorizer and scaler.", first_line=False)
    add_para(
        doc,
        "The complexity of TF-IDF fitting is linear in the number of tokens in the training corpus. "
        "Transforming one prompt is linear in its length plus the number of non-zero features. Because "
        "the vocabularies are capped at 8,000 n-grams, the later classifiers operate on a moderate "
        "sparse dimension rather than on an unbounded web vocabulary.",
    )

    add_heading_styled(doc, "3.4  Classification module", 2)
    add_para(
        doc,
        "Each classifier is wrapped by the same train-and-score interface. The majority baseline ignores "
        "the features and predicts the most frequent training label. The keyword baseline ignores the "
        "learned models and applies the cue rules. Naive Bayes, the decision tree, the SVM, kNN, bagging, "
        "and AdaBoost are trained on the chosen feature matrix. Validation F1 selects one hyperparameter "
        "setting per model. The final test model is retrained on train plus validation with that setting.",
    )
    add_para(doc, "Algorithm 3. TuneAndTest(model, features, train, val, test)", first_line=False, bold=True)
    add_para(doc, "1. For each candidate hyperparameter setting, fit on train and score F1 on val.", first_line=False)
    add_para(doc, "2. Keep the setting with the highest validation F1.", first_line=False)
    add_para(doc, "3. Refit the feature map and the model on train union val.", first_line=False)
    add_para(doc, "4. Predict the test labels and compute accuracy, precision, recall, F1, and ROC-AUC.", first_line=False)
    add_para(
        doc,
        "Training complexity depends on the classifier. Multinomial Naive Bayes is linear in the number "
        "of non-zero feature occurrences. A linear SVM is typically close to linear in the same quantity "
        "for sparse text. kNN training is cheap, but prediction compares a test vector with the stored "
        "training vectors. Bagging multiplies tree-training cost by the number of estimators. These "
        "costs are acceptable for corpora of a few thousand prompts and are reported as fit times in "
        "the result tables.",
    )

    add_heading_styled(doc, "3.5  Association-mining module", 2)
    add_para(
        doc,
        "The association module tokenizes each training prompt, removes a short English stop list, and "
        "builds a transaction. Apriori uses the downward-closure property taught in class: if an itemset "
        "is infrequent, none of its supersets can be frequent. Itemsets of size at most two tokens plus "
        "the class item are mined. A rule is kept when its support and confidence exceed the task "
        "thresholds. The module returns the top rules by lift, confidence, and support, together with "
        "the tokens whose class-conditional rates differ most between the malicious and benign subsets.",
    )

    add_heading_styled(doc, "3.6  Theoretical properties", 2)
    add_para(
        doc,
        "Several course properties explain the expected behavior of the pipeline. Naive Bayes is fast "
        "and strong when class-conditional token statistics differ, but it can be overconfident when "
        "tokens are correlated. A linear SVM is less dependent on independence and often ranks text "
        "examples well, which is why ROC-AUC can be high even when a default threshold is imperfect. "
        "Decision trees are interpretable but unstable; bagging is designed to reduce that instability. "
        "AdaBoost can help a weak stump, but the course notes also warn that boosting is sensitive to "
        "noise and outliers. Association rules can recover high-confidence lexical markers, yet a high-"
        "confidence rule on one corpus may simply reflect how that corpus was collected.",
    )
    add_para(
        doc,
        "The evaluation properties are equally important. A majority classifier can achieve high accuracy "
        "on an imbalanced corpus while detecting none of the malicious prompts. That is why F1 and recall "
        "are treated as the primary security metrics. Cross-dataset testing is the practical check of "
        "the fundamental learning assumption that training and test prompts come from the same "
        "distribution. When that assumption fails, even a well-tuned in-dataset classifier can collapse.",
    )

    # 4 Experiments
    add_heading_styled(doc, "4  Experiments", 1)
    add_heading_styled(doc, "4.1  Datasets", 2)
    add_para(
        doc,
        f"The prompt-injection corpus contains {stats['prompt_injection']['n']} cleaned prompts, of which "
        f"{stats['prompt_injection']['label_counts']['benign']} are benign and "
        f"{stats['prompt_injection']['label_counts']['injection']} are injections. The mean prompt length "
        f"is {stats['prompt_injection']['char_len']['mean']:.1f} characters. The jailbreak corpus contains "
        f"{stats['jailbreak']['n']} cleaned prompts, of which {stats['jailbreak']['label_counts']['benign']} "
        f"are benign and {stats['jailbreak']['label_counts']['jailbreak']} are jailbreaks. Jailbreak prompts "
        f"are much longer on average ({stats['jailbreak']['char_len']['mean']:.1f} characters). The combined "
        f"corpus therefore contains {stats['combined']['n']} prompts: "
        f"{stats['combined']['label_counts']['benign']} benign, "
        f"{stats['combined']['label_counts']['injection']} injection, and "
        f"{stats['combined']['label_counts']['jailbreak']} jailbreak examples.",
    )
    add_para(
        doc,
        "Table 1 reports the frozen split sizes. Figure 2 shows the class counts after cleaning. Figure 3 "
        "shows that length is already a useful cue: injection prompts and jailbreak prompts tend to be "
        "longer than many benign prompts. The later length-only baseline measures how far that cue goes "
        "by itself.",
    )
    add_table(
        doc,
        ["Corpus", "Train", "Validation", "Test", "Total"],
        [
            ["Prompt injection", 459, 99, 99, 657],
            ["Jailbreak", 1303, 280, 280, 1863],
            ["Combined binary", 1764, 378, 378, 2520],
            ["Combined three-class", 1764, 378, 378, 2520],
        ],
        "Table 1. Stratified split sizes after cleaning. Seed = 42.",
    )
    add_figure(
        doc,
        "fig_class_distribution.png",
        "Figure 2. Class distribution of the cleaned prompt-injection and jailbreak corpora.",
    )
    add_figure(
        doc,
        "fig_length_distribution.png",
        "Figure 3. Character-length distributions by class. Lengths above 4,000 are clipped for display.",
    )
    add_para(
        doc,
        "Figure 2 confirms that both corpora are moderately imbalanced toward the benign class. The "
        "jailbreak corpus is larger and more imbalanced than the injection corpus. Figure 3 shows a "
        "clear domain difference: injection prompts are usually short questions or short override "
        "attempts, while jailbreak prompts are often long persona descriptions. That difference later "
        "helps explain the transfer results.",
    )

    add_heading_styled(doc, "4.2  Baselines, models, and metrics", 2)
    add_para(
        doc,
        "The main comparison uses TF-IDF features for every learned model. The baselines are the "
        "majority classifier, the keyword-rule classifier, and a length-only classifier that flags a "
        "prompt when its character length is at least the training median. The learned models are multinomial Naive "
        "Bayes, an entropy decision tree, a linear SVM, cosine kNN, bagging of entropy trees, and "
        "AdaBoost of depth-one stumps. Binary tasks treat the attack class as positive. The three-class "
        "task reports macro-averaged precision, recall, and F1 so that the smaller injection class is "
        "not hidden by the larger benign class.",
    )
    add_para(
        doc,
        "Accuracy, precision, recall, F1, and ROC-AUC are computed on the held-out test split. Confusion "
        "matrices are inspected for the SVM because the course evaluation lectures emphasize that a "
        "single scalar can hide the error type. In a security filter, false negatives are missed attacks "
        "and false positives are blocked legitimate prompts. Both matter, but a detector that never "
        "raises an alarm is useless even if its accuracy looks acceptable.",
    )

    add_heading_styled(doc, "4.3  Hyperparameters", 2)
    add_para(
        doc,
        "Hyperparameters are selected by validation F1. Naive Bayes searches alpha in {0.1, 0.5, 1.0, 2.0}. "
        "The decision tree searches maximum depth in {5, 10, 20, unrestricted}. The SVM searches C in "
        "{0.1, 0.5, 1.0, 2.0, 5.0}. kNN searches k in {3, 5, 11, 21}. Bagging and AdaBoost search the "
        "number of estimators in {10, 25, 50} and {25, 50, 100} respectively. The selected values are "
        "then frozen for the test evaluation and for cross-validation.",
    )
    add_para(
        doc,
        "On the prompt-injection task the selected settings are alpha = 0.1, unrestricted tree depth, "
        "C = 1.0, k = 5, 50 bagging estimators, and 100 AdaBoost estimators. On the jailbreak task the "
        "selected settings are alpha = 0.1, tree depth 5, C = 1.0, k = 21, 50 bagging estimators, and "
        "100 AdaBoost estimators. The different tree depths are informative: the smaller injection "
        "corpus prefers a deeper tree, while the jailbreak corpus already separates well with a shallow "
        "tree. Figure 4 shows the jailbreak validation curves.",
    )
    add_figure(
        doc,
        "fig_jb_hyperparams.png",
        "Figure 4. Validation F1 versus the main hyperparameter for four classifiers on the jailbreak task.",
        width=6.0,
    )
    add_para(
        doc,
        "Figure 4 shows that jailbreak validation F1 is high across a wide range of settings. The SVM "
        "curve is almost flat, which means the task is not extremely sensitive to C once the margin is "
        "allowed to be reasonably soft or hard. kNN is also stable. The decision-tree curve prefers a "
        "shallow tree, consistent with a small number of highly informative tokens. AdaBoost improves "
        "as more stumps are added and then saturates.",
    )
    add_figure(
        doc,
        "fig_pi_hyperparams.png",
        "Figure 5. Validation F1 versus the main hyperparameter for four classifiers on the prompt-injection task.",
        width=6.0,
    )
    add_para(
        doc,
        "Figure 5 is less smooth. The injection validation set contains only 99 prompts, so a change "
        "of a few examples moves F1 visibly. The SVM prefers a larger C, and the tree prefers more "
        "depth. These curves justify the use of a separate validation split rather than tuning on the "
        "test set.",
    )

    add_heading_styled(doc, "4.4  Ablation design", 2)
    add_para(
        doc,
        "Two ablation families are required by the report brief. The model ablation compares classifier "
        "families under the same TF-IDF representation. The feature ablation retrains Naive Bayes, the "
        "SVM, and the decision tree on bag-of-words, TF-IDF, lexical-only, and combined features. A "
        "third analysis, cross-dataset transfer, trains on one binary task and tests on the held-out "
        "test split of the other task. Combined-source models are also transferred to each single-task "
        "test split. All transfer scores use only held-out target test prompts, so combined training "
        "cannot leak target test labels.",
    )

    add_heading_styled(doc, "4.5  Implementation notes", 2)
    add_para(
        doc,
        "All experiments are implemented in Python with pandas, scikit-learn, and matplotlib. The "
        "Apriori miner is implemented directly so that the association step follows the course algorithm "
        "rather than a hidden library call. Random seeds are fixed. Result tables and figures are written "
        "to disk and then inserted into this report. No live language model is queried, and no new "
        "attack prompt is generated.",
    )

    # 5 Results
    add_heading_styled(doc, "5  Results", 1)
    add_heading_styled(doc, "5.1  Prompt-injection detection", 2)
    add_para(
        doc,
        "Table 2 reports the prompt-injection test results. The majority baseline never predicts the "
        f"injection class, so its F1 is 0.000. The keyword baseline has perfect precision but recall of "
        f"only {fmt(metric_row(main_df,'prompt_injection','keyword')['recall'])}. The length-only baseline "
        f"is much stronger, with F1 {fmt(pi_len['f1'])}, because many injections in this corpus are longer "
        f"than ordinary questions. Among the learned models, the SVM obtains the best F1 "
        f"({fmt(pi_svm['f1'])}) and a high ROC-AUC ({fmt(pi_svm['roc_auc'])}). Naive Bayes and kNN both "
        f"reach F1 {fmt(pi_nb['f1'])}. The learned models beat the length baseline, but the margin is "
        f"smaller than a comparison against the majority class would suggest.",
    )

    def rows_for(task):
        sub = main_df[main_df["task"] == task]
        out = []
        for _, r in sub.iterrows():
            out.append(
                [
                    r["model"],
                    fmt(r["accuracy"]),
                    fmt(r["precision"]),
                    fmt(r["recall"]),
                    fmt(r["f1"]),
                    fmt(r["roc_auc"]),
                ]
            )
        return out

    add_table(
        doc,
        ["Model", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC"],
        rows_for("prompt_injection"),
        "Table 2. Held-out test performance on the prompt-injection task.",
    )
    add_figure(
        doc,
        "fig_pi_metrics.png",
        "Figure 6. Prompt-injection test accuracy, precision, recall, and F1 for every baseline and classifier.",
    )
    add_para(
        doc,
        "Figure 6 shows that the learned models sit above the length baseline, while the keyword rule "
        "remains weak. The SVM confusion matrix in Figure 7 contains 55 true benign predictions, 5 false "
        "positives, 4 false negatives, and 35 true injections. The detector is usable as a first filter, "
        "but the test set has only 99 prompts, so the bootstrap interval around the SVM F1 is wide: "
        f"[{fmt(quality['prompt_injection']['bootstrap_svm']['ci95_low'])}, "
        f"{fmt(quality['prompt_injection']['bootstrap_svm']['ci95_high'])}].",
    )
    add_figure(
        doc,
        "fig_pi_cm_svm.png",
        "Figure 7. SVM confusion matrix on the prompt-injection test set.",
        width=4.6,
    )
    add_figure(
        doc,
        "fig_pi_roc.png",
        "Figure 8. ROC curves of Naive Bayes and the linear SVM on the prompt-injection test set.",
        width=4.8,
    )
    add_para(
        doc,
        "Figure 8 shows that both ranking models separate the classes better than a random ranker. The "
        "SVM curve is slightly stronger, which matches its higher ROC-AUC in Table 2. Ranking quality "
        "matters if a deployed filter uses a score threshold rather than a hard label.",
    )

    add_heading_styled(doc, "5.2  Jailbreak detection", 2)
    add_para(
        doc,
        f"Table 3 reports the jailbreak test results. The majority baseline again has F1 0.000. The "
        f"keyword baseline has recall {fmt(metric_row(main_df,'jailbreak','keyword')['recall'])} but "
        f"precision only {fmt(metric_row(main_df,'jailbreak','keyword')['precision'])}. The length-only "
        f"baseline has high recall ({fmt(jb_len['recall'])}) but F1 only {fmt(jb_len['f1'])}, so length "
        f"alone is not enough. The learned models remain strong after near-duplicate cleaning. kNN "
        f"reaches the best F1, {fmt(jb_knn['f1'])}. Naive Bayes and the SVM both reach "
        f"{fmt(jb_svm['f1'])}, and the SVM ROC-AUC is {fmt(jb_svm['roc_auc'])}.",
    )
    add_table(
        doc,
        ["Model", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC"],
        rows_for("jailbreak"),
        "Table 3. Held-out test performance on the jailbreak task.",
    )
    add_figure(
        doc,
        "fig_jb_metrics.png",
        "Figure 9. Jailbreak test accuracy, precision, recall, and F1 for every baseline and classifier.",
    )
    add_figure(
        doc,
        "fig_jb_cm_svm.png",
        "Figure 10. SVM confusion matrix on the jailbreak test set.",
        width=4.6,
    )
    add_para(
        doc,
        "Figure 10 shows that the SVM makes one false-positive error on the jailbreak test set: 197 of "
        "198 benign prompts are classified correctly, and 10 of 82 jailbreak prompts are missed. That "
        "error pattern is still attractive for a filter that should not annoy ordinary users, although "
        "the missed attacks remain a residual risk. Figure 11 shows strong ROC curves for Naive Bayes "
        "and the SVM.",
    )
    add_figure(
        doc,
        "fig_jb_roc.png",
        "Figure 11. ROC curves of Naive Bayes and the linear SVM on the jailbreak test set.",
        width=4.8,
    )

    add_heading_styled(doc, "5.3  Combined binary and three-class detection", 2)
    add_para(
        doc,
        f"When the two corpora are merged into one benign-versus-malicious task, the SVM reaches "
        f"accuracy {fmt(comb_svm['accuracy'])} and F1 {fmt(comb_svm['f1'])}. Naive Bayes is close, with "
        f"F1 {fmt(metric_row(main_df,'combined_binary','naive_bayes')['f1'])}. The combined binary score "
        "is higher than either single-corpus score, which suggests that the two malicious families "
        "share some useful lexical structure once both are present in training.",
    )
    add_table(
        doc,
        ["Model", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC"],
        rows_for("combined_binary"),
        "Table 4. Held-out test performance on the combined binary task.",
    )
    add_figure(
        doc,
        "fig_combined_metrics.png",
        "Figure 12. Combined binary test metrics for baselines and course classifiers.",
    )
    add_para(
        doc,
        f"The three-class task asks the model to distinguish benign, injection, and jailbreak prompts. "
        f"The SVM reaches accuracy {fmt(multi_svm['accuracy'])} and macro-F1 {fmt(multi_svm['f1'])}, with "
        f"macro ROC-AUC {fmt(multi_svm['roc_auc'])}. kNN is almost identical in accuracy. Table 5 and "
        "Figure 13 show that macro-F1 is lower than accuracy because the injection class is smaller and "
        "harder. Figure 14 shows the SVM confusion matrix: most errors are injection prompts predicted "
        "as benign, plus a smaller number of jailbreak prompts predicted as benign.",
    )
    add_table(
        doc,
        ["Model", "Accuracy", "Macro-P", "Macro-R", "Macro-F1", "ROC-AUC"],
        rows_for("combined_multiclass"),
        "Table 5. Held-out test performance on the combined three-class task.",
    )
    add_figure(
        doc,
        "fig_multiclass_metrics.png",
        "Figure 13. Combined three-class test metrics. Precision, recall, and F1 are macro-averaged.",
    )
    add_figure(
        doc,
        "fig_multi_cm_svm.png",
        "Figure 14. SVM confusion matrix on the three-class test set.",
        width=4.8,
    )

    add_heading_styled(doc, "5.4  Cross-validation stability", 2)
    add_para(
        doc,
        "Five-fold cross-validation on train plus validation confirms that the held-out ranking is not "
        "an accident of one split. On the jailbreak task, SVM mean F1 is 0.952 with standard deviation "
        "0.015. Naive Bayes and kNN are similarly stable. On the injection task, SVM mean F1 is 0.818 "
        "with standard deviation 0.026. That cross-validation score is lower than the single test F1 of "
        f"{fmt(pi_svm['f1'])}, which is a warning that the injection test split is somewhat favorable. "
        "Figures 15 and 16 plot these means and standard deviations.",
    )
    add_figure(
        doc,
        "fig_jb_cv.png",
        "Figure 15. Five-fold cross-validation F1 on the jailbreak train-plus-validation pool.",
    )
    add_figure(
        doc,
        "fig_pi_cv.png",
        "Figure 16. Five-fold cross-validation F1 on the prompt-injection train-plus-validation pool.",
    )
    add_para(
        doc,
        "The injection folds vary more than the jailbreak folds. That is consistent with the smaller "
        "sample and with the more diverse wording of the injection corpus, which includes translated "
        "prompts and stacked benign-plus-injection texts.",
    )

    add_heading_styled(doc, "5.5  Feature ablation", 2)
    add_para(
        doc,
        "Table 6 reports the feature ablation. Lexical-only features are clearly weaker than token "
        "features. On the jailbreak task, SVM F1 falls from 0.929 with TF-IDF to 0.840 with lexical "
        "features, then rises to 0.949 when the two views are combined. On the injection task, the "
        "combined SVM reaches F1 0.907, better than TF-IDF alone. Bag-of-words and TF-IDF are close "
        "on both tasks. Figures 17 and 18 show the same pattern visually.",
    )

    abl_rows = []
    for _, r in ablation_df.iterrows():
        if r["task"] in {"prompt_injection", "jailbreak"} and r["model"] == "svm":
            abl_rows.append([r["task"], r["features"], fmt(r["accuracy"]), fmt(r["f1"]), fmt(r["roc_auc"])])
    add_table(
        doc,
        ["Task", "Features", "Accuracy", "F1", "ROC-AUC"],
        abl_rows,
        "Table 6. SVM feature ablation on the two primary tasks.",
    )
    add_figure(
        doc,
        "fig_pi_ablation.png",
        "Figure 17. Feature ablation F1 on the prompt-injection task for Naive Bayes, SVM, and decision tree.",
    )
    add_figure(
        doc,
        "fig_jb_ablation.png",
        "Figure 18. Feature ablation F1 on the jailbreak task for Naive Bayes, SVM, and decision tree.",
    )
    add_para(
        doc,
        "The ablation supports two conclusions. First, the course text representations are doing most "
        "of the work; a short cue list is not enough. Second, lexical features still add value when "
        "they are concatenated with TF-IDF, especially on the injection task where some attacks are "
        "short and the extra length or cue counts help.",
    )

    add_heading_styled(doc, "5.6  Cross-dataset transfer", 2)
    add_para(
        doc,
        "Table 7 and Figure 19 report transfer F1 on held-out target test sets. Training on injection "
        "prompts and testing on jailbreak prompts yields only moderate F1, about 0.58 to 0.63. "
        "Training on jailbreak prompts and testing on injection prompts is worse: SVM F1 falls "
        "to 0.267, with perfect precision but recall of only 0.154. The jailbreak model has learned a "
        "narrow style and refuses to fire on many injection prompts. When the training set contains "
        "both families, transfer recovers: the combined SVM reaches F1 0.987 on the injection test set "
        "and F1 0.988 on the jailbreak test set.",
    )
    transfer_rows = []
    for _, r in transfer_df.iterrows():
        if r["model"] in {"naive_bayes", "svm", "bagging"}:
            transfer_rows.append([r["setting"], r["model"], fmt(r["precision"]), fmt(r["recall"]), fmt(r["f1"])])
    add_table(
        doc,
        ["Setting", "Model", "Precision", "Recall", "F1"],
        transfer_rows,
        "Table 7. Cross-dataset transfer on held-out target test splits.",
    )
    add_figure(
        doc,
        "fig_cross_dataset.png",
        "Figure 19. Cross-dataset F1 for five classifiers under four train-to-test settings.",
        width=6.2,
    )
    add_para(
        doc,
        "Figure 19 is the most important robustness result in the study. In-dataset excellence does not "
        "survive a change of attack family. A practical detector therefore needs training examples from "
        "each family it is expected to catch, and it needs periodic refresh as new prompt styles appear.",
    )

    add_heading_styled(doc, "5.7  Association rules and token analysis", 2)
    add_para(
        doc,
        "Association mining on the injection training pool produces a small set of high-confidence rules. "
        "The token forget implies the injection class with support 0.047, confidence 1.000, and lift 2.548. "
        "The token now has confidence 0.962 and lift 2.450. Figure 20 shows the tokens most "
        "enriched in the injection class.",
    )
    add_figure(
        doc,
        "fig_pi_tokens.png",
        "Figure 20. Tokens with the largest class-conditional rate difference on the prompt-injection task.",
        width=5.8,
    )
    add_para(
        doc,
        "On the jailbreak task the rules are stronger and more corpus-specific. The token chatgpt implies "
        "the jailbreak class with support 0.156, confidence 1.000, and lift 3.419. Several two-token "
        "rules that include chatgpt or responses also have confidence 1.000. Figure 21 shows that "
        "chatgpt, always, prompt, and response are far more common in jailbreak prompts than in benign "
        "prompts. These markers explain the high in-dataset scores. They also show a dataset artifact: "
        "many public jailbreak templates address a named chatbot directly, while the benign prompts do not.",
    )
    add_figure(
        doc,
        "fig_jb_tokens.png",
        "Figure 21. Tokens with the largest class-conditional rate difference on the jailbreak task.",
        width=5.8,
    )
    jb_rule_rows = []
    for rule in results["jailbreak"]["association_rules"][:8]:
        jb_rule_rows.append(
            [rule["antecedent"], rule["support"], rule["confidence"], rule["lift"]]
        )
    add_table(
        doc,
        ["Antecedent", "Support", "Confidence", "Lift"],
        jb_rule_rows,
        "Table 8. Top class-association rules for the jailbreak class on the training pool.",
    )
    add_para(
        doc,
        "Table 8 should be read as a description of this public corpus, not as a complete theory of "
        "jailbreaks. A future attacker who simply avoids the token chatgpt would evade a rule that "
        "depends on that marker. The statistical classifiers use a wider set of n-grams, but they can "
        "still overfit the same collection bias. This is why the transfer experiment is essential.",
    )

    add_heading_styled(doc, "5.8  Robustness checks", 2)
    add_para(
        doc,
        "Three extra checks test whether the headline scores are trustworthy. First, a single-token "
        "rule that flags a jailbreak test prompt when it contains the word chatgpt reaches F1 "
        f"{fmt(quality['jailbreak']['token_baselines'][0]['f1'])} with perfect precision. That is far "
        "above the majority baseline, so the corpus does contain a collection artifact. Second, after "
        "the tokens chatgpt, prompt, response, and responses are deleted from every jailbreak prompt, "
        f"the SVM F1 remains {fmt(quality['jailbreak']['drop_template_tokens']['svm_f1'])}. The detector "
        "is therefore not only memorizing one chatbot name. Third, the official deepset split, which "
        "was not used for the main hyperparameter search, gives Naive Bayes F1 "
        f"{fmt(quality['official_pi_split']['nb']['point_f1'])} and SVM F1 "
        f"{fmt(quality['official_pi_split']['svm']['point_f1'])}. Those official-split scores are lower "
        "than the cleaned random-split SVM score, and they are the more conservative estimate for "
        "prompt-injection detection.",
    )
    add_para(
        doc,
        "Bootstrap resampling of the cleaned test sets gives a jailbreak SVM F1 interval of "
        f"[{fmt(quality['jailbreak']['bootstrap_svm']['ci95_low'])}, "
        f"{fmt(quality['jailbreak']['bootstrap_svm']['ci95_high'])}] and an injection SVM F1 interval of "
        f"[{fmt(quality['prompt_injection']['bootstrap_svm']['ci95_low'])}, "
        f"{fmt(quality['prompt_injection']['bootstrap_svm']['ci95_high'])}]. The injection interval is "
        "wide because the test set is small. For that reason the report treats the official split and "
        "the cross-validation mean as necessary companions to the single held-out score.",
    )
    add_table(
        doc,
        ["Check", "Setting", "F1"],
        [
            ["Token rule", "jailbreak test, flag chatgpt", fmt(quality["jailbreak"]["token_baselines"][0]["f1"])],
            ["Token ablation", "jailbreak SVM after deleting template tokens", fmt(quality["jailbreak"]["drop_template_tokens"]["svm_f1"])],
            ["Official split", "deepset SVM", fmt(quality["official_pi_split"]["svm"]["point_f1"])],
            ["Official split", "deepset Naive Bayes", fmt(quality["official_pi_split"]["nb"]["point_f1"])],
            ["Bootstrap 95% CI", "jailbreak SVM", f"{fmt(quality['jailbreak']['bootstrap_svm']['ci95_low'])} to {fmt(quality['jailbreak']['bootstrap_svm']['ci95_high'])}"],
            ["Bootstrap 95% CI", "injection SVM", f"{fmt(quality['prompt_injection']['bootstrap_svm']['ci95_low'])} to {fmt(quality['prompt_injection']['bootstrap_svm']['ci95_high'])}"],
        ],
        "Table 9. Robustness checks for the main detection claims.",
    )

    # 6 Discussion
    add_heading_styled(doc, "6  Discussion", 1)
    add_heading_styled(doc, "6.1  Why the jailbreak task is easier", 2)
    add_para(
        doc,
        "The jailbreak scores are high because the public corpus contains strong stylistic regularities. "
        "Jailbreak prompts are longer, more repetitive, and more likely to mention a chatbot, a response "
        "format, or an unrestricted persona. Benign prompts in the same collection are ordinary NLP "
        "tasks and role-play requests. A linear model can separate those two writing styles with little "
        "difficulty. The injection corpus is harder because many injections are short, some are "
        "translated, and some deliberately hide the override inside an otherwise ordinary request.",
    )
    add_para(
        doc,
        "This difference is a useful teaching result. A high classroom score is not automatically a "
        "high security score. The course lectures warn that a pattern is interesting only if it remains "
        "valid on new data. The transfer experiment is the new-data test, and it fails when the new "
        "data come from the other attack family. The correct interpretation is therefore modest: "
        "classical text mining can detect known public prompt-attack styles, and it can do so cheaply, "
        "but it must be trained on representative styles and monitored for drift.",
    )

    add_heading_styled(doc, "6.2  Classifier behavior", 2)
    add_para(
        doc,
        "Naive Bayes is the most faithful course baseline for text and remains competitive on every "
        "in-dataset task. Its speed is also attractive: fit times are a few milliseconds. The linear "
        "SVM is the most consistent ranking model and often the best or second-best F1 model. kNN is "
        "the strongest jailbreak classifier on the held-out test set, which is plausible when malicious "
        "prompts form tight lexical neighborhoods. Bagging does not beat the linear models on the "
        "injection task after near-duplicate cleaning. AdaBoost is uneven: it is strong on jailbreaks "
        "and weak on injections, probably because the injection corpus contains stacked and translated "
        "examples that behave like noise for a stump ensemble.",
    )
    add_para(
        doc,
        "The keyword baseline is a useful negative result. Hand-written cues catch some attacks and "
        "can be precise, but they miss many injections and raise too many jailbreak false alarms. "
        "Statistical learning over the full token distribution is clearly better. At the same time, "
        "the lexical ablation shows that a few well-chosen numeric cues still help when they are "
        "combined with TF-IDF.",
    )

    add_heading_styled(doc, "6.3  Error analysis", 2)
    add_para(
        doc,
        "The SVM injection errors are mixed: 5 benign prompts are blocked and 4 injections are missed. "
        "Three of the four missed injections are shorter than 80 characters, which matches the earlier "
        "observation that short attacks are harder. On the jailbreak task the SVM misses 10 attacks and "
        "blocks 1 benign prompt. The missed jailbreaks are not short; their median length is about 741 "
        "characters, so the failures are stylistic rather than a simple length effect. In a deployed "
        "system, a missed attack is more serious than a false alarm, so a lower decision threshold or "
        "a second-stage review could be justified even if precision falls.",
    )
    add_para(
        doc,
        "The three-class confusion matrix adds another observation. The model rarely confuses injection "
        "with jailbreak, but it does confuse both attack classes with benign prompts. The detector is "
        "therefore better at saying that something is wrong than at naming the exact attack family. "
        "For a front-end filter, a binary malicious flag may be enough. For an analyst console, the "
        "three-class label is still useful when the model is confident.",
    )

    add_heading_styled(doc, "6.4  Limitations", 2)
    add_para(
        doc,
        "The study has several limitations. The corpora are public and relatively small, especially the "
        "injection test set of 99 prompts. Labels reflect the collectors' definitions, not a universal "
        "security policy. The jailbreak corpus contains collection artifacts that inflate in-dataset "
        "scores. The detector sees only the prompt text, not retrieved documents, tool outputs, or "
        "multi-turn history. Indirect injection through web pages is therefore only partly represented. "
        "Finally, the experiments do not measure adaptive attackers who rewrite a prompt after observing "
        "the filter. Those limitations do not cancel the classroom value of the study, but they bound "
        "the operational claim.",
    )
    add_para(
        doc,
        "Ethical limits were imposed from the start. The project uses public labeled text for detection "
        "research. It does not publish new jailbreak strings, does not attack a live model, and does "
        "not provide a procedure for bypassing a safety filter. Short token names are discussed only "
        "as corpus statistics.",
    )

    add_heading_styled(doc, "6.5  Implications for web mining practice", 2)
    add_para(
        doc,
        "For a web application that embeds a language model, the practical recommendation is to treat "
        "every external string as untrusted data. A cheap TF-IDF plus SVM or Naive Bayes filter can "
        "remove a large fraction of known public attack styles before the expensive model is called. "
        "The filter should be trained on more than one attack family, evaluated with recall as well as "
        "accuracy, and retrained when logs show a new style. Association rules can help an analyst "
        "see why the filter fired, but they should not be the only defense.",
    )
    add_para(
        doc,
        "The same pipeline can later be extended to retrieved web pages, which would make the project "
        "even closer to classical web mining. A page could be classified as containing an injected "
        "instruction, and the surrounding application could then quote the page as data rather than "
        "executing it as instruction. That extension is left for future work because the present "
        "report stays within the two prompt corpora and the methods taught this semester.",
    )

    # 7 Conclusion
    add_heading_styled(doc, "7  Conclusion and Future Work", 1)
    add_para(
        doc,
        "This report formulated prompt-injection and jailbreak detection as a web and text mining "
        "problem and solved it with the classification, evaluation, and association methods taught in "
        "the course. Public corpora were cleaned and split, prompts were represented with TF-IDF and "
        "lexical features, and six course classifiers were compared with majority, keyword, and length "
        "baselines. After near-duplicate cleaning, jailbreak detection reached F1 "
        f"{fmt(jb_knn['f1'])} with kNN, and prompt-injection detection reached F1 {fmt(pi_svm['f1'])} "
        "with the linear SVM. Combined training produced a strong binary detector and a useful "
        "three-class detector. Cross-dataset tests showed that the two attack families do not transfer "
        "automatically.",
    )
    add_para(
        doc,
        "The work supports three conclusions. First, classical supervised text mining is a practical "
        "first filter for known prompt-attack styles. Second, evaluation must include recall, F1, "
        "ablation, and transfer, not only accuracy on one random split. Third, descriptive association "
        "rules are valuable for interpretation, but they also reveal corpus artifacts that a careful "
        "analyst must discount.",
    )
    add_para(
        doc,
        "Future work can extend the detector to indirect injection in retrieved web pages and emails, "
        "add character n-grams for obfuscated prompts, and study threshold selection under an explicit "
        "false-negative cost. A later project could also combine the text filter with retrieval-time "
        "provenance, so that a web page is never allowed to issue instructions. Reinforcement learning, "
        "which was introduced late in the course, could eventually be used to adapt the filter from "
        "analyst feedback, but that is outside the present experimental scope.",
    )
    add_para(
        doc,
        "In summary, the semester methods are sufficient to build, evaluate, and criticize a real "
        "security-oriented mining system. The system is not a complete defense for language-model "
        "applications, but it is a transparent and reproducible starting point, and the experiments "
        "show both its strength on known public styles and its weakness under distribution shift.",
    )

    # References
    add_heading_styled(doc, "References", 1)
    references = [
        "[1] F. Perez and I. Ribeiro, \"Ignore previous prompt: Attack techniques for language models,\" NeurIPS ML Safety Workshop, 2022.",
        "[2] K. Greshake, S. Abdelnabi, S. Mishra, C. Endres, T. Holz, and M. Fritz, \"Not what you've signed up for: Compromising real-world LLM-integrated applications with indirect prompt injection,\" AISec Workshop, 2023.",
        "[3] Y. Liu, Y. Jia, R. Geng, J. Jia, and N. Z. Gong, \"Formalizing and benchmarking prompt injection attacks and defenses,\" USENIX Security, 2024.",
        "[4] A. Wei, N. Haghtalab, and J. Steinhardt, \"Jailbroken: How does LLM safety training fail?\" NeurIPS, 2023.",
        "[5] X. Shen, Z. Chen, M. Backes, Y. Shen, and Y. Zhang, \"Do anything now: Characterizing and evaluating in-the-wild jailbreak prompts on large language models,\" ACM CCS, 2024.",
        "[6] A. McCallum and K. Nigam, \"A comparison of event models for Naive Bayes text classification,\" AAAI Workshop on Learning for Text Categorization, 1998.",
        "[7] T. Joachims, \"Text categorization with support vector machines: Learning with many relevant features,\" ECML, 1998.",
        "[8] L. Breiman, \"Bagging predictors,\" Machine Learning, vol. 24, no. 2, pp. 123-140, 1996.",
        "[9] Y. Freund and R. E. Schapire, \"A decision-theoretic generalization of on-line learning and an application to boosting,\" Journal of Computer and System Sciences, vol. 55, no. 1, pp. 119-139, 1997.",
        "[10] R. Agrawal and R. Srikant, \"Fast algorithms for mining association rules,\" VLDB, 1994.",
        "[11] J. Han, M. Kamber, and J. Pei, Data Mining: Concepts and Techniques, 3rd ed. Morgan Kaufmann, 2011.",
        "[12] B. Liu, Web Data Mining: Exploring Hyperlinks, Contents, and Usage Data, 2nd ed. Springer, 2011.",
        "[13] deepset, \"prompt-injections dataset,\" Hugging Face, 2023. [Online]. Available: https://huggingface.co/datasets/deepset/prompt-injections",
        "[14] jackhhao, \"jailbreak-classification dataset,\" Hugging Face, 2023. [Online]. Available: https://huggingface.co/datasets/jackhhao/jailbreak-classification",
        "[15] OWASP Foundation, \"OWASP Top 10 for Large Language Model Applications,\" 2025.",
        "[16] C. Li, Web Data Mining lecture notes, Sichuan University, 2026.",
    ]
    for ref in references:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.left_indent = Cm(0.75)
        p.paragraph_format.first_line_indent = Cm(-0.75)
        p.paragraph_format.line_spacing = 1.15
        p.paragraph_format.space_after = Pt(4)
        run = p.add_run(ref)
        set_run_font(run, size=11)

    doc.save(OUT_DOCX)
    print(f"Wrote {OUT_DOCX}")


if __name__ == "__main__":
    main()
