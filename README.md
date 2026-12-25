# Prompt Engineering Toolkit

A practical Python-based Prompt Engineering Toolkit built using the Google Gemini API. This project evaluates different prompt engineering techniques and investigates how prompt structure, reasoning instructions, and sampling parameters affect LLM output quality, consistency, and reliability.

The toolkit includes experiments for support ticket classification, reasoning comparison, creative text generation, structured resume extraction, and prompt improvement.

---

## 1. Project Objectives

- Build and evaluate a 15-ticket support classification dataset.
- Compare three prompt engineering strategies.
- Measure classification accuracy before and after prompt improvement.
- Compare plain prompting with step-by-step prompting.
- Experiment with temperature and top-p sampling.
- Extract structured information from five resume paragraphs.
- Validate generated JSON using Pydantic.
- Compare extraction with and without JSON mode.
- Rewrite three poorly designed prompts.
- Document experimental results and limitations.

## 2. Technology Stack

| Technology | Purpose |
|---|---|
| Python 3.14.10 | Main programming language |
| Google Gemini API | Large Language Model |
| google-genai | Gemini API integration |
| Pydantic | Structured output validation |
| pytest | Automated testing |
| NumPy | Numerical operations |
| Pandas | Data handling |
| tiktoken | Token counting |
| python-dotenv | Environment variable management |

## 3. Project Structure

```text
Prompt Engineering Toolkit/
│
├── data/
│   ├── golden_tickets.json
│   ├── resume_paragraphs.json
│   └── word_problems.json
│
├── prompts/
│   ├── bad_prompts.json
│   ├── classification_v1.txt
│   ├── classification_v2.txt
│   ├── classification_v3.txt
│   ├── classification_v1_improved.txt
│   ├── classification_v2_improved.txt
│   └── classification_v3_improved.txt
│
├── results/
│   ├── .gitkeep
│   ├── classification_summary.json
│   ├── classification_v1_results.json
│   ├── classification_v2_results.json
│   ├── classification_v3_results.json
│   ├── classification_v1_improved_results.json
│   ├── classification_v1_improved_v2_results.json
│   ├── classification_v1_improved_v3_results.json
│   ├── classification_v1_improved_v4_results.json
│   ├── classification_v2_improved_results.json
│   ├── classification_v3_improved_results.json
│   ├── reasoning_results.json
│   ├── sampling_results.json
│   ├── extraction_results.json
│   ├── extraction_accuracy_summary.json
│   └── prompt_improvement_results.json
│
├── src/
│   ├── __init__.py
│   ├── classification.py
│   ├── config.py
│   ├── datasets.py
│   ├── evaluation.py
│   ├── extraction.py
│   ├── extraction_evaluation.py
│   ├── llm_client.py
│   ├── prompt_improvement.py
│   ├── reasoning.py
│   ├── sampling.py
│   ├── schemas.py
│   └── utils.py
│
├── tests/
│   ├── __init__.py
│   ├── test_classification.py
│   ├── test_datasets.py
│   ├── test_extraction_evaluation.py
│   └── test_schemas.py
│
├── main.py
├── verify_results.py
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## 4. Experiments and Results

### Experiment 1: Support Ticket Classification

Created a golden dataset containing 15 customer support tickets.

**Three classification categories:**

- Billing
- Technical
- Account

**Three priority levels:**

- High
- Medium
- Low

Compared three prompt engineering approaches on the same 15-ticket dataset.

**Baseline and final improved classification accuracy**

| Prompt Version | Baseline Accuracy | Final Improved Accuracy |
|---|---:|---:|
| V1 – Basic Prompt | 80.00% | **100.00%** |
| V2 – Structured Prompt | 73.33% | **100.00%** |
| V3 – Few-Shot Prompt | 86.67% | **100.00%** |

**Prompt strategies**

- V1 – Basic instructions for classification.
- V2 – Structured instructions using Role, Task, Constraints, and Output Format.
- V3 – Few-shot prompting using examples to guide the model.

**Improvements made**

- Added clearer category definitions.
- Defined priority levels using impact-based rules.
- Added specific classification rules for confusing tickets.
- Expanded few-shot examples and decision guidance.
- Re-evaluated the improved prompts against the golden dataset.

**Final V1 prompt improvements**

The revised V1 prompt was improved through targeted priority clarification:

1. Billing priority clarification fixed the invoice-copy and billing-address classification errors.
2. Technical priority clarification addressed application crashes and server failures that prevent customers from completing essential tasks.
3. Account priority rules clarified password-access, registered-email changes, profile updates, and account deactivation.

**Final V1 evaluation**

| Metric | Result |
|---|---:|
| Total Tickets | 15 |
| Correct Predictions | 15 |
| Incorrect Predictions | 0 |
| Final Accuracy | **100.00%** |

The final revised V1 evaluation was saved in:

`results/classification_v1_improved_v4_results.json`

All 15 ticket predictions matched their expected category and priority.

**Important limitation:** The improved prompts were refined after reviewing errors on the same golden dataset. This creates a risk of overfitting. The 100% accuracy should not be interpreted as guaranteed performance on unseen tickets. Independent test data is required to assess generalisation.

### Experiment 2: Reasoning Comparison

Compared two prompting approaches using five word problems.

1. Plain prompting.
2. Prompting that explicitly requests step-by-step reasoning.

**Results**

| Method | Correct Answers | Accuracy |
|---|---:|---:|
| Plain Prompting | 5/5 | 100% |
| Step-by-Step Prompting | 5/5 | 100% |

A fraction parsing issue was identified during evaluation. The answer parser was updated to correctly handle fractional answers such as `3/8`.

The final results reflect the corrected parser.

Both methods achieved the same accuracy in this experiment. Therefore, these results do not establish that step-by-step prompting improves accuracy.

### Experiment 3: Sampling Parameters

Investigated how temperature and top-p influence creative text generation.

The task was to generate a short creative story about a robot discovering a garden on Mars.

**Temperature experiment**

| Temperature | Number of Runs |
|---|---:|
| 0.0 | 5 |
| 0.7 | 5 |
| 1.2 | 5 |

**Top-p experiment**

| Top-p | Temperature | Number of Runs |
|---|---:|---:|
| 0.3 | 0.7 | 5 |
| 0.95 | 0.7 | 5 |

Total generated responses: **25**

**Observations**

- Temperature 0.0: Responses still showed variation in the experiment.
- Temperature 0.7: Produced varied creative responses.
- Temperature 1.2: Produced more imaginative and diverse responses.
- Top-p 0.3: Explored more constrained token selection.
- Top-p 0.95: Allowed a broader selection of candidate tokens.

These observations are qualitative and based on five runs per setting. They are not statistically conclusive.

### Experiment 4: Structured Resume Extraction

Created five sample resume paragraphs and extracted:

- `name`
- `skills`
- `years_experience`

Used Pydantic to validate the generated structured output.

Compared extraction with and without JSON mode.

**Prompt improvement**

Updated the extraction prompt with stricter instructions:

- Extract only explicitly stated skills and competencies.
- Do not treat job titles as skills.
- Exclude degree names and education subjects.
- Do not infer skills from responsibilities or experience.
- Do not add related technologies that are not explicitly mentioned.
- Avoid duplicate skills and return only the required JSON structure.

**Final results after prompt improvement**

| Metric | Without JSON Mode | With JSON Mode |
|---|---:|---:|
| Total Resumes | 5 | 5 |
| Valid Outputs | 5 | 5 |
| Invalid Outputs | 0 | 0 |
| Name Accuracy | 100% | 100% |
| Experience Accuracy | 100% | 100% |
| Average Skill Precision | 96.00% | **100.00%** |
| Average Skill Recall | 93.33% | **100.00%** |

**Observations**

- Both approaches generated five valid outputs.
- Both achieved 100% name and experience accuracy.
- JSON mode achieved 100% average skill precision and recall on this dataset.
- Without JSON mode, some skills were combined or not matched exactly against the expected skill list.
- Clearer extraction constraints improved the quality of structured output.

Valid JSON does not necessarily mean that extracted information is factually correct. Results are based on five sample resumes and do not guarantee performance on unseen resumes.

### Experiment 5: Bad Prompt Improvement

Selected three poorly designed prompts and rewrote them.

| ID | Task | Improvement |
|---|---|---|
| BP001 | Support Ticket Classification | Defined categories, priority rules, and JSON format |
| BP002 | Resume Extraction | Specified required fields and extraction constraints |
| BP003 | Mathematical Problem Solving | Added calculation steps and clear output requirements |

**Improvements introduced**

- Clear role definition.
- Specific task instructions.
- Explicit constraints.
- Defined output formats.
- Reduced ambiguity.
- More consistent responses.

The original and improved prompts and their responses are saved in `results/prompt_improvement_results.json`.

## 5. Installation and Setup

### Prerequisites

- Python 3.14.10 (the version used for project verification).
- Git.
- Google Gemini API key.
- Internet connection for API-based experiments.

### Step 1: Clone the Repository

```bash
git clone https://github.com/kalyanasundar66/Week4_Assessment-Task-4-Prompt-Engineering-Toolkit.git
```

Navigate into the project:

```bash
cd Week4_Assessment-Task-4-Prompt-Engineering-Toolkit
```

### Step 2: Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### Step 3: Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### Step 4: Configure Environment Variables

Create a `.env` file in the project root.

Use `.env.example` as a reference:

```env
GEMINI_API_KEY=your_api_key_here
GEMINI_MODEL=gemini-3.5-flash-lite
```

Replace `your_api_key_here` with your own Gemini API key.

**Security note:** Never upload your actual `.env` file or expose your API key on GitHub.

## 6. Running the Project

Run the main application:

```bash
python main.py
```

The application displays the saved experiment results from the `results/` directory.

### Verify Saved Classification Results

The final V1 result can be inspected using:

```powershell
Get-Content results\classification_v1_improved_v4_results.json
```

The saved V1 evaluation contains:

```text
Total Tickets: 15
Correct Predictions: 15
Incorrect Predictions: 0
Accuracy: 100.00%
```

These results are based on the completed evaluation of the 15-ticket golden dataset.

The existing verification script can also be run:

```bash
python verify_results.py
```

Its output depends on the result files and versions checked by that script.

## 7. Running Automated Tests

Run the complete test suite:

```bash
python -m pytest -v
```

**Verified test results**

| Metric | Result |
|---|---:|
| Tests Collected | 22 |
| Tests Passed | 22 |
| Tests Failed | 0 |
| Execution Time | 0.58 seconds |

The test suite covers:

- Classification dataset validation.
- Required ticket fields.
- Valid classification categories and priorities.
- Classification prompt availability.
- Few-shot prompt examples.
- Resume dataset validation.
- Bad prompt dataset validation.
- Skill precision and recall calculations.
- Pydantic schema validation.

### Python Compilation Check

Run:

```bash
python -m compileall -q main.py src tests
```

The command completed successfully without syntax errors.

## 8. Limitations

- The datasets are small and may not represent real-world situations.
- Classification accuracy may be affected by overfitting to the golden dataset.
- Sampling experiments use only five runs per setting.
- Model responses may vary between API calls.
- Structured output validation checks schema and data types, not factual correctness.
- LLMs may generate unsupported or incorrect information.
- API rate limits and service availability can affect experiment execution.
- The reasoning experiment is too small to establish general conclusions about prompting strategies.
- The final 100% classification accuracy is measured on the prompt-refinement dataset, not an independent test dataset.

## 9. Responsible AI and Fairness

- Always validate LLM outputs before using them in real applications.
- Do not treat generated classifications as unquestionable decisions.
- Verify extracted resume information against the original resume.
- Use human review for consequential decisions.
- Do not use automated resume extraction as the sole basis for recruitment decisions.
- Protect personal information and API credentials.
- Evaluate prompt performance on independent datasets before production deployment.

## 10. Future Improvements

- Increase the size of the golden ticket dataset.
- Evaluate improved prompts on unseen test examples.
- Add automated experiment comparison charts.
- Measure token usage and API costs for each experiment.
- Add more resume examples and edge cases.
- Test additional LLM models.
- Add confidence and evidence fields to structured extraction.
- Improve automated reporting and experiment reproducibility.

## 11. Author

**Kalyana Sundar**

GitHub: [@kalyanasundar66](https://github.com/kalyanasundar66)

## 12. Repository

[Week4 Assessment – Task 4: Prompt Engineering Toolkit](https://github.com/kalyanasundar66/Week4_Assessment-Task-4-Prompt-Engineering-Toolkit)

---

**Project Status:** Experiments completed, final improved V1 classification evaluation achieved 15/15 (100%) on the golden dataset, 22 automated tests passed, and Python compilation verified.