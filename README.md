# Prompt Engineering Toolkit

A practical Python-based Prompt Engineering Toolkit built using the Google Gemini API. This project explores how prompt design, reasoning instructions, structured outputs, and model sampling behavior influence the quality, consistency, and reliability of Large Language Model (LLM) responses.

The toolkit includes experiments for:

- Customer support ticket classification
- Prompt improvement and comparison
- Plain prompting versus step-by-step prompting
- Sampling behavior experiments
- Structured resume information extraction
- JSON output validation using Pydantic
- Evaluation of prompt quality using accuracy, precision, and recall

---

## 1. Project Objectives

- Build and evaluate a customer support ticket classification dataset.
- Compare three prompt engineering strategies.
- Improve classification prompts using a separate development dataset.
- Measure category, priority, and combined classification accuracy.
- Compare plain prompting with step-by-step prompting.
- Investigate response variation through repeated generation requests.
- Extract structured information from sample resume paragraphs.
- Validate generated JSON using Pydantic.
- Compare extraction with and without JSON mode.
- Identify weaknesses in poorly designed prompts and improve them.
- Document experimental results, limitations, and responsible AI considerations.

---

## 2. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Google Gemini API | Large Language Model |
| google-genai | Gemini API integration |
| Pydantic | Structured output validation |
| pytest | Automated testing |
| NumPy | Numerical operations |
| Pandas | Data handling |
| tiktoken | Token counting |
| python-dotenv | Environment variable management |

**LLM used:** `gemini-3.5-flash-lite`

---

## 3. Project Structure

```text
Prompt Engineering Toolkit/
│
├── data/
│   ├── golden_tickets.json
│   ├── classification_dev.json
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
│   ├── classification_summary.json
│   ├── classification_v1_results.json
│   ├── classification_v2_results.json
│   ├── classification_v3_results.json
│   ├── classification_v1_improved_v4_results.json
│   ├── classification_v2_improved_results.json
│   ├── classification_v3_improved_results.json
│   ├── classification_dev_summary.json
│   ├── classification_dev_v1_improved_results.json
│   ├── classification_dev_v2_improved_results.json
│   ├── classification_dev_v3_improved_results.json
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
├── compare_results.py
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

---

## 4. Experiments and Results

### Experiment 1: Customer Support Ticket Classification

The classification experiment evaluates customer support tickets using three categories and three priority levels.

**Categories**

- Billing
- Technical
- Account

**Priority levels**

- High
- Medium
- Low

The original golden dataset contains 15 tickets. Three baseline prompt approaches were evaluated against this dataset.

#### 4.1 Baseline evaluation

| Prompt Version | Correct | Accuracy |
|---|---:|---:|
| V1 – Basic Prompt | 14/15 | 93.33% |
| V2 – Structured Prompt | 10/15 | 66.67% |
| V3 – Few-Shot Prompt | 14/15 | 93.33% |

#### 4.2 Prompt improvement strategy

Three improved prompts were developed using clearer instructions, category definitions, priority definitions, decision principles, and few-shot examples.

A separate development dataset was created to guide prompt improvements without repeatedly tuning against the golden dataset.

#### 4.3 Development dataset

The development dataset contains 15 synthetic customer support tickets.

| Category | Number of Tickets |
|---|---:|
| Billing | 5 |
| Technical | 5 |
| Account | 5 |
| **Total** | **15** |

The dataset was used to identify classification errors and refine the improved prompts.

#### 4.4 Final development evaluation

All three improved prompts achieved 100% accuracy on the development dataset after refinement.

| Improved Prompt | Correct | Incorrect | Accuracy |
|---|---:|---:|---:|
| V1 Improved | 15/15 | 0 | 100.00% |
| V2 Improved | 15/15 | 0 | 100.00% |
| V3 Improved | 15/15 | 0 | 100.00% |

**Development evaluation metrics**

| Metric | V1 Improved | V2 Improved | V3 Improved |
|---|---:|---:|---:|
| Combined Accuracy | 100% | 100% | 100% |
| Category Accuracy | 100% | 100% | 100% |
| Priority Accuracy | 100% | 100% | 100% |

Results are saved in:

- `results/classification_dev_v1_improved_results.json`
- `results/classification_dev_v2_improved_results.json`
- `results/classification_dev_v3_improved_results.json`
- `results/classification_dev_summary.json`

#### 4.5 Improved prompts: Golden-set evaluation

After prompt development, all three improved prompts were evaluated against the original 15-ticket golden dataset.

| Prompt Version | Correct | Accuracy |
|---|---:|---:|
| V1 Improved | 13/15 | 86.67% |
| V2 Improved | 12/15 | 80.00% |
| V3 Improved | 12/15 | 80.00% |

**Detailed evaluation metrics**

| Metric | V1 Improved | V2 Improved | V3 Improved |
|---|---:|---:|---:|
| Combined Accuracy | 86.67% | 80.00% | 80.00% |
| Category Accuracy | 100.00% | 100.00% | 100.00% |
| Priority Accuracy | 86.67% | 80.00% | 80.00% |

#### 4.6 Baseline versus improved comparison

| Prompt Version | Baseline Accuracy | Improved Accuracy | Change |
|---|---:|---:|---:|
| V1 | 93.33% | 86.67% | -6.66 percentage points |
| V2 | 66.67% | 80.00% | +13.33 percentage points |
| V3 | 93.33% | 80.00% | -13.33 percentage points |

**Key observations**

- V1 baseline achieved the highest golden-set accuracy at 93.33%.
- V2 improved from 66.67% to 80.00%.
- V1 and V3 improved prompts scored lower than their respective baselines.
- All six evaluations achieved 100% category accuracy.
- The remaining classification errors were related to priority prediction.
- The development results were higher than the golden-set results, demonstrating why independent evaluation is important.

**Conclusion**

Prompt improvements did not consistently improve performance on unseen evaluation examples. V2 showed a measurable improvement, while V1 and V3 did not.

The experiment demonstrates that a prompt achieving high development accuracy does not necessarily generalize to an independent dataset.

---

### Experiment 2: Reasoning Comparison

Compared two prompting approaches using five word problems:

1. Plain prompting.
2. Prompting that explicitly requests step-by-step reasoning.

**Results**

| Method | Correct Answers | Accuracy |
|---|---:|---:|
| Plain Prompting | 5/5 | 100% |
| Step-by-Step Prompting | 5/5 | 100% |

A fraction parsing issue was identified during evaluation. The answer parser was updated to correctly handle fractional answers such as `3/8`.

Both approaches achieved the same accuracy in this small experiment.

**Conclusion:** These results do not establish that step-by-step prompting improves accuracy.

---

### Experiment 3: Sampling Parameters

Investigated the intended influence of temperature and top-p on creative text generation.

The task was to generate a short creative story about a robot discovering a garden on Mars.

**Planned temperature settings**

| Temperature | Number of Runs |
|---|---:|
| 0.0 | 5 |
| 0.7 | 5 |
| 1.2 | 5 |

**Planned top-p settings**

| Top-p | Temperature | Number of Runs |
|---|---:|---:|
| 0.3 | 0.7 | 5 |
| 0.95 | 0.7 | 5 |

Total generated responses: **25**

**Model limitation**

The selected `gemini-3.5-flash-lite` model does not support the temperature and top-p controls used in the experiment.

The implementation was updated to avoid sending unsupported parameters.

Repeated generation requests were still performed to observe response variation.

**Observations**

- Responses varied across repeated API calls.
- Creative outputs showed differences in wording and story details.
- The model did not apply the requested temperature and top-p settings.

**Important limitation:** These experiments cannot establish the effect of temperature or top-p because the selected model did not support those controls. The observed response variation must not be attributed to the requested sampling settings.

Results are saved in:

`results/sampling_results.json`

---

### Experiment 4: Structured Resume Extraction

Created five sample resume paragraphs and extracted:

- `name`
- `skills`
- `years_experience`

Used Pydantic to validate generated structured output.

Compared extraction with and without JSON mode.

**Prompt improvements**

Updated the extraction prompt with stricter instructions:

- Extract only explicitly stated skills and competencies.
- Do not treat job titles as skills.
- Exclude degree names and education subjects.
- Do not infer skills from responsibilities or experience.
- Do not add related technologies that are not explicitly mentioned.
- Avoid duplicate skills.
- Return only the required JSON structure.

**Recorded final results**

| Metric | Without JSON Mode | With JSON Mode |
|---|---:|---:|
| Total Resumes | 5 | 5 |
| Valid Outputs | 5 | 5 |
| Invalid Outputs | 0 | 0 |
| Name Accuracy | 100% | 100% |
| Experience Accuracy | 100% | 100% |
| Average Skill Precision | 96.00% | 100.00% |
| Average Skill Recall | 93.33% | 100.00% |

**Observations**

- Both approaches generated five valid outputs.
- Both achieved 100% name and experience accuracy.
- JSON mode achieved 100% average skill precision and recall on this dataset.
- Without JSON mode, some skills were combined or not matched exactly against the expected skill list.
- Clearer extraction constraints improved structured output quality.

Valid JSON does not necessarily mean extracted information is factually correct. Results are based on five sample resumes and do not guarantee performance on unseen resumes.

---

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

The original and improved prompts and their responses are saved in:

`results/prompt_improvement_results.json`

---

## 5. Installation and Setup

### Prerequisites

- Python 3.x
- Git
- Google Gemini API key
- Internet connection for API-based experiments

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

---

## 6. Running the Project

Run the main application:

```bash
python main.py
```

### Run individual experiments

**Baseline classification evaluation**

```bash
python -m src.evaluation
```

**Development classification evaluation**

```powershell
python -c "from src.evaluation import evaluate_all_development; evaluate_all_development()"
```

**Evaluate individual improved prompts**

```powershell
python -c "from src.evaluation import evaluate_development; evaluate_development('v1_improved')"
```

```powershell
python -c "from src.evaluation import evaluate_development; evaluate_development('v2_improved')"
```

```powershell
python -c "from src.evaluation import evaluate_development; evaluate_development('v3_improved')"
```

**Reasoning comparison**

```bash
python -m src.reasoning
```

**Sampling experiment**

```bash
python -m src.sampling
```

**Structured extraction**

```bash
python -m src.extraction
```

**Extraction evaluation**

```bash
python -m src.extraction_evaluation
```

**Prompt improvement experiment**

```bash
python -m src.prompt_improvement
```

### Inspect saved results

For example, inspect the golden-set summary:

```powershell
Get-Content results\classification_summary.json
```

Inspect development results:

```powershell
Get-Content results\classification_dev_summary.json
```

### Compare baseline and improved golden results

Run:

```powershell
python compare_results.py
```

This script reads the six saved classification result files and prints a comparison of:

- Correct predictions
- Overall accuracy
- Category accuracy
- Priority accuracy

It does not make additional Gemini API calls.

---

## 7. Running Automated Tests

Run the complete test suite:

```bash
python -m pytest -v
```

**Previously recorded test results**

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

A successful run completes without syntax errors.

---

## 8. Limitations

- The datasets are small and may not represent real-world situations.
- Classification accuracy may be affected by overfitting to development examples.
- All three improved prompts achieved 100% development accuracy, but their golden-set accuracy was lower.
- Only V2 improved over its baseline in the golden-set evaluation.
- Sampling experiments use only five runs per requested setting.
- The selected Gemini model does not support the temperature and top-p controls used in the sampling experiment.
- Model responses may vary between API calls.
- Structured output validation checks schema and data types, not factual correctness.
- LLMs may generate unsupported or incorrect information.
- API rate limits and service availability can affect experiment execution.
- The reasoning experiment is too small to establish general conclusions about prompting strategies.
- Results from small synthetic datasets do not guarantee production performance.

---

## 9. Responsible AI and Fairness

- Always validate LLM outputs before using them in real applications.
- Do not treat generated classifications as unquestionable decisions.
- Verify extracted resume information against the original resume.
- Use human review for consequential decisions.
- Do not use automated resume extraction as the sole basis for recruitment decisions.
- Protect personal information and API credentials.
- Evaluate prompt performance on independent datasets before production deployment.
- Avoid training or evaluating prompts using leaked or duplicated test examples.
- Document model limitations and evaluation methodology transparently.

---

## 10. Future Improvements

- Increase the size of the golden ticket dataset.
- Evaluate prompts on larger, independent test datasets.
- Add automated experiment comparison charts.
- Measure token usage and API costs for each experiment.
- Add more resume examples and edge cases.
- Test additional LLM models.
- Add confidence and evidence fields to structured extraction.
- Improve automated reporting and experiment reproducibility.
- Add formal automated tests for retry behavior.
- Evaluate sampling parameters using a model that supports them.

---

## 11. Author

**Kalyana Sundar**

GitHub: [@kalyanasundar66](https://github.com/kalyanasundar66)

---

## 12. Repository

[Week4 Assessment – Task 4: Prompt Engineering Toolkit](https://github.com/kalyanasundar66/Week4_Assessment-Task-4-Prompt-Engineering-Toolkit)

---

**Project Status:** Prompt engineering experiments implemented and evaluated. Baseline and improved prompts were compared on the original golden dataset, and all three improved prompts achieved 100% accuracy on the separate development dataset. The independent golden-set results demonstrate that prompt improvements do not always translate into better generalization.
