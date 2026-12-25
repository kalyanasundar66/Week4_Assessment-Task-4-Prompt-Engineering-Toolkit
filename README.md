# Prompt Engineering Toolkit

A practical Python-based Prompt Engineering Toolkit that explores how prompt design, reasoning instructions, structured outputs, and sampling parameters influence the quality, consistency, and reliability of Large Language Model (LLM) responses.

The project uses Google Gemini and locally hosted Ollama models to conduct prompt engineering experiments, evaluate model outputs, and compare different prompting strategies.

## 1. Project Objectives

- Build and evaluate a customer support ticket classification dataset.
- Compare three prompt engineering strategies.
- Improve classification prompts using a separate development dataset.
- Measure category, priority, and combined classification accuracy.
- Compare plain prompting with step-by-step prompting.
- Investigate temperature and top-p sampling behavior.
- Measure response diversity using quantitative metrics.
- Extract structured information from sample resume paragraphs.
- Validate generated JSON using Pydantic.
- Compare extraction with and without JSON mode.
- Identify weaknesses in poorly designed prompts and improve them.
- Document experimental results, limitations, and responsible AI considerations.

## 2. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Google Gemini API | Cloud LLM provider |
| Ollama | Local LLM execution |
| Qwen 2.5 | Local language models |
| google-genai | Gemini API integration |
| ollama | Ollama Python integration |
| Pydantic | Structured output validation |
| pytest | Automated testing |
| NumPy | Numerical operations |
| Pandas | Data handling |
| tiktoken | Token counting |
| python-dotenv | Environment variable management |

### Models used

| Experiment | Model |
|---|---|
| Gemini experiments | gemini-3.5-flash-lite |
| Default local configuration | qwen2.5:1.5b |
| Improved classification evaluations | qwen2.5:3b |
| Sampling experiments | qwen2.5:0.5b |

**Reproducibility note:** The latest improved classification evaluations used Qwen2.5 3B through a temporary environment variable override. The project's default `.env` configuration remains Qwen2.5 1.5B. Sampling experiments used Qwen2.5 0.5B. Results from different model configurations should not be treated as directly interchangeable.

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
│   ├── sampling_ollama_results.json
│   ├── sampling_diversity_report.json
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
│   ├── sampling_evaluation.py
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

The original golden dataset contains 15 tickets.

#### 4.1 Baseline evaluation

Three baseline prompting strategies were evaluated.

| Prompt Version | Correct | Accuracy |
|---|---:|---:|
| V1 – Basic Prompt | 14/15 | 93.33% |
| V2 – Structured Prompt | 10/15 | 66.67% |
| V3 – Few-Shot Prompt | 14/15 | 93.33% |

#### 4.2 Prompt improvement strategy

Three improved prompts were developed using:

- Clearer instructions.
- Role and task definitions.
- Category definitions.
- Priority definitions.
- Explicit decision-making rules.
- Examples and task-specific distinctions.
- Output format constraints.
- Instructions to avoid unsupported assumptions.

A separate development dataset was created to guide prompt improvements without repeatedly tuning against the golden dataset.

#### 4.3 Development dataset

The development dataset contains 15 synthetic customer support tickets.

| Category | Number of Tickets |
|---|---:|
| Billing | 5 |
| Technical | 5 |
| Account | 5 |
| **Total** | **15** |

#### 4.4 Final development evaluation

All three improved prompts achieved 100% accuracy on the development dataset.

| Improved Prompt | Correct | Incorrect | Accuracy |
|---|---:|---:|---:|
| V1 Improved | 15/15 | 0 | 100% |
| V2 Improved | 15/15 | 0 | 100% |
| V3 Improved | 15/15 | 0 | 100% |

**Development evaluation metrics**

| Metric | V1 Improved | V2 Improved | V3 Improved |
|---|---:|---:|---:|
| Combined Accuracy | 100% | 100% | 100% |
| Category Accuracy | 100% | 100% | 100% |
| Priority Accuracy | 100% | 100% | 100% |

#### 4.5 Improved prompts: Golden-set evaluation

The latest golden-set evaluation produced the following results.

| Prompt Version | Correct | Incorrect | Accuracy |
|---|---:|---:|---:|
| V1 Improved | 15/15 | 0 | 100% |
| V2 Improved | 8/15 | 7 | 53.33% |
| V3 Improved | 9/15 | 6 | 60% |

**Detailed evaluation metrics**

| Metric | V1 Improved | V2 Improved | V3 Improved |
|---|---:|---:|---:|
| Combined Accuracy | 100% | 53.33% | 60% |
| Category Accuracy | 100% | 100% | 86.67% |
| Priority Accuracy | 100% | 53.33% | 73.33% |

#### 4.6 Baseline versus improved comparison

| Prompt Version | Baseline Accuracy | Latest Improved Accuracy | Change |
|---|---:|---:|---:|
| V1 | 93.33% | 100% | +6.67 percentage points |
| V2 | 66.67% | 53.33% | -13.34 percentage points |
| V3 | 93.33% | 60% | -33.33 percentage points |

#### 4.7 Key observations

- V1 Improved achieved the highest golden-set accuracy at 100%.
- V1 Improved achieved 100% accuracy on both golden and development datasets.
- V2 and V3 achieved 100% development accuracy but lower golden-set accuracy.
- V2 maintained 100% category accuracy but had priority classification errors.
- V3 had both category and priority classification errors.
- Priority classification was a major weakness in the earlier prompt versions.
- Explicit category distinctions and priority rules helped address classification errors.

**Final conclusion**

V1 Improved is the best-performing prompt among the three versions in the latest golden-set evaluation.

It achieved 15/15 correct predictions on the golden dataset and 15/15 on the development dataset.

However, the datasets contain only 30 synthetic examples combined. These results do not establish perfect generalization to unseen real-world customer support tickets.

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

**Conclusion:** Both approaches achieved identical accuracy. This small experiment does not establish that step-by-step prompting improves accuracy.

### Experiment 3: Temperature and Top-p Sampling

This experiment investigates how temperature and top-p influence creative text generation.

**Task:** Generate a short creative story about a robot discovering a garden on Mars.

**Model:** `qwen2.5:0.5b`

**Provider:** Ollama

#### 3.1 Temperature experiment

Top-p was kept fixed at 0.95 while temperature was varied.

| Temperature | Runs |
|---|---:|
| 0.0 | 5 |
| 0.7 | 5 |
| 1.2 | 5 |

**Results**

| Temperature | Unique Responses | Unique Response Ratio | Vocabulary Diversity |
|---|---:|---:|---:|
| 0.0 | 2/5 | 40% | 0.1618 |
| 0.7 | 5/5 | 100% | 0.3235 |
| 1.2 | 5/5 | 100% | 0.4441 |

#### 3.2 Top-p experiment

Temperature was kept fixed at 0.7 while top-p was varied.

| Top-p | Runs |
|---|---:|
| 0.3 | 5 |
| 0.95 | 5 |

**Results**

| Top-p | Unique Responses | Unique Response Ratio | Vocabulary Diversity |
|---|---:|---:|---:|
| 0.3 | 5/5 | 100% | 0.2456 |
| 0.95 | 5/5 | 100% | 0.3313 |

#### 3.3 Evaluation metrics

- **Unique responses:** Number of distinct normalized responses.
- **Unique response ratio:** Percentage of generations that are distinct.
- **Average word count:** Average words per generated response.
- **Vocabulary diversity:** Unique words divided by total words.

#### 3.4 Key observations

- Temperature 0.0 produced two distinct responses from five generations.
- Temperature 0.7 and 1.2 each produced five distinct responses.
- Temperature 1.2 achieved the highest vocabulary diversity (0.4441).
- Top-p 0.95 achieved greater vocabulary diversity than top-p 0.3.
- The observations suggest that sampling settings influenced response variation in this experiment.

#### 3.5 Implementation

The project supports two LLM providers.

**Gemini**

- Cloud-based generation.
- Preserves the original Gemini experiments.
- The selected Gemini model did not support the requested temperature and top-p controls in the original experiment.

**Ollama**

- Local model execution.
- Actual temperature and top-p options are passed through the Ollama API.
- Used for the 25-generation sampling experiment.

**Results files**

- `results/sampling_results.json` – Original Gemini experiment.
- `results/sampling_ollama_results.json` – Ollama sampling experiment.
- `results/sampling_diversity_report.json` – Diversity analysis.

**Limitations**

Only five generations were collected per setting. Text diversity metrics do not directly measure creativity, factual accuracy, or overall response quality. Results should not be generalized to other models or prompts.

### Experiment 4: Structured Resume Extraction

Created five sample resume paragraphs and extracted:

- `name`
- `skills`
- `years_experience`

Used Pydantic to validate generated structured output.

Compared extraction with and without JSON mode.

#### Prompt improvements

- Extract only explicitly stated skills and competencies.
- Do not treat job titles as skills.
- Exclude degree names and education subjects.
- Do not infer skills from responsibilities or experience.
- Do not add related technologies that are not explicitly mentioned.
- Avoid duplicate skills.
- Return only the required JSON structure.

#### Recorded results

| Metric | Without JSON Mode | With JSON Mode |
|---|---:|---:|
| Total Resumes | 5 | 5 |
| Valid Outputs | 5 | 5 |
| Invalid Outputs | 0 | 0 |
| Name Accuracy | 100% | 100% |
| Experience Accuracy | 100% | 100% |
| Average Skill Precision | 96.00% | 100.00% |
| Average Skill Recall | 93.33% | 100.00% |

#### Observations

- Both approaches generated five valid outputs.
- Both achieved 100% name and experience accuracy.
- JSON mode achieved 100% average skill precision and recall on this dataset.
- Without JSON mode, some skills were combined or not matched exactly against the expected skill list.
- Clearer extraction constraints improved structured output quality.

Valid JSON does not necessarily mean extracted information is factually correct. Results are based on five sample resumes and do not guarantee performance on unseen resumes.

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

Results are saved in:

`results/prompt_improvement_results.json`

## 5. Installation and Setup

### Prerequisites

- Python 3.x
- Git
- Google Gemini API key for Gemini experiments
- Ollama installed for local model experiments
- Internet connection for Gemini API experiments

### Step 1: Clone the repository

```bash
git clone https://github.com/kalyanasundar66/Week4_Assessment-Task-4-Prompt-Engineering-Toolkit.git
```

Navigate into the project:

```bash
cd Week4_Assessment-Task-4-Prompt-Engineering-Toolkit
```

### Step 2: Create a virtual environment

```bash
python -m venv .venv
```

Activate on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### Step 3: Install dependencies

```bash
python -m pip install -r requirements.txt
```

### Step 4: Configure environment variables

Create a `.env` file in the project root.

Use `.env.example` as a reference.

**For Gemini:**

```env
GEMINI_API_KEY=your_api_key_here
GEMINI_MODEL=gemini-3.5-flash-lite

LLM_PROVIDER=gemini
```

**For Ollama:**

```env
GEMINI_API_KEY=your_api_key_here
GEMINI_MODEL=gemini-3.5-flash-lite

LLM_PROVIDER=ollama
OLLAMA_MODEL=qwen2.5:1.5b
```

The Ollama provider does not require a Gemini API key when selected.

**Security note:** Never upload your actual `.env` file or expose your API key on GitHub.

### Step 5: Install and verify Ollama

Install Ollama from:

https://ollama.com/

Download the default local model:

```powershell
ollama pull qwen2.5:1.5b
```

Check installed models:

```powershell
ollama list
```

Verify the model:

```powershell
ollama run qwen2.5:1.5b
```

For the improved classification evaluations documented in this README, Qwen2.5 3B was used instead:

```powershell
ollama pull qwen2.5:3b
```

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

**Reproduce the latest V1 development evaluation with Qwen2.5 3B**

```powershell
python -c "import os; os.environ['OLLAMA_MODEL']='qwen2.5:3b'; from src.evaluation import evaluate_development; evaluate_development('v1_improved')"
```

**Reproduce the latest V1 golden evaluation with Qwen2.5 3B**

```powershell
python -c "import os; os.environ['OLLAMA_MODEL']='qwen2.5:3b'; from src.evaluation import evaluate_improved_v1; evaluate_improved_v1()"
```

**Reasoning comparison**

```bash
python -m src.reasoning
```

**Sampling experiment**

Ensure `.env` contains:

```env
LLM_PROVIDER=ollama
OLLAMA_MODEL=qwen2.5:0.5b
```

Then run:

```bash
python -m src.sampling
```

This executes 25 generations across the selected temperature and top-p settings.

**Sampling diversity evaluation**

```bash
python -m src.sampling_evaluation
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

Golden-set results:

```powershell
Get-Content results\classification_v1_improved_v4_results.json
```

Development results:

```powershell
Get-Content results\classification_dev_summary.json
```

Sampling results:

```powershell
Get-Content results\sampling_ollama_results.json
```

Sampling diversity report:

```powershell
Get-Content results\sampling_diversity_report.json
```

### Compare baseline and improved golden results

```powershell
python compare_results.py
```

This script reads the six saved classification result files and compares:

- Correct predictions.
- Overall accuracy.
- Category accuracy.
- Priority accuracy.

It does not make additional Gemini API calls.

## 7. Automated Testing

Run the complete test suite:

```bash
python -m pytest -v
```

### Verified test results

| Metric | Result |
|---|---:|
| Tests Collected | 22 |
| Tests Passed | 22 |
| Tests Failed | 0 |

**Execution time:** 14.43 seconds.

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

### Python compilation check

```bash
python -m compileall -q main.py src tests
```

A successful run completes without syntax errors.

## 8. Limitations

- The datasets are small and may not represent real-world situations.
- Classification accuracy may be affected by overfitting to development examples.
- The latest V1 improved prompt achieved 100% on both the golden and development datasets, but this does not guarantee performance on unseen tickets.
- V2 and V3 achieved 100% development accuracy but lower golden-set accuracy.
- Improved prompt results depend on the selected model and configuration.
- Sampling experiments use only five runs per setting.
- Sampling diversity metrics do not directly measure creativity or response quality.
- The Gemini sampling results and Ollama sampling results use different providers and must be interpreted separately.
- Model responses may vary between API calls.
- Structured output validation checks schema and data types, not factual correctness.
- LLMs may generate unsupported or incorrect information.
- API rate limits and service availability can affect experiment execution.
- The reasoning experiment is too small to establish general conclusions about prompting strategies.
- Results from small synthetic datasets do not guarantee production performance.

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
- Monitor classification errors across different ticket types and customer groups.

## 10. Future Improvements

- Increase the size of the golden ticket dataset.
- Evaluate prompts on larger, independent test datasets.
- Add automated experiment comparison charts.
- Measure token usage and API costs for each experiment.
- Add more resume examples and edge cases.
- Test additional LLM models.
- Add confidence and evidence fields to structured extraction.
- Improve automated reporting and experiment reproducibility.
- Add formal automated tests for retry behavior and sampling configuration.
- Repeat sampling experiments with more generations.
- Compare multiple local and cloud models using the same experimental design.
- Evaluate classification consistency across repeated runs.

## 11. Author

**Kalyana Sundar**

GitHub: [@kalyanasundar66](https://github.com/kalyanasundar66)

## 12. Repository

[Week 4 Assessment – Task 4: Prompt Engineering Toolkit](https://github.com/kalyanasundar66/Week4_Assessment-Task-4-Prompt-Engineering-Toolkit)

---

**Project Status:** Prompt engineering experiments implemented and evaluated. Baseline and improved prompts were compared using golden and development datasets. The latest V1 improved classification prompt achieved 100% accuracy on both datasets using Qwen2.5 3B. Reasoning comparison, structured resume extraction, prompt improvement, and sampling experiments were completed. The Ollama sampling experiment applied temperature and top-p settings and evaluated response diversity across 25 generations. All 22 existing automated tests passed.