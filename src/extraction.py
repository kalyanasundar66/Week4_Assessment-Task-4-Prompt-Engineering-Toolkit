
import json
from pathlib import Path

from src.llm_client import generate_response
from src.schemas import ResumeExtraction

DATA_FILE = Path("data/resume_paragraphs.json")
RESULTS_FILE = Path("results/extraction_results.json")


def load_resumes():
    with open(DATA_FILE, "r", encoding="utf-8") as file:
        return json.load(file)



def build_prompt(resume_text):
    return f"""
You are a precise resume information extraction assistant.

TASK:
Extract the candidate's name, explicitly stated skills,
and total years of professional experience.

REQUIRED JSON FIELDS:
- name: Candidate's full name.
- skills: List of explicitly stated technical and professional skills.
- years_experience: Total years of professional experience as a number.

STRICT SKILL EXTRACTION RULES:
1. Extract a skill only when the resume explicitly identifies it
   as a skill, competency, technical skill, or professional skill.
2. Do not classify a job title or job role as a skill.
3. Do not extract degree names, education subjects, or qualifications
   as skills.
4. Do not infer skills from job titles, responsibilities, or experience.
5. Do not add related technologies or skills based on your knowledge.
6. Do not duplicate skills.
7. Preserve the meaning of explicitly stated skills.
8. If no skills are explicitly stated, return an empty list.

OTHER RULES:
- Extract only information supported by the resume.
- Do not invent or assume missing information.
- Use null if years of experience is not stated.
- Return years_experience as a number, not a string.
- Return only one valid JSON object.
- Do not include Markdown fences or explanations.

EXPECTED OUTPUT FORMAT:
{{
    "name": "Candidate Name",
    "skills": ["Skill 1", "Skill 2"],
    "years_experience": 3
}}

RESUME:
{resume_text}

JSON:
"""

def parse_json_response(response):
    """Parse JSON, including JSON wrapped in Markdown fences."""
    cleaned = response.strip()

    if cleaned.startswith("```"):
        cleaned = cleaned.replace("```json", "", 1)
        cleaned = cleaned.replace("```", "").strip()

    return json.loads(cleaned)


def extract_resume(resume, json_mode):
    prompt = build_prompt(resume["paragraph"])

    response = generate_response(
        prompt=prompt,
        temperature=0.0,
        json_mode=json_mode
    )

    try:
        data = parse_json_response(response)
        validated = ResumeExtraction.model_validate(data)

        return {
            "resume_id": resume["id"],
            "json_mode": json_mode,
            "valid": True,
            "extracted_data": validated.model_dump(),
            "raw_response": response,
            "error": None
        }

    except Exception as error:
        return {
            "resume_id": resume["id"],
            "json_mode": json_mode,
            "valid": False,
            "extracted_data": None,
            "raw_response": response,
            "error": str(error)
        }


def run_extraction_experiment():
    resumes = load_resumes()

    results = []

    for resume in resumes:
        print(f"\nProcessing {resume['id']}")

        for json_mode in [False, True]:
            print(f"JSON mode: {json_mode}")

            result = extract_resume(resume, json_mode)
            results.append(result)

            print(f"Valid: {result['valid']}")

            if not result["valid"]:
                print(f"Error: {result['error']}")

    without_json = [
        item for item in results
        if item["json_mode"] is False
    ]

    with_json = [
        item for item in results
        if item["json_mode"] is True
    ]

    report = {
        "total_resumes": len(resumes),
        "total_extraction_attempts": len(results),
        "without_json_mode": {
            "valid": sum(item["valid"] for item in without_json),
            "invalid": sum(not item["valid"] for item in without_json),
            "results": without_json
        },
        "with_json_mode": {
            "valid": sum(item["valid"] for item in with_json),
            "invalid": sum(not item["valid"] for item in with_json),
            "results": with_json
        }
    }

    RESULTS_FILE.parent.mkdir(exist_ok=True)

    with open(RESULTS_FILE, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, ensure_ascii=False)

    print("\nEXTRACTION COMPARISON")
    print(
        "Without JSON mode: "
        f"{report['without_json_mode']['valid']}/5 valid, "
        f"{report['without_json_mode']['invalid']} invalid"
    )
    print(
        "With JSON mode: "
        f"{report['with_json_mode']['valid']}/5 valid, "
        f"{report['with_json_mode']['invalid']} invalid"
    )
    print(f"Results saved to: {RESULTS_FILE}")


if __name__ == "__main__":
    run_extraction_experiment()
