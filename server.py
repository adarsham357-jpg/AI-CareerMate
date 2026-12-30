import os
from pathlib import Path

from dotenv import load_dotenv
from groq import Groq
from mcp.server.mcpserver import MCPServer

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

mcp = MCPServer("AI Career")

MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b").strip() or "openai/gpt-oss-20b"

PLACEMENT_KEYWORDS = (
    "job", "jobs", "career", "placement", "resume", "cv", "interview",
    "hr round", "technical round", "fresher", "internship", "intern",
    "salary", "company", "hiring", "recruitment", "vacancy", "vacancies",
    "apply", "application", "cover letter", "developer", "software engineer",
    "python", "django", "flask", "java", "javascript", "react", "html", "css",
    "sql", "mysql", "database", "programming", "coding", "technical skills",
    "project", "projects", "aptitude", "strength", "weakness", "qualification",
    "experience", "skill", "skills", "skill gap", "roadmap", "notice period",
    "package", "ctc", "offer letter", "job description", "backend", "frontend",
    "full stack", "api", "cloud", "data science", "machine learning", "microservices",
)


def _is_placement_only(text: str) -> bool:
    lowered = text.lower().strip()
    return any(k in lowered for k in PLACEMENT_KEYWORDS)


def _get_groq_client() -> Groq | None:
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        return None
    return Groq(api_key=api_key)


@mcp.tool()
def career_advice(skill: str) -> str:
    """Answer placement, resume, job, skill, and interview prompts using Groq."""
    prompt = (skill or "").strip()
    if not prompt:
        return "Please provide a placement, resume, skill, or interview question."

    if not _is_placement_only(prompt):
        return (
            "I can only answer placement-related questions (resumes, jobs, internships, "
            "technical skills, coding prep."
        )

    client = _get_groq_client()
    if client is None:
        return (
            f"GROQ_API_KEY is not set in {BASE_DIR / '.env'} or the environment. "
            f"Fallback for '{prompt}': review core fundamentals, build 2-3 role-aligned "
            f"projects, and practice interview questions."
        )

    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are AI CareerMate, strictly a placement and career assistant. "
                        "Answer ONLY questions about jobs, internships, resumes, ATS/skill gaps, "
                        "technical skills for interviews, roadmaps, CTC/salary, and interview prep. "
                        "If a prompt is outside placements/careers, refuse in one short sentence."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0.2,
            max_completion_tokens=900,
            reasoning_effort="low",
        )
        choices = getattr(response, "choices", None) or []
        content = choices[0].message.content if choices else ""
        return (content or "").strip() or "No response returned from Groq."
    except Exception as e:
        return f"Groq tool error for '{prompt}': {e}"


@mcp.tool()
def search_resume(query: str) -> str:
    """Search uploaded resume information using ChromaDB."""
    from vector_db import search_resume_context

    return search_resume_context(query)




if __name__ == "__main__":
    mcp.run(transport="stdio")