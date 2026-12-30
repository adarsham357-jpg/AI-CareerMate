import os
import json
import hashlib
import asyncio
from collections import defaultdict
import sys
import re
from duckduckgo_search import DDGS
import traceback
import concurrent.futures

import streamlit as st
import pymupdf
from wiki_helper import search_wikipedia_summary

from dotenv import load_dotenv
from groq import Groq

from job_search import search_all_jobs, filter_fresher_jobs
from vector_db import store_resume

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


# ==========================================
# 1. STREAMLIT CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="PrepPilot AI",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.sidebar.image='https://chatgpt.com/05c299f0-70b4-404b-9ee7-cf798a5df31a'


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(BASE_DIR, ".env"))

api_key = os.getenv("GROQ_API_KEY")
if not api_key:
    st.error("Groq API key not found. Check your .env file.")
    st.stop()

MODEL = "openai/gpt-oss-20b"


@st.cache_resource
def get_groq_client(key: str) -> Groq:
    return Groq(api_key=key)


client = get_groq_client(api_key)


# ==========================================
# 2. SESSION STATE
# ==========================================

defaults = {
    "chat": [],
    "history": [],          # list[list[dict]]
    "active_chat_idx": None,  # None for unsaved new chat, int for index in history
    "uploader_key": 0,
    "messages": [],
    "resume_text": "",
    "resume_skills": [],
    "analyzed_resume": "",
    "resume_hash": "",
    "resume_is_it": False,
    "resume_validation_reason": "",
    "related_jobs": [],
    "job_search_done": False,
    "job_search_error": "",
    "last_job_query": "",
    "vector_chunks": 0,
    "vector_error": "",
    "search_location": "Bengaluru",
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value

if not isinstance(st.session_state.chat, list):
    st.session_state.chat = []
if not isinstance(st.session_state.history, list):
    st.session_state.history = []

st.session_state.messages = st.session_state.chat


def reset_resume_state(keep_hash: str = ""):
    st.session_state.resume_text = ""
    st.session_state.resume_hash = keep_hash
    st.session_state.resume_skills = []
    st.session_state.analyzed_resume = ""
    st.session_state.resume_is_it = False
    st.session_state.resume_validation_reason = ""
    st.session_state.related_jobs = []
    st.session_state.job_search_done = False
    st.session_state.job_search_error = ""
    st.session_state.last_job_query = ""
    st.session_state.vector_chunks = 0
    st.session_state.vector_error = ""


def sync_chat_to_history():
    idx = st.session_state.active_chat_idx
    if idx is not None and 0 <= idx < len(st.session_state.history):
        st.session_state.history[idx] = [dict(m) for m in st.session_state.chat]
    st.session_state.messages = st.session_state.chat


# ==========================================
# 3. SAFE UI STYLING (CSS)
# ==========================================

st.markdown("""
<style>
.stApp {
    background-color: #f4f6fb;
}

.block-container {
    padding-top: 1.5rem;
    padding-bottom: 3rem;
    max-width: 1200px;
}

/* Hero Banner */
.hero-card {
    background: linear-gradient(135deg, #0f172a 0%, #1e40af 60%, #3b82f6 100%);
    padding: 28px 32px;
    border-radius: 18px;
    color: #ffffff;
    box-shadow: 0 10px 28px -12px rgba(30, 64, 175, 0.45);
    margin-bottom: 22px;
}
.hero-badge {
    display: inline-block;
    background: rgba(255, 255, 255, 0.16);
    color: #e0e7ff;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.06em;
    padding: 4px 10px;
    border-radius: 999px;
    margin-bottom: 10px;
    text-transform: uppercase;
}
.hero-card h1 {
    color: #ffffff;
    font-size: 32px;
    font-weight: 800;
    margin: 0 0 6px 0;
}
.hero-card p {
    color: #dbeafe;
    font-size: 15px;
    margin: 0;
    line-height: 1.5;
}

/* Metric Cards */
.metric-card {
    background: #ffffff;
    padding: 18px 20px;
    border-radius: 14px;
    border: 1px solid #e2e8f0;
    box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
    margin-bottom: 16px;
}
.metric-label {
    color: #64748b;
    font-size: 12px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    margin-bottom: 6px;
}
.metric-value {
    font-size: 24px;
    font-weight: 800;
}
.val-ok { color: #059669; }
.val-bad { color: #dc2626; }
.val-neutral { color: #1e3a8a; }
.val-muted { color: #64748b; }

/* Skill Pills */
.skill-wrap {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-top: 10px;
}
.skill-pill {
    background: #eff6ff;
    color: #1d4ed8;
    border: 1px solid #bfdbfe;
    padding: 6px 13px;
    border-radius: 999px;
    font-size: 13px;
    font-weight: 600;
}

/* Job Cards */
.job-card {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-left: 4px solid #2563eb;
    border-radius: 12px;
    padding: 16px 18px;
    margin-bottom: 10px;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
}
.job-card-naukri {
    border-left-color: #10b981;
}
.job-title {
    font-size: 17px;
    font-weight: 700;
    color: #0f172a;
    margin: 0 0 4px 0;
}
.job-company {
    font-size: 14px;
    font-weight: 600;
    color: #334155;
    margin-bottom: 8px;
}
.job-meta {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    font-size: 12.5px;
    color: #475569;
}
.job-chip {
    background: #f1f5f9;
    padding: 3px 9px;
    border-radius: 6px;
}

/* File Uploader */
[data-testid="stFileUploader"] section {
    background: #ffffff;
    border: 2px dashed #93c5fd;
    border-radius: 12px;
}
</style>
""", unsafe_allow_html=True)


# ==========================================
# 4. HELPER FUNCTIONS
# ==========================================

def is_placement_related(question: str) -> bool:
    question = question.lower().strip()
    keywords = [
        "job", "jobs", "career", "placement", "resume", "cv", "interview",
        "hr round", "technical round", "fresher", "internship", "intern",
        "salary", "company", "hiring", "recruitment", "vacancy", "vacancies",
        "apply", "application", "cover letter", "developer", "software engineer",
        "python", "django", "flask", "java", "javascript", "react", "html", "css",
        "sql", "mysql", "database", "programming", "coding", "technical skills",
        "project", "projects", "aptitude", "strength", "weakness", "qualification",
        "experience", "skill", "skills", "skill gap", "roadmap", "notice period",
        "package", "ctc", "offer letter", "job description", "backend", "frontend",
        "full stack", "api", "cloud", "data science", "machine learning",
    ]
    return any(k in question for k in keywords)


def extract_company_and_role(user_prompt: str) -> tuple[str, str]:
    """Extract company name and role from a pasted job card or plain question."""
    if "🏢" in user_prompt:
        role_part = user_prompt.split("🏢")[0].strip()
        after_building = user_prompt.split("🏢")[1]
        company_part = re.split(r"[📍🧭💰🕒🌐]", after_building)[0].strip()
        return company_part, role_part

    cleaned = re.sub(
        r"\b(interview|details?|detiles?|detles?|questions?|previous|last|rounds?|experiences?|for|at|in|give|me|show|i|want|linkedin|naukri)\b",
        "",
        user_prompt,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" ?.,-")
    return cleaned, ""

BLOCKED_URL_PARTS = (
    "login",
    "signin",
    "account.microsoft.com",
    "myaccount.microsoft.com",
    "m365.cloud.microsoft",
    "bing.com/aclick",
    "doubleclick.net",
)

def fetch_interview_experiences(company_name: str, role: str = "") -> str:
    company = (company_name or "").strip()
    role_clean = (role or "").strip()
    if not company:
        return "SEARCH_STATUS: NO_COMPANY"

    queries = [
        f'site:geeksforgeeks.org "{company}" interview experience',
        f'site:ambitionbox.com/interviews "{company}" interview questions',
        f'site:glassdoor.co.in/Interview "{company}" interview',
        f'"{company}" {role_clean} interview questions'.strip(),
    ]

    hits = []
    seen = set()
    first_word = company.lower().split()[0]

    for q in queries:
        rows = _ddgs_search(q, max_results=5)
        for r in rows or []:
            url = (r.get("href") or r.get("link") or "").strip()
            title = (r.get("title") or "").strip()
            body = (r.get("body") or r.get("snippet") or "").strip()
            url_l = url.lower()

            if not url or url in seen:
                continue
            if any(bad in url_l for bad in BLOCKED_URL_PARTS):
                continue
            if first_word not in f"{title} {body} {url}".lower():
                continue

            seen.add(url)
            hits.append(f"- Title: {title}\n  URL: {url}\n  Snippet: {body}")
        if len(hits) >= 6:
            break

    if hits:
        return "SEARCH_STATUS: FOUND_REAL_RESULTS\n" + "\n".join(hits[:6])
    return f"SEARCH_STATUS: NO_PUBLIC_RESULTS_FOR_{company.upper().replace(' ', '_')}"


def extract_resume_text(uploaded_file) -> str:
    with pymupdf.open(stream=uploaded_file.getvalue(), filetype="pdf") as pdf:
        return "\n".join(page.get_text() for page in pdf).strip()


def save_resume_to_vector_db(resume_text: str):
    return store_resume(resume_text)


def clear_resume_from_vector_db():
    return store_resume("")




async def _search_resume_with_mcp_async(query: str) -> str:
    server_path = os.path.join(BASE_DIR, "server.py")
    if not os.path.exists(server_path):
        raise FileNotFoundError(f"MCP server not found: {server_path}")

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"

    server_params = StdioServerParameters(
        command=sys.executable,
        args=[server_path],
        env=env,
    )
    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            result = await session.call_tool("search_resume", arguments={"query": query})
            if getattr(result, "isError", False):
                raise RuntimeError("MCP search_resume tool returned an error.")
            texts = [i.text for i in result.content if hasattr(i, "text") and i.text]
            return "\n\n".join(texts) or "No resume context found."


def search_resume_with_mcp(query: str, timeout_s: float = 45.0) -> str:
    def _runner():
        if sys.platform.startswith("win"):
            loop = asyncio.ProactorEventLoop()
        else:
            loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            return loop.run_until_complete(
                asyncio.wait_for(_search_resume_with_mcp_async(query), timeout=timeout_s)
            )
        finally:
            loop.close()

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(_runner).result(timeout=timeout_s + 5)
    
def get_mcp_error_details(error: Exception) -> str:
    return "".join(traceback.format_exception(type(error), error, error.__traceback__))


def _parse_json_object(raw_text: str | None) -> dict:
    if not raw_text:
        raise ValueError("Empty response from model.")
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if cleaned.lower().startswith("json"):
            cleaned = cleaned[4:].strip()
    return json.loads(cleaned)


@st.cache_data(show_spinner=False)
def validate_resume(resume_text: str):
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": """
You are an IT placement resume validator.
Decide whether the resume is relevant to software development, CS/IT,
programming, web/backend/frontend development, data science, AI/ML,
or related technical developer roles.
Do NOT classify Accountant, Chef, Teacher, Sales, Marketing, or general
admin resumes as IT resumes merely for mentioning Excel or office tools.
avoid to answer about the salary and interview date:"I am sorry i am not able to answer about salary and interview date"
Return valid JSON only: {"is_it_resume": true, "reason": "Short explanation"}
""",
            },
            {"role": "user", "content": resume_text[:12000]},
        ],
        temperature=0,
        max_completion_tokens=1500,
        reasoning_effort="low",
    )
    data = _parse_json_object(response.choices[0].message.content)
    is_it = data.get("is_it_resume")
    if not isinstance(is_it, bool):
        raise ValueError("Invalid resume validation response.")
    return is_it, str(data.get("reason", "Resume validation completed."))


@st.cache_data(show_spinner=False)
def detect_resume_skills(resume_text: str):
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "Analyze the IT resume and identify technical skills explicitly mentioned. "
                    'Return valid JSON only: {"skills": ["Python", "Django", "HTML"]}'
                    'avoid to answer about the salary and Interview date:"I am sorry i am not able to answer about salary and interview date"'
                ),
            },
            {"role": "user", "content": resume_text[:12000]},
        ],
        temperature=0,
        max_completion_tokens=2500,
        reasoning_effort="low",
    )
    data = _parse_json_object(response.choices[0].message.content)
    skills = data.get("skills", [])
    if not isinstance(skills, list):
        raise ValueError("Invalid skills response.")

    cleaned = []
    seen = set()
    for s in skills:
        if isinstance(s, str) and s.strip():
            s = s.strip()
            if s.lower() not in seen:
                cleaned.append(s)
                seen.add(s.lower())
    return cleaned

# ==========================================
# 5. SIDEBAR
# ==========================================

with st.sidebar:
    st.markdown("## 🎓 PrepPilot AI")
    st.caption("Placement Assistant")
    st.divider()

    if st.button("New chat", use_container_width=True):
        if st.session_state.chat:
            snapshot = [dict(m) for m in st.session_state.chat]
            idx = st.session_state.active_chat_idx
            if idx is not None and 0 <= idx < len(st.session_state.history):
                st.session_state.history[idx] = snapshot
            else:
                st.session_state.history.append(snapshot)

        st.session_state.chat = []
        st.session_state.messages = []
        st.session_state.active_chat_idx = None
        st.session_state.uploader_key += 1
        reset_resume_state(keep_hash="")
        try:
            clear_resume_from_vector_db()
        except Exception:
            pass
        st.rerun()

    st.markdown("### Recent Chats")
    delete_target = None
    for i, p_chat in enumerate(st.session_state.history):
        first_msg = p_chat[0]["content"][:25] if p_chat else "Empty chat"
        col_open, col_del = st.columns([5, 1])
        with col_open:
            label = f"chat {i + 1}: {first_msg}"
            if st.session_state.active_chat_idx == i:
                label = f"▶ {label}"
            if st.button(label, key=f"open_{i}", use_container_width=True):
                st.session_state.chat = [dict(m) for m in p_chat]
                st.session_state.messages = st.session_state.chat
                st.session_state.active_chat_idx = i
                st.rerun()
        with col_del:
            if st.button("🗑️", key=f"del_{i}"):
                delete_target = i

    if delete_target is not None:
        st.session_state.history.pop(delete_target)
        if st.session_state.active_chat_idx == delete_target:
            st.session_state.chat = []
            st.session_state.messages = []
            st.session_state.active_chat_idx = None
        elif (
            st.session_state.active_chat_idx is not None
            and st.session_state.active_chat_idx > delete_target
        ):
            st.session_state.active_chat_idx -= 1
        st.rerun()

def build_job_query(skills) -> str:
    s = {x.lower().strip() for x in skills}
    if "python" in s and "django" in s:
        return "Python Developer Django"
    if "python" in s and "flask" in s:
        return "Python Flask Developer"
    if "python" in s:
        return "Python Developer"
    if "java" in s:
        return "Java Developer"
    if "react" in s:
        return "React Developer"
    if "javascript" in s:
        return "JavaScript Developer"
    if "django" in s:
        return "Django Developer"
    if "flask" in s:
        return "Python Flask Developer"
    if "sql" in s or "mysql" in s:
        return "SQL Developer"
    return "Software Developer"

def _ddgs_job_fallback(keyword: str, location: str, max_results: int = 10) -> list[dict]:
    """Free fallback when SearchApi.io returns 429 Too Many Requests."""
    queries = [
        ("LinkedIn", f"site:linkedin.com/jobs {keyword} {location}"),
        ("Naukri", f"site:naukri.com {keyword} {location}"),
        ("LinkedIn", f"linkedin jobs {keyword} {location}"),
        ("Naukri", f"naukri jobs {keyword} {location}"),
    ]
    jobs = []
    seen = set()
    errors = []

    for source_name, q in queries:
        try:
            hits = _ddgs_search(q, max_results=max_results)
        except Exception as e:
            errors.append(f"{source_name}: {e}")
            continue

        for r in hits or []:
            url = (r.get("href") or r.get("link") or "").strip()
            title = (r.get("title") or "").strip()
            body = (r.get("body") or r.get("snippet") or "").strip()
            if not url or not title or url in seen:
                continue
            seen.add(url)
            jobs.append({
                "title": title,
                "company_name": source_name,
                "location": location,
                "source": source_name,
                "description": body,
                "apply_link": url,
                "link": url,
            })

    if not jobs and errors:
        st.warning(f"DuckDuckGo fallback error: {errors[0]}")
    return jobs

def _ddgs_search(query: str, max_results: int = 8) -> list[dict]:
    from ddgs import DDGS

    for backend in ("lite", "html", "auto"):
        try:
            with DDGS() as ddgs:
                results = list(ddgs.text(query, backend=backend, max_results=max_results))
                if results:
                    return results
        except Exception:
            continue
    return []


def fetch_jobs_for_portals(keyword: str, location: str, apply_fresher_filter: bool = False):
    try:
        all_jobs = search_all_jobs(keyword, location) or []
    except Exception as e:
        if "429" in str(e) or "Too Many Requests" in str(e):
            st.warning("SearchApi.io rate limit (429) hit — switching to live DuckDuckGo job search fallback.")
            all_jobs = _ddgs_job_fallback(keyword, location)
        else:
            raise

    naukri_raw = sum(1 for j in all_jobs if "naukri" in str(j.get("source", "")).lower())
    st.caption(f"fetch_jobs_for_portals -> total={len(all_jobs)}, naukri={naukri_raw}")

    if not apply_fresher_filter:
        return all_jobs, all_jobs
    filtered = filter_fresher_jobs(all_jobs)
    return (filtered if filtered else all_jobs), all_jobs

def display_job(job: dict):
    title = job.get("title") or "Job title not available"
    company = job.get("company_name") or "Company not available"
    location = job.get("location") or "Location not available"
    source = str(job.get("source") or "Job website")
    exp = job.get("experience") or {}
    exp_text = exp.get("text") or "Not specified" if isinstance(exp, dict) else str(exp)
    sal = job.get("salary") or {}
    sal_text = (
        sal.get("text") or "Not specified"
        if isinstance(sal, dict)
        else (str(sal) if sal else "Not specified")
    )
    posted = job.get("posted_at") or job.get("date") or "Not specified"
    apply_link = job.get("apply_link") or job.get("link")
    extra_cls = "job-card-naukri" if "naukri" in source.lower() else ""

    st.markdown(f"""
    <div class="job-card {extra_cls}">
        <div class="job-title">{title}</div>
        <div class="job-company">🏢 {company}</div>
        <div class="job-meta">
            <span class="job-chip">📍 {location}</span>
            <span class="job-chip">🧭 {exp_text}</span>
            <span class="job-chip">💰 {sal_text}</span>
            <span class="job-chip">🕒 {posted}</span>
            <span class="job-chip">🌐 {source}</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    if apply_link:
        st.link_button("Apply Now ↗", apply_link)
    else:
        st.caption("Application link not available.")

# ==========================================
# 6. HERO HEADER + LIVE METRIC PLACEHOLDER
# ==========================================

st.markdown("""
<div class="hero-card">
<div class="hero-badge">AI Placement Studio</div>
<h1>Welcome back! 👋</h1>
<p>Upload your technical resume to verify IT fit, extract skills with Groq, discover fresher roles across LinkedIn &amp; Naukri, and prep with your AI Career Assistant.</p>
</div>
""", unsafe_allow_html=True)

metrics_placeholder = st.empty()


def render_metrics():
    if st.session_state.resume_is_it:
        status_label, status_cls = "Verified ✓", "val-ok"
    elif st.session_state.resume_text:
        status_label, status_cls = "Rejected ✕", "val-bad"
    else:
        status_label, status_cls = "Not Uploaded", "val-muted"

    with metrics_placeholder.container():
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.markdown(f"""
            <div class="metric-card">
            <div class="metric-label">📄 Resume Status</div>
            <div class="metric-value {status_cls}">{status_label}</div>
            </div>""", unsafe_allow_html=True)
        with c2:
            st.markdown(f"""
            <div class="metric-card">
            <div class="metric-label">🎯 Skills Detected</div>
            <div class="metric-value val-neutral">{len(st.session_state.resume_skills)}</div>
            </div>""", unsafe_allow_html=True)
        with c3:
            st.markdown(f"""
            <div class="metric-card">
            <div class="metric-label">💼 Job Results</div>
            <div class="metric-value val-neutral">{len(st.session_state.related_jobs)}</div>
            </div>""", unsafe_allow_html=True)
        with c4:
            st.markdown(f"""
            <div class="metric-card">
            <div class="metric-label">🧠 Vector Chunks</div>
            <div class="metric-value val-neutral">{st.session_state.vector_chunks}</div>
            </div>""", unsafe_allow_html=True)


# ==========================================
# 7. TABBED WORKSPACE
# ==========================================

tab_resume, tab_jobs, tab_chat = st.tabs([
    "📄 Resume & Skills",
    "💼 Job Matches",
    "💬 AI Career Assistant",
])

# ---------- TAB 1: RESUME & SKILLS ----------
with tab_resume:
    st.markdown("### Upload Your Resume")
    uploaded_file = st.file_uploader(
        "Upload a PDF resume (max 200MB)",
        type=["pdf"],
        key=f"resume_uploader_{st.session_state.uploader_key}",
    )

    if uploaded_file:
        try:
            file_bytes = uploaded_file.getvalue()
            current_hash = hashlib.md5(file_bytes).hexdigest()

            if current_hash != st.session_state.resume_hash:
                reset_resume_state(keep_hash=current_hash)
                resume_text = extract_resume_text(uploaded_file)
                st.session_state.resume_text = resume_text

                if not resume_text:
                    st.warning("No text found. This may be a scanned PDF.")
                    try:
                        clear_resume_from_vector_db()
                    except Exception as e:
                        st.session_state.vector_error = str(e)
                else:
                    with st.spinner("Groq is validating your resume..."):
                        try:
                            is_it, reason = validate_resume(resume_text)
                            st.session_state.resume_is_it = is_it
                            st.session_state.resume_validation_reason = reason
                        except Exception as e:
                            st.session_state.resume_is_it = False
                            st.session_state.resume_validation_reason = f"Validation failed: {e}"

                    if st.session_state.resume_is_it:
                        try:
                            st.session_state.vector_chunks = save_resume_to_vector_db(resume_text)
                        except Exception as e:
                            st.session_state.vector_error = str(e)
                    else:
                        try:
                            clear_resume_from_vector_db()
                        except Exception as e:
                            st.session_state.vector_error = str(e)

            if st.session_state.resume_text:
                if st.session_state.resume_is_it:
                    st.success("✅ IT / Software resume verified!")
                    st.info(st.session_state.resume_validation_reason)
                    if st.session_state.vector_error:
                        st.error("ChromaDB error: " + st.session_state.vector_error)
                    else:
                        st.caption(f"Stored in ChromaDB: {st.session_state.vector_chunks} chunks.")
                else:
                    st.error("❌ This resume is not related to IT or software development placements.")
                    st.warning("Please upload a technical resume to unlock skills detection and job search.")
                    st.caption(st.session_state.resume_validation_reason)

                with st.expander("View Extracted Resume Text"):
                    st.write(st.session_state.resume_text)
        except Exception as e:
            st.error(f"Resume processing error: {e}")
    else:
        if st.session_state.resume_hash:
            reset_resume_state(keep_hash="")
            try:
                clear_resume_from_vector_db()
            except Exception as e:
                st.session_state.vector_error = str(e)

    # Skills Detection
    st.divider()
    st.markdown("### 🎯 Skills Detection")
    if st.session_state.resume_text and st.session_state.resume_is_it:
        if st.button("✨ Detect My Skills", type="primary"):
            with st.spinner("Groq is analyzing your skills..."):
                try:
                    skills = detect_resume_skills(st.session_state.resume_text)
                    st.session_state.resume_skills = skills
                    st.session_state.analyzed_resume = st.session_state.resume_text
                    st.session_state.related_jobs = []
                    st.session_state.job_search_done = False
                    st.session_state.job_search_error = ""
                    if not skills:
                        st.warning("No technical skills were detected.")
                except Exception as e:
                    st.error(f"Skill detection error: {e}")

        if st.session_state.resume_skills:
            pills_html = "".join(
                f'<span class="skill-pill">{s}</span>' for s in st.session_state.resume_skills
            )
            st.markdown(f'<div class="skill-wrap">{pills_html}</div>', unsafe_allow_html=True)
    elif st.session_state.resume_text and not st.session_state.resume_is_it:
        st.info("Skills detection is disabled for this unrelated resume.")
    else:
        st.caption("Upload an IT resume above to detect skills.")

# ---------- TAB 2: JOB MATCHES ----------
def score_and_filter_by_resume(jobs, resume_skills, min_match=1):
    if not resume_skills:
        return jobs

    skills_lower = [s.lower().strip() for s in resume_skills if s.strip()]
    scored = []

    for job in jobs:
        text = " ".join([
            str(job.get("title", "")),
            str(job.get("company_name", "")),
            str(job.get("description", "")),
            str(job.get("snippet", "")),
        ]).lower()

        matched = [s for s in skills_lower if s in text]
        job["match_score"] = len(matched)
        job["matched_skills"] = matched

        if len(matched) >= min_match:
            scored.append(job)

    scored.sort(key=lambda j: j.get("match_score", 0), reverse=True)
    return scored


def detect_portal(job: dict) -> str:
    src = str(job.get("source") or "").lower()
    link = str(job.get("apply_link") or job.get("link") or "").lower()

    if "linkedin" in src or "linkedin.com" in link:
        return "LinkedIn"
    if "naukri" in src or "naukri.com" in link:
        return "Naukri"
    if "indeed" in src or "indeed.com" in link:
        return "Indeed"
    if "glassdoor" in src or "glassdoor." in link:
        return "Glassdoor"
    if "ziprecruiter" in src or "ziprecruiter.com" in link:
        return "ZipRecruiter"
    return "Other"

def _render_job_section(title: str, job_list: list) -> None:
    if not job_list:
        return
    st.markdown(f"#### {title} ({len(job_list)})")
    for job in job_list:
        display_job(job)


with tab_jobs:
    st.markdown("### 💼 All Job Posts (LinkedIn, Naukri, Indeed, Glassdoor & More)")
    if st.session_state.resume_is_it and st.session_state.resume_skills:
        col_loc, col_filter, col_btn = st.columns([2.5, 1.5, 1.2])
        with col_loc:
            location = st.text_input(
                "📍 Search Location",
                key="search_location",
                label_visibility="collapsed",
            )
        with col_filter:
            fresher_only = st.checkbox("Fresher filter only", value=False)
        with col_btn:
            run_search = st.button("🔍 Refresh Jobs", type="primary", use_container_width=True)

        keyword = build_job_query(st.session_state.resume_skills)

        if run_search:
            if not location.strip():
                st.warning("Please enter a location.")
            else:
                try:
                    with st.spinner(
                        f"Fetching jobs across LinkedIn, Naukri, Indeed, Glassdoor & more for '{keyword}' in {location.strip()}..."
                    ):
                        jobs_to_show, raw_jobs = fetch_jobs_for_portals(
                            keyword,
                            location.strip(),
                            apply_fresher_filter=fresher_only,
                        )
                        st.session_state.related_jobs = jobs_to_show
                        st.session_state.last_job_query = (
                            f"{keyword} • {location.strip()} "
                            f"(showing {len(jobs_to_show)} of {len(raw_jobs)} total)"
                        )
                        st.session_state.job_search_done = True
                        st.session_state.job_search_error = ""
                except Exception as e:
                    st.session_state.related_jobs = []
                    st.session_state.job_search_done = True
                    st.session_state.job_search_error = str(e)

        if st.session_state.last_job_query:
            st.caption(f"Query: {st.session_state.last_job_query}")

        if st.session_state.job_search_error:
            st.error("Job search failed: " + st.session_state.job_search_error)

        if st.session_state.job_search_done:
            # --- CHANGED START: fallback when strict resume scoring drops everything ---
            base_jobs = st.session_state.related_jobs or []
            matched_jobs = score_and_filter_by_resume(
                base_jobs,
                st.session_state.resume_skills,
                min_match=1,
            )

            fallback_notice = ""
            if matched_jobs:
                jobs = matched_jobs
            elif base_jobs:
                jobs = base_jobs
                fallback_notice = (
                    "No strict resume-skill matches; showing fetched jobs for this query."
                )
            else:
                jobs = []
            # --- CHANGED END ---

            active_portals = sorted({detect_portal(j) for j in jobs})
            portal_options = ["All"] + active_portals

            if st.session_state.get("portal_filter", "All") not in portal_options:
                st.session_state["portal_filter"] = "All"

            selected_portal = st.selectbox(
                "Filter by Portal",
                portal_options,
                key="portal_filter",
            )

            if selected_portal != "All":
                jobs = [j for j in jobs if detect_portal(j) == selected_portal]

            buckets = {
                "LinkedIn": [],
                "Naukri": [],
                "Indeed": [],
                "Glassdoor": [],
                "ZipRecruiter": [],
                "Other": [],
            }
            for j in jobs:
                buckets[detect_portal(j)].append(j)

            badge_map = [
                ("LinkedIn", "🔵 LinkedIn"),
                ("Naukri", "🟢 Naukri"),
                ("Indeed", "🟠 Indeed"),
                ("Glassdoor", "🟩 Glassdoor"),
                ("ZipRecruiter", "🟣 ZipRecruiter"),
                ("Other", "🌐 Other"),
            ]
            summary_parts = [
                f"{label}: **{len(buckets[key])}**"
                for key, label in badge_map
                if buckets[key]
            ]
            if jobs:
                label_prefix = (
                    "Showing **{}** fetched jobs (fallback)"
                    if fallback_notice
                    else "Showing **{}** active resume-matching jobs"
                )
                summary_text = label_prefix.format(len(jobs))
                if summary_parts:
                    summary_text += " — " + " | ".join(summary_parts)
                st.success(summary_text)
                if fallback_notice:
                    st.info(fallback_notice)
            else:
                st.info("No active resume-matching jobs found for this filter.")

            grouped_others = defaultdict(list)
            for j in buckets["Other"]:
                portal_name = str(j.get("source") or "Web / Company Site").strip()
                grouped_others[portal_name].append(j)

            if selected_portal == "All":
                non_empty_main = [
                    (label, buckets[key])
                    for key, label in badge_map
                    if key != "Other" and buckets[key]
                ]

                if len(non_empty_main) >= 2:
                    col_l, col_r = st.columns(2)
                    with col_l:
                        _render_job_section(*non_empty_main[0])
                    with col_r:
                        _render_job_section(*non_empty_main[1])
                    extra_sections = non_empty_main[2:]
                else:
                    extra_sections = non_empty_main

                for label, job_list in extra_sections:
                    st.divider()
                    _render_job_section(label, job_list)

                for portal_name, portal_jobs in sorted(grouped_others.items()):
                    st.divider()
                    _render_job_section(f"🌐 {portal_name}", portal_jobs)

            elif selected_portal == "Other":
                for portal_name, portal_jobs in sorted(grouped_others.items()):
                    st.divider()
                    _render_job_section(f"🌐 {portal_name}", portal_jobs)

            else:
                label = dict(badge_map).get(selected_portal, selected_portal)
                _render_job_section(label, buckets[selected_portal])
    else:
        st.info("First upload an IT resume and click **Detect My Skills** in the Resume & Skills tab.")

        
# ---------- TAB 3: AI CAREER ASSISTANT ----------
SALARY_OR_DATE_TRIGGERS = (
    "salary",
    "ctc",
    "package",
    "lpa",
    "compensation",
    "pay scale",
    "interview date",
    "exam date",
    "when is the interview",
)

with tab_chat:
    st.markdown("### 💬 AI Career Assistant")

    # --- ADDED START: Wikipedia skill lookup ---
    with st.expander("📘 Quick Tech Skill Lookup (Wikipedia)", expanded=False):
        topic = st.text_input("Explain a tech skill:", key="wiki_topic")
        if topic:
            info = search_wikipedia_summary(f"{topic} software")
            if info.get("extract"):
                st.markdown(f"**{info.get('title')}** — {info.get('extract')}")
            else:
                st.info("No Wikipedia summary found for that term.")
    # --- ADDED END ---

    chat_history = st.session_state.setdefault("chat", [])
    for message in chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    prompt = st.chat_input("Ask about jobs, resumes, skills or interviews...")
    if prompt:
        cleaned_prompt = prompt.strip()
        chat_history.append({"role": "user", "content": cleaned_prompt})
        sync_chat_to_history()

        with st.chat_message("user"):
            st.markdown(cleaned_prompt)

        if _is_salary_or_date_query(cleaned_prompt):
            answer = "I am sorry i am not able to answer about the salary and interview date"
            with st.chat_message("assistant"):
                st.markdown(answer)
            chat_history.append({"role": "assistant", "content": answer})
            sync_chat_to_history()
        elif not is_placement_related(cleaned_prompt):
            answer = (
                "I am AI CareerMate, your placement assistant. I can help only with "
                "placement, career, resume, job search, technical skills, and "
                "interview-related questions."
            )
            with st.chat_message("assistant"):
                st.markdown(answer)
            chat_history.append({"role": "assistant", "content": answer})
            sync_chat_to_history()
        else:
            resume_skills = st.session_state.get("resume_skills") or []
            resume_context = ", ".join(resume_skills) or "No resume skills detected yet."

            resume_triggers = (
                "resume", "cv", "my project", "my projects",
                "my skill", "my skills", "vector",
            )
            needs_mcp = any(k in cleaned_prompt.lower() for k in resume_triggers)

            mcp_resume_context = "Not requested for this prompt."
            if (
                needs_mcp
                and st.session_state.get("resume_text")
                and st.session_state.get("resume_is_it")
            ):
                try:
                    with st.spinner("MCP is searching your resume..."):
                        mcp_resume_context = search_resume_with_mcp(
                            cleaned_prompt,
                            timeout_s=45.0,
                        )
                except Exception as e:
                    st.warning("MCP search failed. Continuing with available resume info.")
                    with st.expander("MCP error details"):
                        st.code(get_mcp_error_details(e))
                    try:
                        mcp_resume_context = search_resume_context(cleaned_prompt)
                    except Exception:
                        pass

            related_jobs = st.session_state.get("related_jobs") or []
            job_lines = [
                f"Title: {j.get('title')}, Company: {j.get('company_name')}, "
                f"Location: {j.get('location')}, Source: {j.get('source')}, "
                f"Link: {j.get('apply_link') or j.get('link')}"
                for j in related_jobs[:20]
                if j.get("title")
            ]
            job_context = "\n".join(job_lines) if job_lines else "No job search results loaded yet."

            interview_context = "No live interview search run."
            interview_triggers = (
                "interview", "question", "experience", "round",
                "previous", "last", "detail", "detile", "detiles", "detles",
            )
            is_interview_query = any(k in cleaned_prompt.lower() for k in interview_triggers)
            max_tokens = 1600 if is_interview_query else 900

            if is_interview_query:
                company, role = extract_company_and_role(cleaned_prompt)
                if not company and related_jobs:
                    company = related_jobs[0].get("company_name", "")
                    role = related_jobs[0].get("title", "")

                with st.spinner(f"Searching past interview questions for {company or 'this role'}..."):
                    interview_context = fetch_interview_experiences(company, role)
            system_prompt = f"""
You are AI CareerMate, a placement-focused AI assistant.
Answer ONLY questions related to job searching, resumes, career roadmaps,
technical skills, programming concepts in a job context,
technical/HR, internships, and eligibility.
Never answer about salary or interview dates; if asked, respond only with:
"I am sorry i am not able to answer about the salary and interview date"

RESUME SKILLS: {resume_context}
RESUME INFO (MCP/ChromaDB): {mcp_resume_context}
RELATED JOBS: {job_context}

LIVE WEB SEARCH — PAST INTERVIEW EXPERIENCES & QUESTIONS:
{interview_context}

INSTRUCTIONS FOR INTERVIEW QUESTIONS:
- Always answer for ANY company named in the prompt or job card.
- Check SEARCH_STATUS in LIVE WEB SEARCH first:
  - If SEARCH_STATUS: FOUND_REAL_RESULTS, state clearly at the top that public interview records were found for that company, and summarize ONLY what is supported by the snippets plus exact URLs from LIVE WEB SEARCH.
  - If SEARCH_STATUS is not FOUND_REAL_RESULTS, state clearly that no public company-specific records were returned, and do NOT invent URLs or claim verified rounds for that company.
- Format the response with these 5 sections:
  1. Expected interview rounds (table: Round | What happens)
  2. Important technical topics (table: Subject | Topics to prepare)
  3. Frequently practised coding / role questions (numbered list tailored to the exact role)
  4. Project explanation (KEEP exact stacks: AI CareerMate = Python, Streamlit, Groq, ChromaDB/MCP; Fake Job Recruitment Detection = ML, TF-IDF, XGBoost. Do NOT rewrite these as Java/Spring Boot unless the resume text explicitly says so.)
  5. Sources & prep resources (list ONLY clean URLs from LIVE WEB SEARCH; never include login/account pages or write "No public URLs found" right after listing valid URLs.)

Never invent job vacancies, salary details, company info, or URLs.
"""
            messages = [{"role": "system", "content": system_prompt}]
            messages.extend(chat_history[-10:])

            with st.chat_message("assistant"):
                try:
                    stream = client.chat.completions.create(
                        model=MODEL,
                        messages=messages,
                        temperature=0.3,
                        max_completion_tokens=max_tokens,
                        stream=True,
                    )

                    def generate_response():
                        for chunk in stream:
                            choices = getattr(chunk, "choices", None) or []
                            if not choices:
                                continue
                            delta = getattr(choices[0], "delta", None)
                            content = getattr(delta, "content", None)
                            if content:
                                yield content

                    answer = st.write_stream(generate_response())
                    if answer and answer.strip():
                        chat_history.append({"role": "assistant", "content": answer})
                        sync_chat_to_history()
                    else:
                        st.warning("No response text was returned by the model.")
                except Exception as e:
                    st.error(f"Groq error: {e}")

render_metrics()

