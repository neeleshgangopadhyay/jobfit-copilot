"""Skills, years of experience and degree level, pulled out of free text.

Why a hand-written vocabulary instead of a model: it is transparent ("you match
python, sql; you miss docker" is something you can read and argue with), it
needs no training data, and it powers the skill-gap radar later (Day 6).

How matching works: text is lower-cased, hyphens and slashes become spaces,
then split into tokens. Each alias is normalised the same way and looked up as
a 1-, 2- or 3-token phrase. One pass over the text, so it stays fast on 16,000
long documents (one regex per skill would scan each text ~250 times).

The dataset covers many professions (sales, HR, finance, IT), so the list is
broad, not only ML. Ambiguous one-letter names (C, R) and words with everyday
meanings (go, spring, net) are left out to avoid false matches.
"""
from __future__ import annotations

import re

# canonical name -> aliases (the canonical name itself is always an alias)
SKILLS: dict[str, list[str]] = {
    # programming languages
    "python": [], "java": [], "javascript": ["js", "ecmascript"], "typescript": [],
    "c++": ["cpp"], "c#": ["csharp"], "golang": [], "rust": [], "kotlin": [], "swift": [],
    "scala": [], "php": [], "ruby": [], "matlab": [], "sql": ["t sql", "pl sql", "plsql"],
    "bash": ["shell scripting"], "html": ["html5"], "css": ["css3"], "vba": [], "sas": [],
    "r programming": ["rstudio"],
    # data / ML / AI
    "machine learning": ["ml"], "deep learning": [], "nlp": ["natural language processing"],
    "computer vision": ["opencv"], "statistics": ["statistical analysis", "statistical modeling"],
    "data analysis": ["data analytics", "analytics"], "data science": [],
    "data visualization": ["visualization", "data visualisation"],
    "pandas": [], "numpy": [], "scikit-learn": ["sklearn", "scikit learn"],
    "tensorflow": [], "pytorch": ["torch"], "keras": [], "xgboost": [], "lightgbm": [],
    "transformers": ["hugging face", "huggingface", "bert"], "llm": ["large language models", "llms", "gpt"],
    "generative ai": ["genai", "gen ai"], "rag": ["retrieval augmented generation"],
    "langchain": [], "mlops": [], "mlflow": [], "spark": ["pyspark", "apache spark"],
    "hadoop": [], "airflow": [], "kafka": [], "etl": [], "data warehousing": ["data warehouse"],
    "big data": [], "tableau": [], "power bi": ["powerbi"], "excel": ["ms excel", "microsoft excel", "spreadsheets"],
    "a/b testing": ["ab testing", "experimentation"], "time series": ["forecasting"],
    "reinforcement learning": [], "recommender systems": ["recommendation systems"],
    # databases
    "mysql": [], "postgresql": ["postgres"], "mongodb": ["mongo"], "oracle": [], "redis": [],
    "nosql": [], "sqlite": [], "elasticsearch": [], "snowflake": [], "bigquery": [],
    # web / backend
    "react": ["reactjs", "react.js"], "angular": ["angularjs"], "vue": ["vue.js", "vuejs"],
    "node.js": ["nodejs", "node"], "django": [], "flask": [], "fastapi": [], "spring boot": [],
    "rest api": ["restful", "rest apis", "api development"], "graphql": [],
    "microservices": [], "asp.net": ["dotnet"], "jquery": [], "streamlit": [],
    # cloud / devops
    "aws": ["amazon web services", "ec2", "s3", "lambda"], "azure": ["microsoft azure"],
    "gcp": ["google cloud", "google cloud platform"], "docker": [], "kubernetes": ["k8s"],
    "linux": ["unix"], "git": ["github", "gitlab"], "ci/cd": ["ci cd", "continuous integration"],
    "jenkins": [], "terraform": [], "ansible": [], "devops": [], "networking": ["tcp ip"],
    "cybersecurity": ["information security", "cyber security"], "testing": ["qa", "quality assurance", "unit testing", "selenium"],
    # business / office
    "project management": ["pmp"], "agile": ["scrum", "kanban"], "jira": [],
    "communication": ["communication skills"], "leadership": ["team leadership"],
    "customer service": ["customer support", "client service"], "sales": ["selling"],
    "marketing": ["digital marketing"], "seo": ["search engine optimization"],
    "social media": [], "crm": ["salesforce", "hubspot"], "negotiation": [],
    "lead generation": [], "business development": [], "account management": [],
    "retail": [], "accounting": ["bookkeeping"], "auditing": ["audit"], "taxation": ["tax"],
    "financial reporting": ["financial statements"], "financial analysis": ["financial modeling", "financial modelling"],
    "budgeting": ["forecasting budgets"], "payroll": [], "gst": [], "tally": [], "sap": [],
    "quickbooks": [], "recruitment": ["recruiting", "talent acquisition"], "hr": ["human resources"],
    "operations": ["operations management"], "supply chain": ["logistics", "procurement"],
    "inventory management": ["inventory"], "microsoft office": ["ms office", "ms word", "powerpoint"],
    "research": [], "writing": ["technical writing", "content writing"],
    "teaching": ["tutoring"], "healthcare": ["patient care"], "autocad": [], "solidworks": [],
}


def _norm(text: str) -> str:
    return text.lower().replace("-", " ").replace("/", " ")


_TOKEN = re.compile(r"[a-z0-9][a-z0-9+#.]*")


def tokens(text: str) -> list[str]:
    # strip a sentence-ending dot ("python." -> "python") but keep "node.js"
    return [t.rstrip(".") for t in _TOKEN.findall(_norm(text))]


def _build_index() -> dict[tuple[str, ...], str]:
    index: dict[tuple[str, ...], str] = {}
    for canon, aliases in SKILLS.items():
        for alias in [canon, *aliases]:
            key = tuple(tokens(alias))
            if key:
                index[key] = canon
    return index


_INDEX = _build_index()
_MAX_N = max(len(k) for k in _INDEX)


def extract_skills(text: str) -> set[str]:
    toks = tokens(text)
    found: set[str] = set()
    for i in range(len(toks)):
        for n in range(1, _MAX_N + 1):
            canon = _INDEX.get(tuple(toks[i:i + n]))
            if canon:
                found.add(canon)
    return found


# ------------------------------------------------------- years of experience
# "(?<!\d)" so "2023 years" is not read as 23; the look-ahead skips ages ("24 years old")
_YEARS = re.compile(r"(?<!\d)(\d{1,2})\s*(?:\+|plus)?\s*(?:years?|yrs?)\b(?!\s*(?:old|of age))", re.I)
_YEAR = re.compile(r"\b(19[89]\d|20[0-4]\d)\b")
_PRESENT = re.compile(r"\b(present|current|till date|to date|now)\b", re.I)


def years_required(jd: str) -> float:
    """Smallest plausible 'N years' in a job description; 0 when none.
    Smallest because JDs often say '2+ years required, 5 years preferred'."""
    vals = [int(m) for m in _YEARS.findall(jd) if 0 < int(m) <= 30]
    return float(min(vals)) if vals else 0.0


def years_have(resume: str, this_year: int = 2026) -> float:
    """Rough career length: an explicit 'N years of experience' if present,
    otherwise the span between the earliest and latest year mentioned
    ('present' counts as this year). Crude, but the model only needs an order
    of magnitude: 0, 2 or 10 years."""
    explicit = [int(m) for m in _YEARS.findall(resume) if 0 < int(m) <= 40]
    years = [int(y) for y in _YEAR.findall(resume)]
    if _PRESENT.search(resume):
        years.append(this_year)
    span = (max(years) - min(years)) if len(years) >= 2 else 0
    return float(min(max(explicit + [span]), 40))


# --------------------------------------------------------------- education
_DEGREES = [
    # dots are required in "m.e." / "b.e." / "m.s." / "b.s.": without them "be." and
    # "me." in ordinary sentences would count as degrees
    (3, re.compile(r"\b(ph\.?\s?d|doctorate)\b", re.I)),
    (2, re.compile(r"\b(master'?s?|m\.?\s?tech|m\.?\s?sc|mba|m\.s\.|m\.e\.|mca|post\s?graduate)\b", re.I)),
    (1, re.compile(r"\b(bachelor'?s?|b\.?\s?tech|b\.?\s?sc|b\.e\.|b\.s\.|bca|bba|b\.?com|undergraduate|graduate degree)\b", re.I)),
]


def degree_levels(text: str) -> list[int]:
    return [lvl for lvl, rx in _DEGREES if rx.search(text)]


def degree_have(resume: str) -> int:
    """Highest degree on the resume: 0 none, 1 bachelor, 2 master, 3 PhD."""
    return max(degree_levels(resume), default=0)


def degree_required(jd: str) -> int:
    """Lowest degree a JD mentions ('Bachelor's required, Master's preferred' -> 1)."""
    return min(degree_levels(jd), default=0)