import os
import requests
from dotenv import load_dotenv
from langchain_core.tools import tool

load_dotenv()


@tool
def search_jobs(
    what: str,
    where: str,
    country: str = "in",
    max_days_old: int = 30,
    page: int = 1,
) -> dict:
    """Search real job postings on Adzuna.

    Args:
        what: job title or keywords, e.g. "data analyst".
        where: city or region, e.g. "bangalore".
        country: two-letter country code, e.g. "in" for India, "us" for USA.
        max_days_old: only return postings newer than this many days.
        page: result page number, starting at 1 (50 postings per page).

    Returns a dict with "total_count" and "jobs", or an "error" message.
    """
    url = f"https://api.adzuna.com/v1/api/jobs/{country}/search/{page}"
    params = {
        "app_id": os.getenv("ADZUNA_APP_ID"),
        "app_key": os.getenv("ADZUNA_APP_KEY"),
        "what": what,
        "where": where,
        "max_days_old": max_days_old,
        "results_per_page": 50,
        "content-type": "application/json",
    }

    try:
        response = requests.get(url, params=params, timeout=15)
        response.raise_for_status()
    except requests.exceptions.Timeout:
        return {"error": "timeout", "total_count": 0, "jobs": []}
    except requests.exceptions.HTTPError as e:
        # Do not print str(e): it contains the URL with your API key.
        return {
            "error": f"http_{e.response.status_code}",
            "total_count": 0,
            "jobs": [],
        }
    except requests.exceptions.RequestException:
        return {"error": "network_error", "total_count": 0, "jobs": []}

    data = response.json()
    jobs = []
    for r in data.get("results", []):
        jobs.append(
            {
                "id": r.get("id"),
                "title": r.get("title"),
                "company": (r.get("company") or {}).get("display_name"),
                "location": (r.get("location") or {}).get("display_name"),
                "salary_min": r.get("salary_min"),
                "salary_max": r.get("salary_max"),
                "salary_is_predicted": r.get("salary_is_predicted"),
                "created": r.get("created"),
                "description": r.get("description"),
                "url": r.get("redirect_url"),
            }
        )
    return {"total_count": data.get("count", 0), "jobs": jobs}


if __name__ == "__main__":
    out = search_jobs.invoke({"what": "data analyst", "where": "bangalore"})
    print("error:", out.get("error"))
    print("total_count:", out["total_count"])
    print("jobs returned:", len(out["jobs"]))
    for job in out["jobs"][:3]:
        print(job["title"], "|", job["company"], "|", job["salary_min"], job["salary_max"])