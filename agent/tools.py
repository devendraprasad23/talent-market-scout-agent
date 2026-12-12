import os
import time

import requests
from dotenv import load_dotenv
from langchain_core.tools import tool

load_dotenv()

RETRYABLE_STATUS = {429, 500, 502, 503, 504}


def _get_with_retry(url: str, params: dict, attempts: int = 4):
    """GET with retries. Returns (json_data, error_code). Never raises."""
    last_error = "unknown"
    for attempt in range(attempts):
        try:
            response = requests.get(url, params=params, timeout=15)
            if response.status_code in RETRYABLE_STATUS:
                last_error = f"http_{response.status_code}"
            else:
                response.raise_for_status()
                return response.json(), None
        except requests.exceptions.Timeout:
            last_error = "timeout"
        except requests.exceptions.HTTPError as exc:
            # Only the status code is reported: the URL contains the API key.
            return None, f"http_{exc.response.status_code}"
        except requests.exceptions.RequestException:
            last_error = "network_error"
        except ValueError:
            return None, "bad_json"
        if attempt < attempts - 1:
            time.sleep(2 ** (attempt + 1))  # waits 2s, 4s, 8s
    return None, last_error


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
        country: two-letter country code, e.g. "in" for India, "us" for USA, "gb" for UK.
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

    data, error = _get_with_retry(url, params)
    if error:
        return {"error": error, "total_count": 0, "jobs": []}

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