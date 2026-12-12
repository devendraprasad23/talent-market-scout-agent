from lesson4_adzuna_tool import search_jobs

out = search_jobs.invoke({"what": "data analyst", "where": "bangalore"})
jobs = out["jobs"]

with_salary = [j for j in jobs if j["salary_min"] or j["salary_max"]]
predicted = [j for j in with_salary if str(j["salary_is_predicted"]) == "1"]

print("postings:", len(jobs))
print("with any salary:", len(with_salary))
print("of those, estimated by Adzuna:", len(predicted))
print("employer-stated:", len(with_salary) - len(predicted))