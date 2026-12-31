"""Read-only GitHub access with a personal access token."""
import json
import urllib.parse
import urllib.request

API = "https://api.github.com"
TIMEOUT_SECONDS = 20


def api_get(token: str, path: str, params: dict | None = None,
            timeout: float = TIMEOUT_SECONDS):
    url = API + path + ("?" + urllib.parse.urlencode(params) if params else "")
    req = urllib.request.Request(url, headers={
        "Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28", "User-Agent": "jarvis-assistant"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def whoami(token: str, timeout: float = TIMEOUT_SECONDS) -> str:
    return api_get(token, "/user", timeout=timeout)["login"]


def my_repos(token: str, limit: int = 10) -> str:
    repos = api_get(token, "/user/repos", {"sort": "pushed", "per_page": limit, "affiliation": "owner,collaborator"})
    if not repos:
        return "You have no repositories, Sir."
    lines = [f"- {r['full_name']}{' (private)' if r['private'] else ''}: {(r.get('description') or 'no description')[:70]}"
             for r in repos]
    return "Your most recently updated repositories, Sir:\n" + "\n".join(lines)


def open_pull_requests(token: str, limit: int = 10) -> str:
    data = api_get(token, "/search/issues", {"q": "is:pr is:open author:@me archived:false", "per_page": limit,
                                            "sort": "updated"})
    items = data.get("items", [])
    if not items:
        return "You have no open pull requests, Sir."
    lines = [f"- {i['repository_url'].split('/repos/')[-1]}#{i['number']}: {i['title']}" for i in items]
    return f"You have {data.get('total_count', len(items))} open pull request(s), Sir:\n" + "\n".join(lines)


def repo_issues(token: str, repo: str, limit: int = 10) -> str:
    items = [i for i in api_get(token, f"/repos/{repo}/issues", {"state": "open", "per_page": limit})
             if "pull_request" not in i]
    if not items:
        return f"No open issues in {repo}, Sir."
    return f"Open issues in {repo}, Sir:\n" + "\n".join(f"- #{i['number']}: {i['title']}" for i in items)


def summary(token: str) -> str:
    return (f"GitHub: {whoami(token)}\n{my_repos(token)}\n"
            f"{open_pull_requests(token)}")
