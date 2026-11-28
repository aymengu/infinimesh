#!/usr/bin/env python3
"""CI gate `repo-ref`: a PR that changes code must say which existing repo files it read and changed.

Reads the PR body section "## Code read and changed", extracts repo-relative paths and verifies that every path exists
on the base branch or is added/changed by the PR, and that at least one listed path already exists on the base branch
(you must have read existing code, not only added new files). PRs that only touch docs/CI/meta files are exempt.
"""
import json, os, re, sys, urllib.request

TOKEN = os.environ.get("GITHUB_TOKEN", "")
EXEMPT = re.compile(r"^(\.github/|docs/|scripts/|LICENSE|AGENTS\.md|CLAUDE\.md|README\.md|\.gitattributes|\.gitignore)")

def api(url):
    h = {"Accept": "application/vnd.github+json"}
    if TOKEN:
        h["Authorization"] = "Bearer " + TOKEN
    return json.load(urllib.request.urlopen(urllib.request.Request(url, headers=h)))

def main():
    ev = json.load(open(os.environ["GITHUB_EVENT_PATH"]))
    pr = ev.get("pull_request")
    if not pr:
        print("not a PR, skipping"); return 0
    repo = os.environ["GITHUB_REPOSITORY"]
    files, page = [], 1
    while True:
        chunk = api(f"https://api.github.com/repos/{repo}/pulls/{pr['number']}/files?per_page=100&page={page}")
        files += [f["filename"] for f in chunk]
        if len(chunk) < 100: break
        page += 1
    if all(EXEMPT.match(f) for f in files):
        print("docs/CI/meta-only PR: repo reference not required"); return 0
    body = pr.get("body") or ""
    labels = {l["name"] for l in pr.get("labels", [])}
    if ("no-behaviour-change" in labels and re.match(r"^(fmt|clippy):", pr.get("title", "")) and "NO BEHAVIOUR CHANGE" in body):
        print("fmt/clippy PR with label no-behaviour-change: reference not required.\nReviewer: confirm the diff is formatting/lint only."); return 0
    m = re.search(r"##\s*Code read and changed\s*(.*?)(?=\n##\s|\Z)", body, re.S | re.I)
    section = m.group(1) if m else ""
    refs = sorted(set(r.rstrip(".,;:)") for r in re.findall(r"(?:(?:src|scripts|blender|docs|tests|\.github)/[\w.\-+/]+|Cargo\.toml|README\.md)", section)))
    if not refs:
        print("FAIL: the PR body needs a '## Code read and changed' section listing the real repo files you read and changed\n"
              "(e.g. `src/cull.wgsl`). Never describe code from memory."); return 1
    tree = api(f"https://api.github.com/repos/{repo}/git/trees/{pr['base']['ref']}?recursive=1")
    base = {t["path"] for t in tree["tree"]}
    ok = base | set(files)
    bad = [r for r in refs if r not in ok and not any(p.startswith(r.rstrip("/") + "/") for p in ok)]
    for r in refs:
        print(("MISSING " if r in bad else "ok      ") + r)
    if bad:
        print("FAIL: these paths are neither on the base branch nor part of this PR."); return 1
    if not any(r in base or any(p.startswith(r.rstrip("/") + "/") for p in base) for r in refs):
        print("FAIL: list at least one file that already exists on the base branch (the code you read before changing it)."); return 1
    return 0

sys.exit(main())
