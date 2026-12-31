"""Collect Reddit posts about LLMs from public JSON endpoints.

Recovered final dissertation scraper, scrubbed for publication:
user agent is configurable and the output path is an argument.
Raw output contains post text and author names. Do not publish it.
"""

import argparse
import os
from pathlib import Path

import requests
import pandas as pd
import time
import random
import re
import json
from datetime import datetime

HEADERS = {
    "User-Agent": os.environ.get(
        "REDDIT_USER_AGENT",
        "reddit-llm-sentiment-analysis/1.0 (academic research)",
    ),
    "Accept": "application/json",
    "Accept-Language": "en-US,en;q=0.9",
}

SUBREDDITS = [
    "ChatGPT", "ClaudeAI", "Gemini", "LocalLLaMA",
    "artificial", "OpenAI", "MachineLearning",
    "singularity", "ArtificialIntelligence", "GPT4"
]

SORT_TYPES = ["top", "hot", "new"]
TIME_FILTERS = ["year", "month"]

def clean_text(text):
    if not text:
        return ""
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"\[.*?\]\(.*?\)", "", text)
    text = re.sub(r"&amp;", "&", text)
    text = re.sub(r"&lt;", "<", text)
    text = re.sub(r"&gt;", ">", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def fetch_posts(subreddit, sort="top", time_filter="year", after=None):
    url = f"https://old.reddit.com/r/{subreddit}/{sort}.json?limit=100&t={time_filter}"
    if after:
        url += f"&after={after}"
    try:
        r = requests.get(url, headers=HEADERS, timeout=15)
        if r.status_code == 200:
            return r.json()
        elif r.status_code == 429:
            print("  Rate limited, sleeping 30s...")
            time.sleep(30)
            return None
        else:
            print(f"  HTTP {r.status_code} for r/{subreddit}/{sort}")
            return None
    except Exception as e:
        print(f"  Error: {e}")
        return None

def fetch_comments(subreddit, post_id):
    url = f"https://old.reddit.com/r/{subreddit}/comments/{post_id}.json?limit=100&sort=top"
    try:
        r = requests.get(url, headers=HEADERS, timeout=15)
        if r.status_code == 200:
            data = r.json()
            comments = []
            if len(data) > 1:
                extract_comments(data[1]["data"]["children"], comments, subreddit, post_id)
            return comments
        return []
    except:
        return []

def extract_comments(children, results, subreddit, post_id, depth=0):
    if depth > 3:
        return
    for child in children:
        if child.get("kind") != "t1":
            continue
        d = child.get("data", {})
        body = clean_text(d.get("body", ""))
        if body and body not in ["[deleted]", "[removed]"] and len(body) > 20:
            results.append({
                "text": body,
                "subreddit": f"r/{subreddit}",
                "username": d.get("author", ""),
                "upvotes": d.get("score", 0),
                "num_comments": None,
                "created_at": datetime.fromtimestamp(d.get("created_utc", 0)).isoformat(),
                "url": f"https://reddit.com{d.get('permalink', '')}",
                "type": "comment",
                "depth": depth,
                "controversiality": d.get("controversiality", 0)
            })
        replies = d.get("replies", {})
        if isinstance(replies, dict):
            reply_children = replies.get("data", {}).get("children", [])
            if reply_children:
                extract_comments(reply_children, results, subreddit, post_id, depth + 1)

all_records = []
seen_ids = set()

parser = argparse.ArgumentParser(description="Scrape Reddit posts about LLMs.")
parser.add_argument("--output", default="data/llm_reddit_dataset.csv",
                    help="CSV path for raw collected records (default: %(default)s)")
args = parser.parse_args()
output_path = Path(args.output)
output_path.parent.mkdir(parents=True, exist_ok=True)

for subreddit in SUBREDDITS:
    print(f"\nScraping r/{subreddit}...")
    sub_count = 0

    for sort in SORT_TYPES:
        for time_filter in TIME_FILTERS:
            after = None
            for page in range(5):  # up to 5 pages = 500 posts per sort/time combo
                data = fetch_posts(subreddit, sort, time_filter, after)
                if not data:
                    break

                posts = data.get("data", {}).get("children", [])
                if not posts:
                    break

                for post in posts:
                    p = post.get("data", {})
                    post_id = p.get("id", "")
                    if post_id in seen_ids:
                        continue
                    seen_ids.add(post_id)

                    title = clean_text(p.get("title", ""))
                    body = clean_text(p.get("selftext", ""))
                    score = p.get("score", 0)
                    num_comments = p.get("num_comments", 0)
                    created = datetime.fromtimestamp(p.get("created_utc", 0)).isoformat()
                    url = f"https://reddit.com{p.get('permalink', '')}"

                    if title and len(title) > 10:
                        all_records.append({
                            "text": title,
                            "subreddit": f"r/{subreddit}",
                            "username": p.get("author", ""),
                            "upvotes": score,
                            "num_comments": num_comments,
                            "created_at": created,
                            "url": url,
                            "type": "post_title",
                            "depth": None,
                            "controversiality": None
                        })
                        sub_count += 1

                    if body and len(body) > 20 and body not in ["[deleted]", "[removed]"]:
                        all_records.append({
                            "text": body[:2000],
                            "subreddit": f"r/{subreddit}",
                            "username": p.get("author", ""),
                            "upvotes": score,
                            "num_comments": num_comments,
                            "created_at": created,
                            "url": url,
                            "type": "post_body",
                            "depth": None,
                            "controversiality": None
                        })
                        sub_count += 1

                    # Fetch comments for posts with decent engagement
                    if score > 20 and num_comments > 5:
                        comments = fetch_comments(subreddit, post_id)
                        all_records.extend(comments)
                        sub_count += len(comments)
                        time.sleep(random.uniform(1.5, 2.5))

                after = data.get("data", {}).get("after")
                if not after:
                    break

                time.sleep(random.uniform(2, 3))

            time.sleep(random.uniform(1, 2))

    print(f"  r/{subreddit}: {sub_count} records collected")
    time.sleep(random.uniform(3, 5))

# Save
df = pd.DataFrame(all_records)
df = df.drop_duplicates(subset=["text"])
df = df[df["text"].str.len() >= 20]
df = df[~df["username"].isin(["AutoModerator", "[deleted]", ""])]
df = df.reset_index(drop=True)

print(f"\nTotal clean records: {len(df)}")
print(df["subreddit"].value_counts())
print(df["type"].value_counts())

df.to_csv(output_path, index=False)
print(f"\nSaved as {output_path}")
