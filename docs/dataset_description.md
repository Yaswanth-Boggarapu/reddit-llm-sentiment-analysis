# Dataset Description

### Overview

The dataset used in this study was custom-collected from Reddit, a large-scale online discussion platform, using Reddit's public API. It comprises **6,700 collected posts, 6,605 after cleaning and deduplication** spanning eight subreddits relevant to Large Language Models (LLMs) and artificial intelligence discourse, collected between **August 2025 and May 2026**.

### Data Collection

Data was collected programmatically using a custom Python scraper built on Reddit's public JSON API, requiring no authentication credentials. Posts were retrieved from the following subreddits: r/ChatGPT, r/ClaudeAI, r/Gemini, r/LocalLLaMA, r/OpenAI, r/artificial, r/MachineLearning, and r/singularity. These communities were selected to capture a broad yet focused spectrum of public opinion on LLMs, ranging from model-specific communities (r/ChatGPT, r/ClaudeAI, r/Gemini) to general AI discourse forums (r/artificial, r/MachineLearning).

### Dataset Structure

The final cleaned dataset contains **15 features** per record:

| Feature | Description |
|---|---|
| `subreddit` | The subreddit the post belongs to |
| `post_id` | Unique Reddit post identifier |
| `title` | Title of the post |
| `selftext` | Body text of the post (where available) |
| `score` | Net upvotes received by the post |
| `upvote_ratio` | Ratio of upvotes to total votes |
| `num_comments` | Number of comments on the post |
| `author` | Reddit username of the post author |
| `created_utc` | UTC timestamp of post creation |
| `created_date` | Human-readable date of post creation |
| `url` | Full URL of the post |
| `permalink` | Reddit permalink |
| `is_self` | Boolean indicating if it is a text post |
| `flair` | Post category tag assigned by the author |
| `llm` | Multi-label list of LLMs mentioned in the post, added during cleaning |

### Distribution

Counts below are as collected, before cleaning and deduplication to the final 6,605 posts.

| Subreddit | Posts |
|---|---|
| r/ChatGPT | 999 |
| r/ClaudeAI | 996 |
| r/OpenAI | 993 |
| r/artificial | 976 |
| r/MachineLearning | 936 |
| r/Gemini | 900 |
| r/LocalLLaMA | 500 |
| r/singularity | 400 |
| **Total** | **6,700** |

### Key Statistics

- **Average post score:** 82.99 upvotes
- **Average comments per post:** 25.48
- **Posts with body text:** 5,622 (83.9%)
- **Posts without body text (title only):** 1,078 (16.1%)
- **Missing flair values:** 14 (0.2%)

### Suitability for Sentiment Analysis

Reddit posts offer rich, naturally occurring opinionated text, making them well-suited for sentiment analysis. The platform's upvote/downvote mechanism and community-specific flairs provide additional metadata that can be leveraged to validate or contextualise sentiment findings. The diversity of subreddits ensures the dataset captures a range of perspectives, from highly technical users (r/MachineLearning, r/LocalLLaMA) to general public users (r/ChatGPT, r/artificial), enabling nuanced analysis of public opinion on LLMs across different user communities.

### Publication note

Raw post text and author usernames are not published in this repository.
The schema above describes the locally held dataset. The collection code
in `src/reddit_scraper.py` can rebuild a comparable dataset, subject to
Reddit's current access rules and rate limits.
