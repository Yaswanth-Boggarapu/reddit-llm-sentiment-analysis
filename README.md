# Reddit LLM Sentiment Analysis

MSc dissertation, Statistical Data Science, University College Dublin (2026).

Sentiment analysis of public opinion on large language models using Reddit data. The dataset was collected with a scraper written for this project, not downloaded: 6,605 posts from 8 LLM-related subreddits after cleaning and deduplication, with a multi-label column recording which LLMs each post mentions.

## Method

1. Collection: posts pulled from Reddit's JSON endpoints, then cleaned, deduplicated and filtered.
2. Silver labelling: VADER compound scores thresholded to positive, neutral and negative labels for the full dataset.
3. Modelling: DistilBERT fine-tuned on the silver labels.
4. Human evaluation: 500 posts hand-labelled with a second annotator as a held-out gold set. RoBERTa trained on human labels scored best at 57% accuracy and 0.560 macro F1, 10 points above VADER at 47%.

The gap between silver-label agreement and gold-set accuracy is a central finding: a model trained on lexicon labels largely learns the lexicon, so headline sentiment shares need bias correction before they can be trusted.

![Dataset overview](figures/eda_fig1_overview.png)

## Repository contents

Recovered and scrubbed dissertation code included in this repository:

- `src/reddit_scraper.py`: final collection scraper. Output path is an argument, user agent is configurable by the `REDDIT_USER_AGENT` environment variable.
- `src/eda_analysis.py`: exploratory analysis producing five EDA figures from the cleaned dataset.
- `analysis/system_analysis.qmd`: executable Quarto document for the modelling system, covering preprocessing, VADER silver labelling, DistilBERT fine-tuning, evaluation on the held-out silver-label test split, and research question analysis.
- `figures/`: five EDA figures, aggregated counts only, no post text or usernames.
- `docs/dataset_description.md`: schema and collection notes.
- `requirements.txt`: Python packages imported by the included code. Versions were not recorded in the original project, so they are unpinned.
- `.gitignore`: keeps raw data, model weights and generated outputs out of git.

Not included: raw post text and usernames, the hand-labelled gold set, gold evaluation and RoBERTa training code, dissertation draft, and earlier superseded scraper attempts. The intermediate cleaning step that turns raw scraper output into the final dataset with the multi-label `llm` column was not recovered, so the pipeline is documented and largely runnable, but not end-to-end reproducible from this repository alone.

## Running

```bash
pip install -r requirements.txt
python src/reddit_scraper.py --output data/llm_reddit_dataset.csv
python src/eda_analysis.py --input data/reddit_llm_final.csv --output-dir figures
quarto render analysis/system_analysis.qmd
```

The EDA script and the Quarto document expect a cleaned `reddit_llm_final.csv` in `data/`, with the schema in `docs/dataset_description.md`. Rendering the Quarto document also needs Quarto and a LaTeX installation, downloads the `distilbert-base-uncased` base model, and writes splits, predictions, errors and model checkpoints to `data/`, `outputs/` and `models/`, all gitignored.

Raw post text and usernames are not published. The scraper can rebuild a comparable dataset, subject to Reddit's current access rules and rate limits. Note the 1,000 post per subreddit API cap, which limits temporal analysis.

## Limitations

- Reddit users are not the general public, and LLM subreddits skew enthusiast.
- VADER silver labels carry lexicon bias into any model trained on them.
- Neutral sentiment is the hardest class and leaks into positive.
- Sentiment toward a model mentioned in a post is not always sentiment toward that model, especially in multi-LLM comparison posts.
