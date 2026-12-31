"""
EDA Analysis Script
Sentiment Analysis of Public Opinion on LLMs using Reddit Data
STAT40710 Dissertation, Yaswanth Boggarapu
"""

import argparse
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from collections import Counter
import ast
import warnings
warnings.filterwarnings('ignore')

parser = argparse.ArgumentParser(description='EDA figures for the Reddit LLM dataset.')
parser.add_argument('--input', default='data/reddit_llm_final.csv',
                    help='Cleaned dataset CSV with llm column (default: %(default)s)')
parser.add_argument('--output-dir', default='figures',
                    help='Directory for generated figures (default: %(default)s)')
args = parser.parse_args()
OUTPUT_DIR = Path(args.output_dir)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Load dataset ───────────────────────────────────────────────
df = pd.read_csv(args.input)
df['llm'] = df['llm'].apply(ast.literal_eval)
df['created_date'] = pd.to_datetime(df['created_date'])
df['selftext'] = df['selftext'].fillna('')
df['text'] = df.apply(lambda r: r['title'] + ' ' + r['selftext'] if r['selftext'] else r['title'], axis=1)
df['text_length'] = df['text'].str.len()
df['title_length'] = df['title'].str.len()
df['has_body'] = df['selftext'].str.len() > 0
df['num_llms'] = df['llm'].apply(len)
df['primary_llm'] = df['llm'].apply(lambda x: x[0])
df['month'] = df['created_date'].dt.to_period('M')

# Color palette
COLORS = ['#2196F3','#4CAF50','#FF9800','#E91E63','#9C27B0','#00BCD4','#FF5722','#607D8B','#795548','#FFEB3B']

print("Dataset loaded successfully!")
print(f"Shape: {df.shape}")

# ══════════════════════════════════════════════════
# FIGURE 1: Dataset Overview
# ══════════════════════════════════════════════════
fig, axes = plt.subplots(2, 3, figsize=(18, 11))
fig.suptitle('Figure 1: Dataset Overview', fontsize=16, fontweight='bold', y=0.98)

# 1A: Subreddit distribution
ax = axes[0, 0]
sub_counts = df['subreddit'].value_counts()
bars = ax.barh(sub_counts.index, sub_counts.values, color=COLORS[:len(sub_counts)])
ax.set_title('Posts by Subreddit', fontweight='bold')
ax.set_xlabel('Number of Posts')
for bar, val in zip(bars, sub_counts.values):
    ax.text(bar.get_width() + 10, bar.get_y() + bar.get_height()/2, str(val), va='center', fontsize=9)
ax.set_xlim(0, max(sub_counts.values) * 1.15)

# 1B: LLM mention frequency
ax = axes[0, 1]
all_llms = [llm for sublist in df['llm'] for llm in sublist]
llm_counts = Counter(all_llms)
llm_df = pd.DataFrame(llm_counts.items(), columns=['LLM','Count']).sort_values('Count', ascending=False)
llm_df = llm_df[llm_df['Count'] > 3]
bars = ax.barh(llm_df['LLM'], llm_df['Count'], color=COLORS[:len(llm_df)])
ax.set_title('LLM Mention Frequency', fontweight='bold')
ax.set_xlabel('Mentions')
for bar, val in zip(bars, llm_df['Count']):
    ax.text(bar.get_width() + 5, bar.get_y() + bar.get_height()/2, str(val), va='center', fontsize=9)
ax.set_xlim(0, max(llm_df['Count']) * 1.15)

# 1C: Posts over time
ax = axes[0, 2]
monthly = df.groupby('month').size()
ax.plot(monthly.index.astype(str), monthly.values, marker='o', color='#2196F3', linewidth=2, markersize=5)
ax.fill_between(range(len(monthly)), monthly.values, alpha=0.2, color='#2196F3')
ax.set_title('Posts Over Time (Monthly)', fontweight='bold')
ax.set_xlabel('Month')
ax.set_ylabel('Number of Posts')
ax.tick_params(axis='x', rotation=45)
ax.set_xticks(range(len(monthly)))
ax.set_xticklabels(monthly.index.astype(str), rotation=45, fontsize=8)

# 1D: Score distribution (log scale)
ax = axes[1, 0]
scores = df['score'][df['score'] > 0]
ax.hist(np.log1p(scores), bins=50, color='#4CAF50', edgecolor='white', alpha=0.8)
ax.set_title('Score Distribution (log scale)', fontweight='bold')
ax.set_xlabel('log(Score + 1)')
ax.set_ylabel('Frequency')
ax.axvline(np.log1p(scores.median()), color='red', linestyle='--', label=f'Median: {scores.median():.0f}')
ax.legend()

# 1E: Posts with body vs title only
ax = axes[1, 1]
body_counts = df['has_body'].value_counts()
labels = ['Title + Body', 'Title Only']
colors = ['#2196F3', '#FF9800']
ax.pie(body_counts.values, labels=labels, colors=colors,
       autopct='%1.1f%%', startangle=90, textprops={'fontsize': 10})
ax.set_title('Post Content Type', fontweight='bold')

# 1F: Multi-LLM posts
ax = axes[1, 2]
multi_counts = df['num_llms'].value_counts().sort_index()
multi_counts = multi_counts[multi_counts.index <= 6]
bars = ax.bar(multi_counts.index.astype(str), multi_counts.values, color=COLORS[:len(multi_counts)])
ax.set_title('Number of LLMs Mentioned per Post', fontweight='bold')
ax.set_xlabel('Number of LLMs')
ax.set_ylabel('Number of Posts')
for bar, val in zip(bars, multi_counts.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 10,
            str(val), ha='center', fontsize=9)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'eda_fig1_overview.png', dpi=150, bbox_inches='tight')
plt.close()
print("Figure 1 saved!")

# ══════════════════════════════════════════════════
# FIGURE 2: Engagement Analysis
# ══════════════════════════════════════════════════
fig, axes = plt.subplots(2, 3, figsize=(18, 11))
fig.suptitle('Figure 2: Engagement Analysis', fontsize=16, fontweight='bold', y=0.98)

# 2A: Score by subreddit (boxplot)
ax = axes[0, 0]
sub_order = df.groupby('subreddit')['score'].median().sort_values(ascending=False).index
score_data = [df[df['subreddit']==s]['score'].clip(upper=500).values for s in sub_order]
bp = ax.boxplot(score_data, labels=sub_order, patch_artist=True)
for patch, color in zip(bp['boxes'], COLORS):
    patch.set_facecolor(color)
    patch.set_alpha(0.7)
ax.set_title('Score Distribution by Subreddit', fontweight='bold')
ax.set_ylabel('Score (capped at 500)')
ax.tick_params(axis='x', rotation=45)

# 2B: Comments by subreddit
ax = axes[0, 1]
comment_means = df.groupby('subreddit')['num_comments'].mean().sort_values(ascending=False)
bars = ax.bar(comment_means.index, comment_means.values, color=COLORS[:len(comment_means)])
ax.set_title('Average Comments by Subreddit', fontweight='bold')
ax.set_ylabel('Average Comments')
ax.tick_params(axis='x', rotation=45)
for bar, val in zip(bars, comment_means.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
            f'{val:.1f}', ha='center', fontsize=9)

# 2C: Upvote ratio distribution
ax = axes[0, 2]
ax.hist(df['upvote_ratio'], bins=40, color='#9C27B0', edgecolor='white', alpha=0.8)
ax.set_title('Upvote Ratio Distribution', fontweight='bold')
ax.set_xlabel('Upvote Ratio')
ax.set_ylabel('Frequency')
ax.axvline(df['upvote_ratio'].mean(), color='red', linestyle='--',
           label=f'Mean: {df["upvote_ratio"].mean():.2f}')
ax.legend()

# 2D: Score vs Comments scatter
ax = axes[1, 0]
sample = df[df['score'] > 0].sample(min(1000, len(df)), random_state=42)
ax.scatter(np.log1p(sample['score']), np.log1p(sample['num_comments']),
           alpha=0.4, c=COLORS[0], s=20)
ax.set_title('Score vs Comments (log scale)', fontweight='bold')
ax.set_xlabel('log(Score + 1)')
ax.set_ylabel('log(Comments + 1)')
corr = np.corrcoef(np.log1p(sample['score']), np.log1p(sample['num_comments']))[0,1]
ax.text(0.05, 0.95, f'r = {corr:.2f}', transform=ax.transAxes, fontsize=10,
        verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

# 2E: Average score by LLM
ax = axes[1, 1]
llm_score = {}
for _, row in df.iterrows():
    for llm in row['llm']:
        if llm not in llm_score:
            llm_score[llm] = []
        llm_score[llm].append(row['score'])
llm_avg_score = {k: np.mean(v) for k, v in llm_score.items() if len(v) > 10}
llm_score_df = pd.DataFrame(llm_avg_score.items(), columns=['LLM','Avg Score']).sort_values('Avg Score', ascending=False)
bars = ax.barh(llm_score_df['LLM'], llm_score_df['Avg Score'], color=COLORS[:len(llm_score_df)])
ax.set_title('Average Score by LLM', fontweight='bold')
ax.set_xlabel('Average Score')

# 2F: Text length distribution
ax = axes[1, 2]
ax.hist(df['text_length'].clip(upper=3000), bins=50, color='#FF5722', edgecolor='white', alpha=0.8)
ax.set_title('Text Length Distribution', fontweight='bold')
ax.set_xlabel('Text Length (chars)')
ax.set_ylabel('Frequency')
ax.axvline(df['text_length'].median(), color='red', linestyle='--',
           label=f'Median: {df["text_length"].median():.0f}')
ax.legend()

plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'eda_fig2_engagement.png', dpi=150, bbox_inches='tight')
plt.close()
print("Figure 2 saved!")

# ══════════════════════════════════════════════════
# FIGURE 3: LLM Analysis
# ══════════════════════════════════════════════════
fig, axes = plt.subplots(2, 3, figsize=(18, 11))
fig.suptitle('Figure 3: LLM-Level Analysis', fontsize=16, fontweight='bold', y=0.98)

# 3A: Primary LLM distribution
ax = axes[0, 0]
primary_counts = df['primary_llm'].value_counts().head(10)
ax.pie(primary_counts.values, labels=primary_counts.index,
       colors=COLORS[:len(primary_counts)],
       autopct='%1.1f%%', startangle=90, textprops={'fontsize': 8})
ax.set_title('Primary LLM Distribution', fontweight='bold')

# 3B: LLM co-occurrence heatmap
ax = axes[0, 1]
top_llms = ['ChatGPT','Claude','Gemini','Llama','DeepSeek','Grok','Copilot','Mistral']
cooccur = pd.DataFrame(0, index=top_llms, columns=top_llms)
for llms in df['llm']:
    for l1 in llms:
        for l2 in llms:
            if l1 in top_llms and l2 in top_llms and l1 != l2:
                cooccur.loc[l1, l2] += 1
mask = cooccur == 0
sns.heatmap(cooccur, ax=ax, cmap='Blues', annot=True, fmt='d',
            linewidths=0.5, mask=mask, cbar_kws={'shrink': 0.8})
ax.set_title('LLM Co-occurrence in Posts', fontweight='bold')
ax.tick_params(axis='x', rotation=45)

# 3C: LLM mentions over time
ax = axes[0, 2]
top5_llms = ['ChatGPT','Claude','Gemini','Llama','DeepSeek']
for i, llm in enumerate(top5_llms):
    monthly_llm = []
    for m in df['month'].unique():
        month_df = df[df['month']==m]
        count = sum(1 for llms in month_df['llm'] if llm in llms)
        monthly_llm.append((str(m), count))
    monthly_llm = sorted(monthly_llm)
    months, counts = zip(*monthly_llm)
    ax.plot(range(len(months)), counts, marker='o', label=llm,
            color=COLORS[i], linewidth=2, markersize=4)
ax.set_title('Top LLM Mentions Over Time', fontweight='bold')
ax.set_xlabel('Month')
ax.set_ylabel('Mentions')
ax.set_xticks(range(len(months)))
ax.set_xticklabels(months, rotation=45, fontsize=7)
ax.legend(fontsize=8)

# 3D: Subreddit vs Primary LLM heatmap
ax = axes[1, 0]
cross = pd.crosstab(df['subreddit'], df['primary_llm'])
top_llm_cols = cross.sum().nlargest(8).index
cross = cross[top_llm_cols]
sns.heatmap(cross, ax=ax, cmap='YlOrRd', annot=True, fmt='d',
            linewidths=0.5, cbar_kws={'shrink': 0.8})
ax.set_title('Subreddit vs Primary LLM', fontweight='bold')
ax.tick_params(axis='x', rotation=45)

# 3E: Multi-LLM posts by subreddit
ax = axes[1, 1]
multi_by_sub = df[df['num_llms'] > 1].groupby('subreddit').size()
bars = ax.bar(multi_by_sub.index, multi_by_sub.values, color=COLORS[:len(multi_by_sub)])
ax.set_title('Multi-LLM Posts by Subreddit', fontweight='bold')
ax.set_ylabel('Number of Posts')
ax.tick_params(axis='x', rotation=45)
for bar, val in zip(bars, multi_by_sub.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
            str(val), ha='center', fontsize=9)

# 3F: Upvote ratio by primary LLM
ax = axes[1, 2]
llm_ratio = df.groupby('primary_llm')['upvote_ratio'].mean().sort_values(ascending=False).head(10)
bars = ax.barh(llm_ratio.index, llm_ratio.values, color=COLORS[:len(llm_ratio)])
ax.set_title('Avg Upvote Ratio by Primary LLM', fontweight='bold')
ax.set_xlabel('Average Upvote Ratio')
ax.set_xlim(0, 1)
for bar, val in zip(bars, llm_ratio.values):
    ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2,
            f'{val:.2f}', va='center', fontsize=9)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'eda_fig3_llm_analysis.png', dpi=150, bbox_inches='tight')
plt.close()
print("Figure 3 saved!")

# ══════════════════════════════════════════════════
# FIGURE 4: Temporal & Content Analysis
# ══════════════════════════════════════════════════
fig, axes = plt.subplots(2, 3, figsize=(18, 11))
fig.suptitle('Figure 4: Temporal & Content Analysis', fontsize=16, fontweight='bold', y=0.98)

# 4A: Posts by day of week
ax = axes[0, 0]
df['dayofweek'] = df['created_date'].dt.day_name()
day_order = ['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday']
day_counts = df['dayofweek'].value_counts().reindex(day_order)
ax.bar(day_order, day_counts.values, color=COLORS[:7])
ax.set_title('Posts by Day of Week', fontweight='bold')
ax.set_ylabel('Number of Posts')
ax.tick_params(axis='x', rotation=45)

# 4B: Top flairs
ax = axes[0, 1]
flair_counts = df['flair'].value_counts().head(12)
bars = ax.barh(flair_counts.index, flair_counts.values, color=COLORS[:len(flair_counts)])
ax.set_title('Top Post Flairs', fontweight='bold')
ax.set_xlabel('Count')
for bar, val in zip(bars, flair_counts.values):
    ax.text(bar.get_width() + 2, bar.get_y() + bar.get_height()/2,
            str(val), va='center', fontsize=8)

# 4C: Score by flair (top 8)
ax = axes[0, 2]
top_flairs = df['flair'].value_counts().head(8).index
flair_score = df[df['flair'].isin(top_flairs)].groupby('flair')['score'].median().sort_values(ascending=False)
ax.barh(flair_score.index, flair_score.values, color=COLORS[:len(flair_score)])
ax.set_title('Median Score by Flair', fontweight='bold')
ax.set_xlabel('Median Score')

# 4D: Monthly post volume by subreddit (stacked)
ax = axes[1, 0]
pivot = df.pivot_table(index='month', columns='subreddit', values='post_id', aggfunc='count').fillna(0)
pivot.index = pivot.index.astype(str)
bottom = np.zeros(len(pivot))
for i, col in enumerate(pivot.columns):
    ax.bar(range(len(pivot)), pivot[col].values, bottom=bottom,
           label=col, color=COLORS[i % len(COLORS)], alpha=0.85)
    bottom += pivot[col].values
ax.set_title('Monthly Posts by Subreddit', fontweight='bold')
ax.set_xlabel('Month')
ax.set_ylabel('Posts')
ax.set_xticks(range(len(pivot)))
ax.set_xticklabels(pivot.index, rotation=45, fontsize=7)
ax.legend(fontsize=7, loc='upper left')

# 4E: Text post rate by subreddit
ax = axes[1, 1]
self_rate = df.groupby('subreddit')['is_self'].mean().sort_values(ascending=False)
bars = ax.bar(self_rate.index, self_rate.values * 100, color=COLORS[:len(self_rate)])
ax.set_title('Text Post Rate by Subreddit (%)', fontweight='bold')
ax.set_ylabel('% Text Posts')
ax.tick_params(axis='x', rotation=45)
ax.set_ylim(0, 110)
for bar, val in zip(bars, self_rate.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
            f'{val*100:.0f}%', ha='center', fontsize=9)

# 4F: Avg comments over time
ax = axes[1, 2]
monthly_comments = df.groupby('month')['num_comments'].mean()
ax.plot(range(len(monthly_comments)), monthly_comments.values,
        marker='s', color='#E91E63', linewidth=2, markersize=5)
ax.fill_between(range(len(monthly_comments)), monthly_comments.values,
                alpha=0.2, color='#E91E63')
ax.set_title('Avg Comments per Post Over Time', fontweight='bold')
ax.set_xlabel('Month')
ax.set_ylabel('Avg Comments')
ax.set_xticks(range(len(monthly_comments)))
ax.set_xticklabels(monthly_comments.index.astype(str), rotation=45, fontsize=7)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'eda_fig4_temporal.png', dpi=150, bbox_inches='tight')
plt.close()
print("Figure 4 saved!")

# ══════════════════════════════════════════════════
# FIGURE 5: Summary Statistics Table
# ══════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(14, 6))
fig.suptitle('Figure 5: Dataset Summary Statistics', fontsize=16, fontweight='bold')
ax.axis('off')

summary_data = [
    ['Total Posts', f'{len(df):,}', 'After cleaning & deduplication'],
    ['Subreddits', f'{df["subreddit"].nunique()}', ', '.join(df["subreddit"].unique())],
    ['Date Range', f'{df["created_date"].min().date()} to {df["created_date"].max().date()}', f'{df["month"].nunique()} months'],
    ['Unique Authors', f'{df["author"].nunique():,}', f'{df["author"].nunique()/len(df)*100:.1f}% unique'],
    ['Posts with Body', f'{df["has_body"].sum():,} ({df["has_body"].mean()*100:.1f}%)', 'Has selftext content'],
    ['Avg Score', f'{df["score"].mean():.1f}', f'Median: {df["score"].median():.0f}'],
    ['Avg Comments', f'{df["num_comments"].mean():.1f}', f'Median: {df["num_comments"].median():.0f}'],
    ['Avg Upvote Ratio', f'{df["upvote_ratio"].mean():.3f}', 'Scale: 0-1'],
    ['Unique LLMs', f'{len(set(llm for llms in df["llm"] for llm in llms))}', 'Identified via keyword matching'],
    ['Multi-LLM Posts', f'{(df["num_llms"]>1).sum():,} ({(df["num_llms"]>1).mean()*100:.1f}%)', 'Posts mentioning 2+ LLMs'],
    ['Most Mentioned LLM', 'ChatGPT (2,030)', 'Across all posts'],
    ['Avg Text Length', f'{df["text_length"].mean():.0f} chars', f'Median: {df["text_length"].median():.0f}'],
]

table = ax.table(
    cellText=summary_data,
    colLabels=['Metric', 'Value', 'Notes'],
    loc='center',
    cellLoc='left'
)
table.auto_set_font_size(False)
table.set_fontsize(10)
table.scale(1, 1.8)

for (row, col), cell in table.get_celld().items():
    if row == 0:
        cell.set_facecolor('#2196F3')
        cell.set_text_props(color='white', fontweight='bold')
    elif row % 2 == 0:
        cell.set_facecolor('#f5f5f5')
    cell.set_edgecolor('#dddddd')

plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'eda_fig5_summary.png', dpi=150, bbox_inches='tight')
plt.close()
print("Figure 5 saved!")

print("\n✅ All EDA figures generated successfully!")
