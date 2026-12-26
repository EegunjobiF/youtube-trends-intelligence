# YouTubePulse &mdash; Trending Momentum & Topic Intelligence

## End-to-End Momentum Scoring & Topic Modelling Pipeline

**Author:** Eegunjobi Feranmi | **Dataset:** YouTube Trending Videos | **Domain:** Social Media / Content Analytics

---
## Overview

View count tells you what already happened. It does not tell you what happens next. A video with 5 million views could be finished, while a video with 500,000 views could just be getting started. YouTube's own categories do not help much either. "Entertainment" is so broad it behaves like roughly 9.7 different topics mixed into one label. YouTubePulse solves both problems. It discovers sharper, real topics from video titles and tags, predicts whether a trending video will outperform the typical next day growth of similar videos, and uses generative AI to turn that signal into a ready to use content brief.

## Results at a Glance

YouTubePulse was tested on later, unseen dates, not random rows from the same period. That matters because in real use, the model has to judge tomorrow's videos, not yesterday's.

| Metric | Result |
| --- | --- |
| **Test ROC AUC** | **0.892** |
| **Precision** | **78.7%** when it flags a video for high growth, it is right |
| **Recall** | **79.7%** of real high growth videos are caught |
| **Data** | 30,318 trending videos from the US, Great Britain, and Canada |
| **Built with** | Python, pandas, scikit-learn, Streamlit, and generative AI |
**Live demo:** [Open YouTubePulse](https://youtubepulse.streamlit.app)

## Data Architecture

The project follows a structured data processing and modelling workflow, moving from historical YouTube trending data through data preparation, topic identification, feature engineering, and momentum modelling to application-level consumption.

### Repository Structure

```text
youtube-trends-intelligence/
│
├── Plots/                       # Visual outputs from exploratory analysis,
│                                # topic evaluation, and growth analysis
│
├── .gitignore                   # Excludes temporary files and untracked assets
│
├── README.md                    # Project documentation and methodology
│
├── app.py                       # Streamlit interface for presenting insights
│                                # and interacting with the trained model
│
├── pulse_model.joblib           # Serialized model artifact for video
│                                # momentum assessment
│
├── requirements.txt             # Project dependencies
│
└── youtubepulse.ipynb            # End-to-end data processing, exploratory
                                 # analysis, topic discovery, feature
                                 # engineering, and model development
```

## Data

This project uses the Kaggle YouTube Trending Video Dataset, originally collected from YouTube's daily trending lists between November 2017 and June 2018.

The analysis covers three countries:

1. `USvideos.csv` for the United States
2. `GBvideos.csv` for Great Britain
3. `CAvideos.csv` for Canada

After removing exact duplicates, the dataset contains 120,527 daily records. Each record represents one video trending in one country on one day, so the same video can appear multiple times if it trends for several days or in multiple countries.

For modelling, these daily records were consolidated into 30,318 unique trending videos with next day growth outcomes.

## Key Findings

### Discovered topics go beyond YouTube categories

![Heatmap of discovered topics against YouTube categories](Plots/Heatmap%20of%20derived%20topics%20against%20YouTube%20categories.png)

YouTube categories sometimes describe a topic well, and sometimes hide it completely.

NBA Basketball sits neatly inside one category, with 89.9% of its videos labelled as Sports. Science, Curiosity and Explainers is the opposite. It is spread across the equivalent of 9.1 YouTube categories, so no single category captures what those videos are really about.

That is why YouTubePulse discovers its own topics from titles and tags, instead of relying on YouTube categories alone.

### Choosing the number of topics

![Four measures used to compare different numbers of topic groups](<Plots/Inertia, silhouette, stability and largest cluster size for K from 10 to 50.png>)

There was no single best number of topics, so four measures were compared across K values from 10 to 50: inertia, silhouette score, cluster stability, and the size of the largest cluster.

K = 10 was the most stable option, but it was too coarse for content planning. One cluster alone contained 43.5% of all videos, which hides the differences the project is trying to reveal.

K = 30 was selected as the best balance between detail and readability. It produces topics that are specific enough to act on, without fragmenting the data into groups too small to interpret. The trade-off is moderate cluster stability, which is reported here rather than hidden.

### Why video age matters

![Typical next day growth by video age and by views](Plots/Median%20next%2Dday%20growth%20by%20video%20age%20and%20by%20views.png)

Newer trending videos grow much faster than older ones. Without controlling for this, a model could appear accurate simply by learning that young videos grow, rather than learning which videos have genuine momentum.

To prevent that, each video is compared only with a peer group of videos of a similar age, in the same country and category. The prediction target is therefore not raw growth, but whether a video will outperform the typical next day growth of comparable videos.

This makes the task harder, but the signal more meaningful.

## How It Works

YouTubePulse has two stages. First, it discovers what trending videos are really about. Second, it predicts which of them still have momentum.

### Stage 1: Discovering topics

1. **Clean the text.** Promotional terms such as "official" and "HD" are removed from titles and tags.
2. **Vectorise the text.** TF-IDF weights words by how distinctive they are. Tags are weighted at 0.7 relative to titles, because titles carry the stronger signal.
3. **Reduce dimensionality.** TruncatedSVD compresses 28,612 terms into 150 latent signals, removing noise while preserving meaning.
4. **Cluster similar videos.** KMeans forms 30 topic groups. One mixed cluster was manually split into Marvel films and Joe Rogan with MMA, and all topics were named after manual review of their top terms and example videos.

### Stage 2: Predicting momentum

1. **Define growth fairly.** Next day growth is measured only when the same video appears in the same country on the following day.
2. **Respect time.** The model is trained on November to March, tuned on April, and tested on May to June. No future data is used to predict the past.
3. **Handle cold starts.** Two models are used: one for videos with a previous day of momentum history, and one for videos without it.
4. **Select by validation.** HistGradientBoosting reached a validation ROC AUC of 0.930, compared with 0.682 for Logistic Regression, and was selected for the final system.
5. **Check for leakage.** Automated checks verify that no future information enters the inputs, and all settings were frozen before final testing.
### Results on unseen dates

The final model was evaluated once on May to June data that it had never seen during training or tuning.

| Method or situation | Test ROC AUC |
| --- | --- |
| **YouTubePulse, all test records** | **0.892** (95% interval: 0.885 to 0.899) |
| Logistic Regression | 0.707 |
| Baseline based on historical rates | 0.551 |
| YouTubePulse with previous day data | 0.912 |
| Simple "repeat yesterday" rule, same records | 0.876 |
| YouTubePulse without previous day data | 0.749 |

Two findings matter here.

First, YouTubePulse clearly outperforms both Logistic Regression and the historical baseline, so the signal is not explained by category or country alone.

Second, previous day momentum is powerful. Even a simple "repeat yesterday" rule reaches 0.876 on records where that history exists. YouTubePulse improves on that rule to 0.912, rather than merely copying it.

Performance is weaker for cold start videos without previous day data, at 0.749. That is the hardest case, and the clearest area for future improvement.
1. Clone the repository

```bash
git clone https://github.com/EegunjobiF/youtube-trends-intelligence.git
cd youtube-trends-intelligence

## Limitations

1. **Recent momentum carries most of the signal.** A simple "repeat yesterday" rule performs close to the full model on records with previous day data.
2. **Topics contribute little to prediction.** Their main value is descriptive: they explain what a video is about, rather than substantially improving the momentum forecast.
3. **Very new videos remain difficult to predict.** For videos under one day old, ROC AUC is 0.509 on a small sample, close to chance.
4. **Performance is weaker in Canada.** ROC AUC is 0.788, and only 39.9% of Canadian records could be followed to the next day.
5. **The data is historical and selective.** It covers trending videos from 2017 to 2018 only, and the system has not been validated on current YouTube behaviour.
6. **Topic coverage is imperfect.** About a quarter of clustered videos fall into General or Mixed topics, and 2,086 titles, mostly in non-Latin alphabets, were excluded from topic discovery.
7. **Topics were learned across all periods.** This includes dates later used for testing, so topic discovery was not strictly separated by time, even though the prediction model was.

YouTubePulse does **not** predict virality from upload, and it does not explain what causes a video to grow. It estimates momentum among videos that are already trending.
## Tech Stack

| Tool | Purpose |
| --- | --- |
| **Python** | Core language for data processing, modelling, and the application |
| **pandas** | Data cleaning, merging, and feature engineering |
| **scikit-learn** | TF-IDF, TruncatedSVD, KMeans clustering, and HistGradientBoosting |
| **Jupyter Notebook** | Exploratory analysis, topic discovery, and model development |
| **joblib** | Saving and loading the trained momentum model |
| **Streamlit** | Interactive web application and live demo |
| **Google Gemini API** | Generating structured content briefs from momentum signals |
| **GitHub** | Version control and project documentation |

## Future Improvements

1. **Validate on current YouTube data.** Rebuild the pipeline using recent trending data to test whether the momentum patterns from 2017 to 2018 still hold today.
2. **Improve cold start prediction.** Add channel history, upload timing, title features, and early engagement velocity to improve performance for very new videos and videos without previous day data.
3. **Strengthen topic quality.** Reduce the share of General and Mixed topics through better text cleaning, multilingual support for non-Latin titles, and periodic retraining of topics on recent data only.
4. **Separate topic discovery by time.** Learn topics only from the training period, then apply them to validation and test periods, for a stricter evaluation.
5. **Improve country coverage.** Investigate the weaker follow up rate and performance in Canada, and extend the system beyond the US, Great Britain, and Canada.
6. **Close the loop on content briefs.** Track whether briefs generated from high momentum topics lead to stronger content performance, rather than only generating recommendations.

The priority is current data validation. Without that, improvements to the model risk optimising for a version of YouTube that no longer exists.

## References

1. datasnaek. *Trending YouTube Video Statistics* [Dataset]. Kaggle. https://www.kaggle.com/datasets/datasnaek/youtube-new
2. Pedregosa, F. et al. *Scikit-learn: Machine Learning in Python*. Journal of Machine Learning Research, 2011. https://scikit-learn.org
3. Streamlit. *Streamlit Documentation*. https://docs.streamlit.io
