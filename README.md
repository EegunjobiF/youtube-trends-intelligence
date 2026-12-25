# 📈 YouTubePulse

**Which trending YouTube videos still have momentum, and what are they really about?**

A high view count shows what already happened. It does not show whether a video is still climbing. YouTube categories are also too broad to plan content around: "Entertainment" behaves like about 9.7 equally sized topics mixed together.

YouTubePulse tackles both problems. It discovers sharper topics from video titles and tags, estimates whether a trending video will beat the typical next day growth of similar videos, and turns that signal into a content brief with Google Gemini.

![Test results for YouTubePulse compared with simpler methods](Plots/test_results.png)

<table>
<tr><th>At a glance</th><th>Result</th></tr>
<tr><td><b>Test ROC AUC</b> (0.5 is a coin toss, 1 is perfect)</td><td><b>0.892</b> on later, unseen dates</td></tr>
<tr><td>When it flags high growth, how often is it right?</td><td>78.7% (precision)</td></tr>
<tr><td>How many real high growth cases does it catch?</td><td>79.7% (recall)</td></tr>
<tr><td>Data</td><td>30,318 videos from the US, Great Britain and Canada</td></tr>
<tr><td>Built with</td><td>Python, pandas, sklearn, Streamlit, Google Gemini</td></tr>
</table>

[ADD A SCREENSHOT OF THE RUNNING APP OR A LIVE DEMO LINK]

## What is inside

1. `data` holds the trending video files
2. `Plots` holds the charts that tell the story
3. `youtubepulse.ipynb` builds and tests the models
4. `app.py` runs the web app
5. `env.example.json` shows which credentials to set
6. `pulse_model.joblib` stores the saved model
7. `requirements.txt` lists the packages

## 1. data

The project uses the Kaggle YouTube Trending Video Dataset, covering November 2017 to June 2018. Download these files and place them in `data`:

1. `USvideos.csv`
2. `GBvideos.csv`
3. `CAvideos.csv`

After removing exact duplicates there are 120,527 daily records. A video appears once for each day it trends in a country.

## 2. Plots

### Topics that go beyond YouTube categories

![Heatmap of discovered topics against YouTube categories](Plots/Heatmap%20of%20derived%20topics%20against%20YouTube%20categories.png)

Some topics sit neatly inside one category: NBA Basketball is 89.9% Sports. Others cut right across them: Science, Curiosity and Explainers is spread across the equivalent of 9.1 categories.

### Choosing the number of topics

![Four measures used to compare different numbers of topic groups](Plots/Inertia,%20silhouette,%20stability%20and%20largest%20cluster%20size%20for%20K%20from%2010%20to%2050.png)

No single score picked a winner. Ten groups was the most stable choice, but one group swallowed 43.5% of videos. I chose 30 for detail and readability. That is a judgement call, and the groups are only moderately stable.

### Why video age matters

![Typical next day growth by video age and by views](Plots/Median%20next%2Dday%20growth%20by%20video%20age%20and%20by%20views.png)

Newer videos grow much faster. Each video is therefore compared only with videos of a similar age in the same country and category, so the model cannot look clever just by reading age.

## 3. youtubepulse.ipynb

### Finding the topics

1. **Clean the text.** Remove promotional words such as "official" and "HD".
2. **Turn words into numbers.** TFIDF gives more weight to words that make a video distinctive. Tags count slightly less than titles (weight 0.7).
3. **Reduce noise.** TruncatedSVD compresses 28,612 terms into 150 signals.
4. **Group similar videos.** KMeans forms 30 groups. I split one mixed group into Marvel films and Joe Rogan with MMA, then named the topics after manual review.

### Predicting momentum

1. **Measure fairly.** Growth is counted only when the same video appears in the same country the very next day.
2. **Respect time.** Train on November to March, tune on April, test on May to June.
3. **Use two models.** One uses the previous day of momentum. The other handles videos without that history.
4. **Choose what works.** HistGradientBoosting reached a validation ROC AUC of 0.930, against 0.682 for Logistic Regression.
5. **Check honesty.** Automated checks look for future information leaking into the inputs. Settings were frozen before the test.

### Results on unseen dates

<table>
<tr><th>Method or situation</th><th>Test ROC AUC</th></tr>
<tr><td><b>YouTubePulse, all test records</b></td><td><b>0.892</b> (95% interval 0.885 to 0.899)</td></tr>
<tr><td>Logistic Regression</td><td>0.707</td></tr>
<tr><td>Guess based on past rates</td><td>0.551</td></tr>
<tr><td>YouTubePulse with previous day data</td><td>0.912</td></tr>
<tr><td>Simple "repeat yesterday" rule on those same records</td><td>0.876</td></tr>
<tr><td>YouTubePulse without previous day data</td><td>0.749</td></tr>
</table>

### Where it falls short

1. **Recent momentum does most of the work.** The simple rule comes close to the model.
2. **Topics add little to prediction.** Their value is in describing content.
3. **Very new videos are a coin toss.** ROC AUC is 0.509 under one day old, on a small sample.
4. **Canada is weaker.** ROC AUC is 0.788, and only 39.9% of its records could be followed to the next day.
5. **The data is old and covers only trending videos.** It has not been tested on current YouTube.
6. **Topic coverage is imperfect.** About a quarter of grouped videos are General or Mixed, and 2,086 titles mostly in other alphabets were left out.
7. **Topics were learned from all periods,** including the dates later used for testing.

It does **not** predict virality or explain what causes a video to grow.

### Skills this project shows

Data cleaning, text analysis, clustering, feature engineering, testing over time, leakage checks, honest model comparison, and app building.

## 4. app.py

The Streamlit app takes details about a video and turns the momentum prediction into a content brief using Google Gemini.

[CONFIRM THE APP INPUTS, OUTPUTS AND ANY OTHER FEATURES]

Start it from the project folder:

```bash
streamlit run app.py
```

## 5. env.example.json

Use this file as the template for your Gemini credentials. Never commit a real key.

[ADD THE SETTING NAMES AND WHERE TO SAVE YOUR OWN COPY]

## 6. pulse_model.joblib

The saved model file for the project.

[CONFIRM THAT THE APP LOADS THIS FILE AND THAT IT IS THE MODEL TESTED ABOVE]

## 7. requirements.txt

Install the packages listed in `requirements.txt` with pip before running the notebook or the app.

**Built by Eegunjobi Feranmi**
