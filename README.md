# The LinkedIn Lens
*A demographic model of LinkedIn usage*

A Streamlit app that estimates how likely someone is to use LinkedIn from six demographic traits, and shows a marketing team how to pick who to target.

**Live app:** https://linkedin-usage-prediction.streamlit.app/

## The question
If you're paying to put something in front of professionals on LinkedIn, the first thing you need to know is who is actually there. This project uses survey data to predict LinkedIn use from income, education, age, gender, marital status and parent status. Then it goes a step further and shows how that prediction can guide who a company targets.

## Data
- Pew Research Center social media survey (`social_media_usage.csv`), 1,502 U.S. adults
- 1,260 rows remain after removing "don't know" and refused answers for income, education and age
- About 1 in 3 respondents use LinkedIn
- `ss_cleaned.csv` holds the cleaned columns: `sm_li` (1 = uses LinkedIn), `income` (1-9), `education` (1-8), `parent`, `married`, `female`, `age`

## Model
- Logistic regression with standardized features, trained on 80% of the data (stratified split) and tested on the other 20%
- Test AUC: **0.79**
- A random forest scored a slightly higher AUC (0.80), but logistic regression was kept because its coefficients are easy to explain to a non-technical team

### What drives LinkedIn use
Odds ratios per one-step change, holding the other traits constant:

| Trait | Effect on odds of using LinkedIn |
|---|---|
| Education (one level up) | +38% |
| Income (one bracket up) | +28% |
| Age (one year older) | -2.5% |
| Female | -32% |
| Parent | +21% (weaker effect) |
| Married | -14% (weaker effect) |

Education and income matter most. For example, a 42-year-old married woman with a graduate degree and $100-150k income has about a 60% chance of using LinkedIn. The same profile at 82 drops to about 36%.

### Choosing a cutoff
The model gives each person a score, and a marketing team decides the cutoff for who gets targeted. On the 252 held-out respondents:

| Cutoff | Users reached (recall) | Ads hitting a real user (precision) | People targeted |
|---|---|---|---|
| 0.3 | 79% | 50% | 132 |
| 0.4 | 66% | 56% | 98 |
| 0.5 | 44% | 66% | 56 |
| 0.6 | 35% | 76% | 38 |

- If ad spend is tight, a higher cutoff (around 0.5-0.6) cuts waste.
- If the goal is reach, such as an awareness campaign, a lower cutoff (around 0.3-0.4) finds more users.

The app lets you move the cutoff and enter a cost per ad to see the trade-off in dollars.

## App features
1. **Prediction:** pick your traits and get your chance of using LinkedIn, compared with the survey average.
2. **What drives your prediction:** a chart showing which traits raise or lower your score compared with an average respondent.
3. **For marketers (dropdown):** a cutoff slider with users reached, precision and wasted spend.
4. **About this app:** a sidebar that explains the project in plain language, with technical details for those who want them.
5. **Usage patterns:** actual LinkedIn usage rates in the survey by income, education, age group, parent status, marital status and gender.

## Limitations
- Self-reported survey data from one point in time
- Only six demographic inputs. Job type, industry and job-search status would likely predict much better.
- Rows with missing answers were dropped, which may skew the sample
- "Don't know" answers for parent, marital status and gender were coded as 0

## Run it locally
```bash
git clone https://github.com/eahashie/linkedIn-user-prediction-app.git
cd linkedIn-user-prediction-app
pip install -r requirements.txt
streamlit run linkedIn.py
```

The app trains the model from `ss_cleaned.csv` when it starts (under a second), so there is no pickle file to keep in sync with library versions.

## Project structure
```
├── linkedIn.py        # Streamlit app (trains the model on startup)
├── .streamlit/
│   └── config.toml    # Color theme and toolbar settings
├── ss_cleaned.csv     # Cleaned survey data
├── requirements.txt   # Python dependencies
└── README.md
```

## Built with
Python, pandas, scikit-learn, Streamlit, Altair

## Author
Eunice Ahashie, Georgetown MSBA
