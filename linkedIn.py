import streamlit as st
import pandas as pd
import numpy as np
import altair as alt
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, precision_score, recall_score

st.set_page_config(page_title="The LinkedIn Lens", layout="wide")

FEATURES = ["income", "education", "parent", "married", "female", "age"]
LABELS = {"income": "Income", "education": "Education", "parent": "Parent",
          "married": "Married", "female": "Female", "age": "Age"}

INCOME = {
    "Less than $10k": 1, "$10k to $20k": 2, "$20k to $30k": 3,
    "$30k to $40k": 4, "$40k to $50k": 5, "$50k to $75k": 6,
    "$75k to $100k": 7, "$100k to $150k": 8, "$150k+": 9,
}
EDUCATION = {
    "Less than high school": 1, "HS incomplete": 2, "HS diploma / GED": 3,
    "Some college": 4, "Associate degree": 5, "Bachelor's degree": 6,
    "Some graduate school": 7, "Graduate/Professional degree": 8,
}
INCOME_SHORT = {1: "<10k", 2: "10-20k", 3: "20-30k", 4: "30-40k", 5: "40-50k",
                6: "50-75k", 7: "75-100k", 8: "100-150k", 9: "150k+"}
EDU_SHORT = {1: "<HS", 2: "HS inc.", 3: "HS/GED", 4: "Some college",
             5: "Associate", 6: "Bachelor's", 7: "Some grad", 8: "Grad degree"}


@st.cache_data
def load_data():
    return pd.read_csv("ss_cleaned.csv")


@st.cache_resource
def train_model():
    """Train on the cleaned survey data at startup.

    Training here (instead of loading a pickle) avoids scikit-learn version
    mismatches on Streamlit Cloud. The data is small, so it takes under a second.
    Features are standardized so coefficients can be compared with each other.
    No class weighting, so predicted probabilities stay realistic.
    """
    ss = load_data()
    train, test = train_test_split(ss, test_size=0.2, random_state=1257,
                                   stratify=ss["sm_li"])
    model = make_pipeline(StandardScaler(), LogisticRegression())
    model.fit(train[FEATURES], train["sm_li"])
    test_probs = model.predict_proba(test[FEATURES])[:, 1]
    return model, test["sm_li"].to_numpy(), test_probs


ss = load_data()
model, y_test, test_probs = train_model()

# ---------- Sidebar: About ----------
with st.sidebar:
    st.header("About this app")
    st.markdown(
        """
**What it does**
You tell it a few things about yourself, such as income, education and age, and
it estimates the odds that you're on LinkedIn.

**Why I built it**
Most class models end up in a notebook nobody opens again. I wanted this one to
be usable: raw survey data turned into a tool anyone can try, with the prediction
tied to a decision a business actually makes, like who should see a LinkedIn ad.

**The data**
Pew Research Center asked about 1,260 U.S. adults whether they use LinkedIn.
Every prediction here comes from their answers.

**How accurate is it?**
It's right about 7 times out of 10. That's useful, but it isn't magic. The model
only knows six things about you, and the details that probably matter most, like
your job or industry, weren't in the survey.

**Who it's for**
Mainly marketers deciding where to spend. If you're just curious where you land,
that works too.
"""
    )
    with st.expander("For the technical folks"):
        st.markdown(
            """
- Logistic regression with standardized features
- 80/20 stratified train/test split
- AUC 0.79 on held-out data (a random forest scored 0.80; logistic regression
  was kept because it is easier to explain)
- Built with Python, pandas, scikit-learn, Streamlit and Altair
- [Code on GitHub](https://github.com/eahashie/linkedIn-user-prediction-app)
"""
        )
    st.divider()
    st.markdown(
        "Built by **Eunice Ahashie**  \n"
        "[LinkedIn](https://www.linkedin.com/in/eunice-ahashie/) · "
        "[GitHub](https://github.com/eahashie)"
    )
all_scores = model.predict_proba(ss[FEATURES])[:, 1]
scaler = model.named_steps["standardscaler"]
logit = model.named_steps["logisticregression"]

st.title("The LinkedIn Lens")
st.markdown("##### A demographic model of LinkedIn usage")
st.write(
    "Are you likely to be on LinkedIn? Fill in a few details, click **Predict**, "
    "and see where you land compared with everyone else in the survey. The "
    "sidebar explains how it works."
)

left, right = st.columns(2)

# ---------- Inputs ----------
with left:
    st.subheader("Your characteristics")
    income = INCOME[st.selectbox("Income", list(INCOME), index=6)]
    education = EDUCATION[st.selectbox("Education", list(EDUCATION), index=5)]
    parent = 1 if st.radio("Parent of a child under 18 living at home?",
                           ["No", "Yes"], horizontal=True) == "Yes" else 0
    married = 1 if st.selectbox("Marital status", ["Not married", "Married"]) == "Married" else 0
    female = 1 if st.selectbox("Gender", ["Male", "Female"]) == "Female" else 0
    age = st.slider("Age", 18, 97, 28)

    user = pd.DataFrame([[income, education, parent, married, female, age]],
                        columns=FEATURES)

    if st.button("Predict", type="primary"):
        st.session_state.prob = float(model.predict_proba(user)[0, 1])
        st.session_state.inputs = user.to_dict("records")[0]

# ---------- What drives this prediction ----------
with right:
    st.subheader("What drives your prediction")
    # Each bar = how far this trait moves the log-odds compared with the
    # average survey respondent. Positive = raises the chance, negative = lowers it.
    scaled = scaler.transform(user)[0]
    contrib = pd.DataFrame({
        "Trait": [LABELS[f] for f in FEATURES],
        "Effect": logit.coef_[0] * scaled,
    })
    contrib["Direction"] = np.where(contrib["Effect"] >= 0, "Raises chance", "Lowers chance")
    chart = (
        alt.Chart(contrib)
        .mark_bar()
        .encode(
            x=alt.X("Effect:Q", title="Effect vs. an average respondent (log-odds)"),
            y=alt.Y("Trait:N", sort=alt.EncodingSortField("Effect", op="sum", order="descending"), title=None,
                    axis=alt.Axis(labelOverlap=False, labelLimit=200)),
            color=alt.Color("Direction:N",
                            scale=alt.Scale(domain=["Raises chance", "Lowers chance"],
                                            range=["#0A66C2", "#C05621"]),
                            legend=alt.Legend(orient="bottom", title=None)),
            tooltip=["Trait", alt.Tooltip("Effect:Q", format=".2f")],
        )
        .properties(height=260)
    )
    st.altair_chart(chart, width="stretch")
    st.caption("Updates as you change your inputs.")

    if "prob" in st.session_state:
        prob = st.session_state.prob
        avg = ss["sm_li"].mean()
        pct_below = (all_scores < prob).mean()
        st.metric("Chance you use LinkedIn", f"{prob:.0%}",
                  delta=f"{(prob - avg) * 100:+.0f} pts vs. average")
        st.progress(prob)
        if prob >= avg:
            st.write(f"You're **more likely** than the average person to use "
                     f"LinkedIn ({prob:.0%} vs. {avg:.0%} overall). Your score is "
                     f"higher than **{pct_below:.0%}** of people in the survey.")
        else:
            st.write(f"You're **less likely** than the average person to use "
                     f"LinkedIn ({prob:.0%} vs. {avg:.0%} overall). Your score is "
                     f"higher than **{pct_below:.0%}** of people in the survey.")
        if st.session_state.inputs != user.to_dict("records")[0]:
            st.caption("Inputs changed since your last prediction. Click Predict again.")

# ---------- For marketers: choosing a cutoff ----------
st.divider()
with st.expander("Are you a marketer? See who you should target"):
    st.write(
        "Every person gets a score from 0 to 1, and you choose the cutoff: anyone "
        "above it sees your ad. Set it **low** and you reach most of the real users, "
        "but a good chunk of the budget goes to people who aren't on LinkedIn. Set "
        "it **high** and you waste less, but you miss people you wanted. Neither is "
        "wrong. It comes down to whether budget or reach matters more for the "
        "campaign. The numbers below come from 252 people the model never saw "
        "during training."
    )
    c1, c2 = st.columns([1, 2])
    with c1:
        cutoff = st.slider("Cutoff", 0.10, 0.80, 0.40, 0.05)
        cost = st.number_input("Cost per ad shown ($)", 0.0, 100.0, 2.0, 0.5)
    flag = test_probs >= cutoff
    tp = int((flag & (y_test == 1)).sum())
    fp = int((flag & (y_test == 0)).sum())
    fn = int((~flag & (y_test == 1)).sum())
    with c2:
        m1, m2, m3 = st.columns(3)
        m1.metric("Users reached", f"{tp} of {tp + fn}",
                  help="Recall: share of real LinkedIn users the campaign reaches")
        m2.metric("Ads hitting a real user",
                  f"{precision_score(y_test, flag, zero_division=0):.0%}",
                  help="Precision")
        m3.metric("Spend wasted on non-users", f"${fp * cost:,.0f}",
                  help=f"{fp} non-users targeted x ${cost:.2f}")
        st.caption(f"Model AUC on held-out data: {roc_auc_score(y_test, test_probs):.2f} "
                   "(0.5 = random guessing, 1.0 = perfect).")

# ---------- Patterns in the data ----------
with st.expander("See more about LinkedIn usage patterns in the survey data"):
    def rate_chart(col, labels=None, kind="bar", color="#2B6CB0", title=""):
        d = ss.groupby(col)["sm_li"].agg(["mean", "size"]).reset_index()
        d["Usage rate (%)"] = (d["mean"] * 100).round(1)
        d["Respondents"] = d["size"]
        if labels:
            d["Group"] = d[col].map(labels)
            order = [labels[k] for k in sorted(labels)]
        else:
            d["Group"] = d[col]
            order = None
        if kind == "line":
            enc_x = alt.X(f"{col}:Q", title=title)
            mark = alt.Chart(d).mark_line(color=color)
        else:
            enc_x = alt.X("Group:N", sort=order, title=title, axis=alt.Axis(labelAngle=0))
            mark = alt.Chart(d).mark_bar(color=color)
        return mark.encode(
            x=enc_x,
            y=alt.Y("Usage rate (%):Q"),
            tooltip=["Group", "Usage rate (%)", "Respondents"],
        ).properties(height=230)

    st.write("Share of respondents in each group who say they use LinkedIn. "
             f"Overall rate: {ss['sm_li'].mean():.0%}.")

    a, b = st.columns(2)
    a.altair_chart(rate_chart("income", INCOME_SHORT, title="Income"), width="stretch")
    a.caption("The real jump happens at about $75k. Below that, usage barely moves.")
    b.altair_chart(rate_chart("education", EDU_SHORT, color="#2F855A", title="Education"),
                   width="stretch")
    b.caption("A bachelor's degree is roughly where LinkedIn becomes the norm. Oddly, people "
              "with some grad school use it more than those who finished.")

    ss_age = ss.assign(age_group=pd.cut(ss["age"], [17, 29, 39, 49, 64, 98],
                                        labels=[1, 2, 3, 4, 5]).astype(int))
    age_labels = {1: "18-29", 2: "30-39", 3: "40-49", 4: "50-64", 5: "65+"}
    d = ss_age.groupby("age_group")["sm_li"].agg(["mean", "size"]).reset_index()
    d["Group"] = d["age_group"].map(age_labels)
    d["Usage rate (%)"] = (d["mean"] * 100).round(1)
    st.altair_chart(
        alt.Chart(d).mark_bar(color="#C05621").encode(
            x=alt.X("Group:N", sort=list(age_labels.values()), title="Age",
                    axis=alt.Axis(labelAngle=0)),
            y="Usage rate (%):Q",
            tooltip=["Group", "Usage rate (%)", alt.Tooltip("size:Q", title="Respondents")],
        ).properties(height=230),
        width="stretch",
    )
    st.caption("Usage stays flat through the working years, then drops sharply after 65. "
               "Retirement, more than age itself, is probably what changes things.")

    x, y_, z = st.columns(3)
    x.altair_chart(rate_chart("parent", {0: "Not a parent", 1: "Parent"}, color="#6B46C1",
                              title="Parent"), width="stretch")
    y_.altair_chart(rate_chart("married", {0: "Not married", 1: "Married"}, color="#B7791F",
                               title="Marital status"), width="stretch")
    z.altair_chart(rate_chart("female", {0: "Male", 1: "Female"}, color="#2C7A7B",
                              title="Gender"), width="stretch")
    st.caption("Parents and married people look more likely to use LinkedIn here, but "
               "most of that gap is really income and age. Gender is the exception: "
               "women in this survey were less likely to use it even after the model "
               "accounts for everything else.")

st.caption(
    "A caveat: this is self-reported survey data with only six inputs, and people "
    "who skipped questions were left out. Read the numbers as a rough estimate."
)
