from flask import Flask, render_template, request
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

app = Flask(__name__)

# ==============================
# Load cleaned dataset
# ==============================
df = pd.read_csv("Cleaned_Udemy_data.csv")


# ==============================
# Category Feature Engineering
# ==============================
def categorize_title(title):
    title = str(title).lower()

    if any(k in title for k in ['sql', 'mysql', 'database']):
        return 'Database'
    elif any(k in title for k in ['tableau', 'power bi']):
        return 'Data Visualization'
    elif 'excel' in title:
        return 'Spreadsheet'
    elif any(k in title for k in ['agile', 'scrum', 'pmp']):
        return 'Project Management'
    elif any(k in title for k in ['finance', 'accounting']):
        return 'Finance'
    elif any(k in title for k in ['mba', 'business']):
        return 'Business'
    elif any(k in title for k in ['data science', 'machine learning']):
        return 'Data Science'
    else:
        return 'Other'


# Create category column dynamically
df['category'] = df['title'].apply(categorize_title)
print("COLUMNS IN DATAFRAME:")
print(df.columns.tolist())



# ==============================
# Machine Learning Model
# ==============================
features = [
    'rating',
    'num_reviews',
    'num_published_lectures',
    'Discount_Percentage',
    'price_detail__amount'
]

df_model = df.dropna(subset=features + ['num_subscribers'])

X = df_model[features]
y = df_model['num_subscribers']

model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)
model.fit(X, y)


# ==============================
# Dashboard Route
# ==============================
@app.route("/")
def index():
    category = request.args.get("category")

    filtered_df = df if not category else df[df['category'] == category]

    top_courses = (
        filtered_df[['title', 'num_subscribers']]
        .sort_values(by='num_subscribers', ascending=False)
        .head(10)
    )

    categories = sorted(df['category'].unique())

    # Convert to list of dictionaries for easier template rendering
    top_courses_list = [
        {'title': row['title'], 'subscribers': row['num_subscribers']}
        for _, row in top_courses.iterrows()
    ]

    return render_template(
        "index.html",
        total_courses=len(filtered_df),
        categories=categories,
        selected_category=category,
        top_courses=top_courses_list
    )


# ==============================
# Prediction Route
# ==============================
@app.route("/predict", methods=["GET", "POST"])
def predict():
    prediction = None

    if request.method == "POST":
        values = [
            float(request.form['rating']),
            float(request.form['reviews']),
            float(request.form['lectures']),
            float(request.form['discount']),
            float(request.form['price'])
        ]

        prediction = int(model.predict([values])[0])

    return render_template(
        "predict.html",
        prediction=prediction
    )


# ==============================
# Run App
# ==============================
if __name__ == "__main__":
    app.run(debug=True)
