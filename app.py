from flask import Flask, render_template, request
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

# Load dataset
jobs = pd.read_csv('jobs.csv')

# Combine skills
jobs['combined'] = jobs['skills']

# Convert text into vectors
cv = CountVectorizer()
matrix = cv.fit_transform(jobs['combined'])

# Similarity calculation
similarity = cosine_similarity(matrix)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/recommend', methods=['POST'])
def recommend():

    user_skills = request.form['skills']

    # Add user skills temporarily
    temp_df = pd.DataFrame({
        'job_title': ['User'],
        'skills': [user_skills],
        'combined': [user_skills]
    })

    new_df = pd.concat([jobs, temp_df], ignore_index=True)

    cv = CountVectorizer()
    matrix = cv.fit_transform(new_df['combined'])

    similarity = cosine_similarity(matrix)

    user_index = len(new_df) - 1

    scores = list(enumerate(similarity[user_index]))

    sorted_scores = sorted(scores, key=lambda x: x[1], reverse=True)

    recommendations = []

    for i in sorted_scores[1:6]:
        recommendations.append({
            'title': new_df.iloc[i[0]]['job_title'],
            'skills': new_df.iloc[i[0]]['skills'],
            'score': round(i[1] * 100, 2)
        })

    return render_template('result.html',
                           recommendations=recommendations)

if __name__ == '__main__':
    app.run(debug=True)