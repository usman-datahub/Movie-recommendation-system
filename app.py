from flask import Flask, render_template, request, redirect, url_for, flash, session
import sqlite3
from werkzeug.security import generate_password_hash, check_password_hash
import pickle
from sklearn.metrics.pairwise import cosine_similarity
import requests
import pandas as pd
import numpy as np
import os
import re
from werkzeug.utils import secure_filename


app = Flask(__name__)
app.secret_key = "privatekey"  

DB_PATH = 'usersdata.db'


#pickle file
combined = pickle.load(open('model/combined.pkl', 'rb'))

content_df = combined['content_df']
vectors = combined['vectors']
utility = combined['utility_matrix']
knn = combined['knn_model']
movie_encoder = combined['movie_encoder']
user_encoder = combined['user_encoder']
final_data = combined['final_data']
collab_df = combined['collab_df']


UPLOAD_FOLDER = os.path.join('static', 'profile_pics')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif'}

TMDB_API_KEY = '8ae3c3da6be7bdd85622ca826bd5eb59'

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def fetch_poster(movie_id):
    try:
        url = f"https://api.themoviedb.org/3/movie/{movie_id}?api_key={TMDB_API_KEY}"
        response = requests.get(url, timeout=5)
        response.raise_for_status()
        data = response.json()
        poster_path = data.get('poster_path')
        if poster_path:
            return "https://image.tmdb.org/t/p/w500" + poster_path
    except Exception as e:
        print(f"Error fetching poster for movie_id {movie_id}: {e}")
    return "https://placehold.co/250x350?text=No+Image"

def is_valid_email(email):
    """Validate email format using regex."""
    pattern = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'
    return re.match(pattern, email) is not None

def recommend_content(movie_name, content_df, vectors):
    if movie_name not in content_df['title'].values:
        return []
    idx = content_df[content_df['title'] == movie_name].index[0]
    sim_scores = cosine_similarity([vectors[idx]], vectors).flatten()
    top_indices = sim_scores.argsort()[::-1][1:6]
    recommended = []
    for i in top_indices:
        title = content_df.iloc[i]['title']
        movie_id = content_df.iloc[i].get('movie_id', None)
        poster_url = fetch_poster(movie_id) if movie_id else None
        recommended.append({'title': title, 'poster': poster_url})
    return recommended

def create_database():
    with sqlite3.connect(DB_PATH) as con:
        c = con.cursor()
        c.execute('''
            CREATE TABLE IF NOT EXISTS usersdata (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                type TEXT NOT NULL CHECK(type IN ('user', 'click')),
                full_name TEXT,
                email TEXT UNIQUE,
                password TEXT,
                actors TEXT,
                directors TEXT,
                clicked_genre TEXT,
                clicked_at TIMESTAMP,
                profile_pic TEXT  
                  
            )
        ''')
        c.execute('''
            CREATE TABLE IF NOT EXISTS ratings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_email TEXT,
                movie_title TEXT,
                rating INTEGER,
                UNIQUE(user_email, movie_title)    
             
                  
            )
        ''')


        con.commit()
 
create_database()

def get_user_ratings(user_email):
    with sqlite3.connect(DB_PATH) as con:
        c = con.cursor()
        c.execute("SELECT movie_title, rating FROM ratings WHERE user_email = ?", (user_email,))
        return c.fetchall()

def recommend_based_on_user_ratings(user_email, content_df, vectors):
    user_ratings = get_user_ratings(user_email)
    if not user_ratings:
        return []

    liked_movies = [movie for movie, rating in user_ratings if rating >= 4]
    if not liked_movies:
        return []

    recommendations = []
    recommended_titles = set()

    for movie in liked_movies:
        if movie not in content_df['title'].values:
            continue
        idx = content_df[content_df['title'] == movie].index[0]
        sim_scores = cosine_similarity([vectors[idx]], vectors).flatten()
        top_indices = sim_scores.argsort()[::-1][1:6]
        for i in top_indices:
            title = content_df.iloc[i]['title']
            if title not in recommended_titles and title not in liked_movies:
                movie_id = content_df.iloc[i].get('movie_id', None)
                poster_url = fetch_poster(movie_id) if movie_id else "https://placehold.co/250x350?text=No+Image"
                recommendations.append({'title': title, 'poster': poster_url})
                recommended_titles.add(title)
            if len(recommendations) >= 5:
                break
        if len(recommendations) >= 5:
            break

    return recommendations[:5]




def recommend_based_on_preferences(user_email, content_df, top_n=5):
    with sqlite3.connect(DB_PATH) as con:
        c = con.cursor()
        c.execute(
            "SELECT clicked_genre, actors, directors FROM usersdata WHERE email = ? AND type = 'user'",
            (user_email,)
        )
        user = c.fetchone()

    if not user:
        return []

    genres = user[0].split(',') if user[0] else []
    actors = user[1].split(',') if user[1] else []
    directors = user[2].split(',') if user[2] else []

    def score(row):
        score = 0

        row_genres = row['genres'] if isinstance(row['genres'], list) else (
            row['genres'].split(',') if isinstance(row['genres'], str) else []
        )
        score += len(set(genres) & set(row_genres))

        row_cast = row['cast'] if isinstance(row['cast'], list) else (
            row['cast'].split(',') if isinstance(row['cast'], str) else []
        )
        score += len(set(actors) & set(row_cast))

        row_crew = row['crew'] if isinstance(row['crew'], list) else (
            row['crew'].split(',') if isinstance(row['crew'], str) else []
        )
        score += len(set(directors) & set(row_crew))

        return score

    content_df['preference_score'] = content_df.apply(score, axis=1)
    filtered_df = content_df[content_df['preference_score'] > 0]
    sorted_df = filtered_df.sort_values(by='preference_score', ascending=False)

    recommendations = []
    for _, row in sorted_df.head(top_n).iterrows():
        movie_id = row.get('movie_id', None)
        poster_url = fetch_poster(movie_id) if movie_id else "https://placehold.co/250x350?text=No+Image"
        recommendations.append({
            'title': row['title'],
            'poster': poster_url
        })

    return recommendations


# --- Existing routes below ---

@app.route('/')
def index():
    return redirect(url_for('login'))

@app.route('/preference_recommendations')
def preference_recommendations():
    if 'user_email' not in session:
        flash("Please login first.", "error")
        return redirect(url_for('login'))

    user_email = session['user_email']
    recommendations = recommend_based_on_preferences(user_email, content_df)

    return render_template('preference_recommendations.html', recommendations=recommendations)


@app.route('/homepage', methods=['GET', 'POST'])
def home():
    if 'user_email' not in session:
        flash("Please login to use the recommendation system.", "error")
        return redirect(url_for('login'))

    recommendations = []
    movie_name = ""

    if request.method == 'POST':
        movie_name = request.form.get('movie', '').strip()
        if not movie_name:
            flash("Please enter a movie title.", "error")
        else:
            recommendations = recommend_content(movie_name, content_df, vectors)
            if not recommendations:
                flash("Movie not found in our database. Please try another title.", "error")

    return render_template('homepage.html', recommendations=recommendations, movie=movie_name)


@app.route('/my_recommendations')
def my_recommendations():
    if 'user_email' not in session:
        flash("Please login first.", "error")
        return redirect(url_for('login'))

    user_email = session['user_email']
    recommendations = recommend_based_on_user_ratings(user_email, content_df, vectors)
    return render_template('my_recommendations.html', recommendations=recommendations)

@app.route('/recommend', methods=['GET', 'POST'])
def recommend():
    if 'user_email' not in session:
        flash("Please login to use the recommendation system.", "error")
        return redirect(url_for('login'))

    recommendations = []
    movie_name = ""

    if request.method == 'POST':
        movie_name = request.form.get('movie', '').strip()
        if not movie_name:
            flash("Please enter a movie title.", "error")
        else:
            recommendations = recommend_content(movie_name, content_df, vectors)
            if not recommendations:
                flash("Movie not found in our database. Please try another title.", "error")

    return render_template('recommend.html', recommendations=recommendations, movie=movie_name)

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email = request.form.get('email', '').strip()
        password = request.form.get('password', '')
        if not email or not password:
            flash("Please fill out both email and password.", "error")
            return redirect(url_for('login'))
        with sqlite3.connect(DB_PATH) as con:
            c = con.cursor()
            c.execute("SELECT password, full_name FROM usersdata WHERE email = ? AND type = 'user'", (email,))
            user = c.fetchone()
            if user and check_password_hash(user[0], password):
                session['user_email'] = email
                session['user_name'] = user[1]
                flash(f"Welcome back, {user[1]}!", "success")
                return redirect(url_for('home'))
            else:
                flash("Invalid email or password.", "error")
    return render_template('login.html')





@app.route('/register', methods=['GET', 'POST'])
def register():
    error = None
    full_name = ''
    email = ''

    if request.method == 'POST':
        full_name = request.form.get('full_name', '').strip()
        email = request.form.get('email', '').strip()
        password = request.form.get('password', '')
        confirm_password = request.form.get('confirm_password', '')

        # 1️⃣ Check for empty fields
        if not full_name or not email or not password or not confirm_password:
            error = "Please fill in all fields."
            return render_template('register.html', error=error, full_name=full_name, email=email)

        # 2️⃣ Validate email format
        if not is_valid_email(email):
            error = "Email is invalid. Please enter a valid email address."
            return render_template('register.html', error=error, full_name=full_name, email=email)

        # 3️⃣ Check if passwords match
        if password != confirm_password:
            error = "Passwords do not match."
            return render_template('register.html', error=error, full_name=full_name, email=email)

        # 4️⃣ Hash password
        hashed_password = generate_password_hash(password)

        try:
            with sqlite3.connect(DB_PATH) as con:
                c = con.cursor()
                c.execute(
                    "INSERT INTO usersdata (type, full_name, email, password) VALUES (?, ?, ?, ?)",
                    ('user', full_name, email, hashed_password)
                )
                con.commit()
            flash("Registration successful! Please log in.", "success")
            return redirect(url_for('login'))
        except sqlite3.IntegrityError:
            error = "Email already registered."
            return render_template('register.html', error=error, full_name=full_name, email=email)

    # ✅ For GET request
    return render_template('register.html', error=error, full_name=full_name, email=email)


@app.route('/preference', methods=['GET', 'POST'])
def preference():
    if 'user_email' not in session:
        flash("Please login first.", "error")
        return redirect(url_for('login'))
    if request.method == 'POST':
        genres = request.form.getlist('genres')
        actors = request.form.get('actors', '').strip()
        directors = request.form.get('directors', '').strip()
        try:
            with sqlite3.connect(DB_PATH) as con:
                c = con.cursor()
                c.execute('''
                    UPDATE usersdata SET
                    actors = ?,
                    directors = ?,
                    clicked_genre = ?
                    WHERE email = ? AND type = 'user'
                ''', (actors, directors, ','.join(genres), session['user_email']))
                con.commit()
            flash("Preferences saved successfully!", "success")
        except Exception:
            flash("Failed to save preferences. Please try again.", "error")
        return redirect(url_for('home'))
    return render_template('preference.html')



@app.route('/rate_movie', methods=['POST'])
def rate_movie():
    if 'user_email' not in session:
        flash("Please login first.", "error")
        return redirect(url_for('login'))

    movie_title = request.form.get('movie_title')
    rating = int(request.form.get('rating', 0))
    if not movie_title or rating == 0:
        flash("Invalid movie or rating.", "error")
        return redirect(url_for('home'))

    user_email = session['user_email']

    try:
        with sqlite3.connect(DB_PATH) as con:
            c = con.cursor()
            # Check if rating exists
            c.execute("SELECT rating FROM ratings WHERE user_email = ? AND movie_title = ?", (user_email, movie_title))
            data = c.fetchone()
            if data:
                # Update rating
                c.execute("UPDATE ratings SET rating = ? WHERE user_email = ? AND movie_title = ?", (rating, user_email, movie_title))
            else:
                # Insert new rating
                c.execute("INSERT INTO ratings (user_email, movie_title, rating) VALUES (?, ?, ?)", (user_email, movie_title, rating))
            con.commit()
        flash(f"Successfully rated {movie_title} with {rating} stars.", "success")
    except Exception as e:
        print(f"Error rating movie: {e}")
        flash("Failed to rate movie.", "error")

    return redirect(url_for('profile'))


@app.route('/clear_ratings', methods=['POST'])
def clear_ratings():
    if 'user_email' not in session:
        flash("Please login first.", "error")
        return redirect(url_for('login'))

    try:
        with sqlite3.connect(DB_PATH) as con:
            c = con.cursor()
            c.execute('DELETE FROM ratings WHERE user_email = ?', (session['user_email'],))
            con.commit()
        flash("All your ratings have been cleared!", "success")
    except Exception as e:
        print(f"Error clearing ratings: {e}")
        flash("Failed to clear ratings.", "error")

    return redirect(url_for('profile'))

@app.route('/delete_rating', methods=['POST'])
def delete_rating():
    if 'user_email' not in session:
        return redirect(url_for('login'))

    email = session['user_email']
    title = request.form.get('movie_title')

    if not title:
        flash("Missing movie title.", "error")
        return redirect(url_for('profile'))

    try:
        with sqlite3.connect(DB_PATH) as con:
            con.execute("DELETE FROM ratings WHERE user_email = ? AND movie_title = ?", (email, title))
            con.commit()
        flash(f"Rating for '{title}' deleted.", "success")
    except Exception as e:
        flash(f"Error deleting rating: {e}", "error")

    return redirect(url_for('profile'))



@app.route('/profile', methods=['GET', 'POST'])
def profile():
    if 'user_email' not in session:
        flash("Please login first.", "error")
        return redirect(url_for('login'))

    user_email = session['user_email']

    if request.method == 'POST':
        full_name = request.form.get('full_name', '').strip()
        actors = request.form.get('actors', '').strip()
        directors = request.form.get('directors', '').strip()
        genres = request.form.get('genres', '').strip()

        try:
            with sqlite3.connect(DB_PATH) as con:
                c = con.cursor()
                c.execute('''
                    UPDATE usersdata SET
                        full_name = ?,
                        actors = ?,
                        directors = ?,
                        clicked_genre = ?
                    WHERE email = ? AND type = "user"
                ''', (full_name, actors, directors, genres, user_email))
                con.commit()
            flash("Profile updated successfully!", "success")
        except Exception as e:
            print(f"Error updating profile: {e}")
            flash("Failed to update profile.", "error")

        return redirect(url_for('profile'))  # Redirect to avoid resubmission

    # GET: fetch data
    with sqlite3.connect(DB_PATH) as con:
        c = con.cursor()
        c.execute('SELECT full_name, actors, directors, clicked_genre, profile_pic FROM usersdata WHERE email = ? AND type = "user"', (user_email,))
        user = c.fetchone()
        c.execute('SELECT movie_title, rating FROM ratings WHERE user_email = ?', (user_email,))
        user_ratings = c.fetchall()

    if not user:
        flash("User not found.", "error")
        return redirect(url_for('home'))

    full_name = user[0]
    actors = user[1]
    directors = user[2]
    genres = user[3].split(',') if user[3] else []
    profile_pic_filename = user[4]

    if profile_pic_filename:
        profile_pic_url = url_for('static', filename='profile_pics/' + profile_pic_filename)
    else:
        profile_pic_url = url_for('static', filename='default_profile.png')

    return render_template(
        'userprofile.html',
        full_name=full_name,
        actors=actors,
        directors=directors,
        genres=genres,
        profile_pic_url=profile_pic_url,
        user_ratings=user_ratings
    )



@app.route('/upload_profile_pic', methods=['POST'])
def upload_profile_pic():
    if 'user_email' not in session:
        flash("Please login first.", "error")
        return redirect(url_for('login'))

    file = request.files.get('profile_pic')
    if file and '.' in file.filename and file.filename.rsplit('.', 1)[1].lower() in {'png', 'jpg', 'jpeg', 'gif'}:
        filename = secure_filename(file.filename)
        # Optionally: prepend email to avoid clashes
        filename = f"{session['user_email']}_{filename}"
        upload_path = os.path.join('static', 'profile_pics')
        os.makedirs(upload_path, exist_ok=True)
        file_path = os.path.join(upload_path, filename)
        file.save(file_path)

        with sqlite3.connect(DB_PATH) as con:
            c = con.cursor()
            c.execute('UPDATE usersdata SET profile_pic = ? WHERE email = ? AND type = "user"', (filename, session['user_email']))
            con.commit()

        flash("Profile picture updated!", "success")
    else:
        flash("Invalid or no file selected.", "error")

    return redirect(url_for('profile'))

   
@app.route('/logout')
def logout():
    session.clear()
    flash("You have been logged out.", "success")
    return redirect(url_for('login'))

@app.route('/contact')
def contact():
    return render_template('contact.html')

@app.route('/about')
def about():
    return render_template('about.html')

if __name__ == '__main__':
    app.run(debug=True)
