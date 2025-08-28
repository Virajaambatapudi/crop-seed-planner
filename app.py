from flask import Flask, render_template, request, redirect, url_for, flash, session,jsonify
from flask_sqlalchemy import SQLAlchemy
from datetime import datetime
import json
from datetime import datetime, timedelta
from flask import request, jsonify
from datetime import datetime

from flask import Flask, request, render_template, jsonify
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input, decode_predictions
import numpy as np
import os
import ssl
import wikipedia
import csv


ssl._create_default_https_context = ssl._create_unverified_context
UPLOAD_FOLDER = 'static/uploaded_images'
wikipedia.set_lang("en")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)


# Load the pre-trained model
model = MobileNetV2(weights='imagenet')


# Initialize Flask app
app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Secret key for session management
app.config['SECRET_KEY'] = 'your_secret_key'  # Change this to a secure key in production
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///db.sqlite'  # SQLite DB
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

# Initialize the database
db = SQLAlchemy(app)

# Database Models
class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password = db.Column(db.String(120), nullable=False)

# Define Crop model
class Crop(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(120), nullable=False)
    planting_date = db.Column(db.Date, nullable=False)
    cycle = db.Column(db.String(120), nullable=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    tasks = db.relationship('Task', backref='crop', cascade="all, delete-orphan")

# Define Task model
class Task(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    task_type = db.Column(db.String(100), nullable=False)  # e.g., "Watering", "Fertilizing"
    due_date = db.Column(db.Date, nullable=False)
    comments = db.Column(db.String(250), nullable=True)
    status = db.Column(db.String(50), default="Pending")  # "Pending", "Done", "Snoozed"
    crop_id = db.Column(db.Integer, db.ForeignKey('crop.id'), nullable=False)

def get_wikipedia_details(query):
    try:
        # Search Wikipedia for the crop or vegetable name and get a summary
        summary = wikipedia.summary(query, sentences=5)
        return summary
    except wikipedia.exceptions.DisambiguationError as e:
        # If there are multiple results, pick the first one
        return wikipedia.summary(e.options[0], sentences=5)
    except wikipedia.exceptions.HTTPTimeoutError:
        return "Request to Wikipedia timed out, please try again later."
    except wikipedia.exceptions.RedirectError:
        return "Redirect error occurred while fetching Wikipedia data."
    except wikipedia.exceptions.PageError:
        return "No Wikipedia page found for this crop or vegetable."
    except Exception as e:
        return f"Error occurred: {str(e)}"
    

# Routes

@app.route('/')
def home():
    return redirect(url_for('login'))

@app.route('/historical_data', methods=['GET'])
def get_historical_data():
    csv_file_path = 'raw_data.csv'
    commodity_name = request.args.get('commodity')

    if not commodity_name:
        return jsonify({"error": "Commodity name is required."}), 400

    data = get_historical_data_by_commodity(csv_file_path, commodity_name)
    return jsonify({"commodity": commodity_name, "data": data})


@app.route('/analyze')
def analyzer():
    return render_template('analyzer.html')


@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400

    file = request.files['file']

    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400

    # Save the uploaded file
    file_path = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
    file.save(file_path)

    # Preprocess the uploaded image
    img = image.load_img(file_path, target_size=(224, 224))
    x = image.img_to_array(img)
    x = np.expand_dims(x, axis=0)
    x = preprocess_input(x)

    # Make predictions
    preds = model.predict(x)
    decoded_preds = decode_predictions(preds, top=3)[0]

    # Prepare predictions with only the first label
    predictions = [{'label': decoded_preds[0][1], 'confidence': f'{decoded_preds[0][2] * 100:.2f}%'}]

    # Get Wikipedia details for the predicted label
    crop_name = decoded_preds[0][1]  # Get the label of the first prediction
    wikipedia_details = get_wikipedia_details(crop_name)

    return jsonify({
        'predictions': predictions,
        'uploaded_image': file_path,
        'wikipedia_details': wikipedia_details
    })

def get_historical_data_by_commodity(csv_file_path, commodity_name):
    """
    Reads a CSV file and filters data by the specified commodity name.

    Args:
        csv_file_path (str): Path to the CSV file.
        commodity_name (str): Commodity name to filter by.

    Returns:
        list[dict]: A list of dictionaries containing filtered data rows.
    """
    filtered_data = []

    try:
        with open(csv_file_path, mode='r', encoding='utf-8-sig') as csv_file:
            reader = csv.DictReader(csv_file)
            for row in reader:
                # Check if the commodity matches (case-insensitive)
                # print(row['Commodity'].strip().lower() , commodity_name.strip().lower())
                if commodity_name.strip().lower() in row['Commodity'].strip().lower():
                    filtered_data.append(row)
    except FileNotFoundError:
        print(f"Error: File '{csv_file_path}' not found.")
    except Exception as e:
        print(f"An error occurred: {e}")

    return filtered_data


# Example Usage
# csv_file_path = 'path_to_your_file.csv'
# commodity_name = 'Artichokes'
# data = get_historical_data_by_commodity(csv_file_path, commodity_name)

# # Display Results
# for row in data:
#     print(row)

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email = request.form['email']
        password = request.form['password']
        user = User.query.filter_by(email=email).first()
        if user and user.password == password:
            session['user_id'] = user.id  # Store user_id in session
            flash("Login successful!", "success")
            return redirect(url_for('dashboard', user_id=user.id))
        else:
            flash("Invalid credentials, please try again.", "danger")
    return render_template('login.html')

@app.route('/logout')
def logout():
    session.pop('user_id', None)  # Remove user_id from session
    flash("You have been logged out.", "info")
    return redirect(url_for('login'))

@app.route('/dashboard/<int:user_id>')
def dashboard(user_id):
    if 'user_id' not in session or session['user_id'] != user_id:
        flash("Please log in to access the dashboard.", "danger")
        return redirect(url_for('login'))
    
    # Get crops and tasks for the logged-in user
    crops = Crop.query.filter_by(user_id=user_id).all()
    tasks = Task.query.filter_by(crop_id=crops[0].id).all() if crops else []
    return render_template('dashboard.html', crops=crops, tasks=tasks)

@app.route('/add_crop', methods=['GET', 'POST'])
def add_crop():
    if request.method == 'POST':
        crop_name = request.form['crop_name']
        planting_date = datetime.strptime(request.form['planting_date'], '%Y-%m-%d')
        crop_cycle = request.form['crop_cycle']  # Get cycle value as an integer
        new_crop = Crop(name=crop_name, planting_date=planting_date, cycle=crop_cycle, user_id=session['user_id'])
        
        db.session.add(new_crop)
        db.session.commit()
        create_tasks_for_crop(new_crop.id)
        flash("New crop added successfully!", "success")
        return redirect(url_for('dashboard', user_id=session['user_id']))
    
    return render_template('add_crop.html')

# Route to edit an existing crop
@app.route('/edit_crop/<int:crop_id>', methods=['POST'])
def edit_crop(crop_id):
    crop = Crop.query.get_or_404(crop_id)
    crop.name = request.form['crop_name']
    crop.planting_date = datetime.strptime(request.form['planting_date'], '%Y-%m-%d')
    crop.cycle = request.form['crop_cycle']  # Ensure cycle value is an integer
    
    db.session.commit()
    flash("Crop updated successfully!", "success")
    return redirect(url_for('dashboard', user_id=session['user_id']))

@app.route('/update_task/<int:task_id>', methods=['POST'])
def update_task(task_id):
    data = request.json
    task = Task.query.get(task_id)
    if task:
        task.task_type = data.get('task_type', task.task_type)
        task.due_date = datetime.strptime(data.get('due_date'), '%Y-%m-%d').date()
        task.comments = data.get('description', task.comments)
        
        db.session.commit()
        return jsonify({'success': True})
    else:
        return jsonify({'success': False, 'error': 'Task not found'})
def load_task_template():
    """Reads task templates from 'task-template.json' file in the file system."""
    try:
        with open('task-template.json', 'r') as file:
            task_templates = json.load(file)
        return task_templates
    except FileNotFoundError:
        raise FileNotFoundError("The task-template.json file was not found.")
    except json.JSONDecodeError:
        raise ValueError("The task-template.json file contains invalid JSON.")

def create_tasks_for_crop(crop_id):
    """
    Create Task objects for each task in the specified crop and save them to the database.
    
    Parameters:
        crop_id (int): The ID of the crop in the database.
    """
    # Load task templates from file
    task_templates = load_task_template()
    
    # Retrieve crop object and planting date
    crop = Crop.query.get(crop_id)
    if not crop:
        raise ValueError(f"Crop with ID '{crop_id}' not found in the database.")
    planting_date = crop.planting_date

    # Find task template for the specified crop name
    crop_tasks = next((c for c in task_templates if c["cycle"].lower() == crop.cycle.lower()), None)
    if not crop_tasks:
        raise ValueError(f"Task template for crop '{crop.cycle}' not found in task-template.json.")

    # Create Task objects for each task in the crop template
    for task_data in crop_tasks["tasks"]:
        
        due_date = planting_date + timedelta(days=task_data["cycle_days"])
        
        task = Task(
            task_type=task_data["task_type"],
            due_date=due_date,
            comments=f"Scheduled {task_data['task_type']} task for {crop.name}.",
            status="Pending",
            crop_id=crop_id
        )
        
        # Add task to session
        db.session.add(task)
    
    # Commit all tasks to the database
    db.session.commit()

# Route to delete a crop
@app.route('/delete_crop/<int:crop_id>', methods=['POST'])
def delete_crop(crop_id):
    crop = Crop.query.get_or_404(crop_id)
    db.session.delete(crop)
    db.session.commit()
    flash("Crop deleted successfully!", "success")
    return redirect(url_for('dashboard', user_id=session['user_id']))

@app.route('/task_details/<int:task_id>', methods=['GET', 'POST'])
def task_details(task_id):
    task = Task.query.get(task_id)
    if not task:
        flash("Task not found.", "danger")
        return redirect(url_for('dashboard', user_id=session['user_id']))

    if request.method == 'POST':
        action = request.form['action']
        if action == 'mark_done':
            task.status = 'Done'
        elif action == 'snooze':
            task.status = 'Snoozed'
        elif action == 'delete':
            db.session.delete(task)
        db.session.commit()
        flash(f"Task {action} successfully!", "success")
        return redirect(url_for('dashboard', user_id=session['user_id']))

    return render_template('task_details.html', task=task)

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        email = request.form['email']
        password = request.form['password']
        existing_user = User.query.filter_by(email=email).first()
        if existing_user:
            flash("Email already registered.", "danger")
        else:
            new_user = User(email=email, password=password)
            db.session.add(new_user)
            db.session.commit()
            flash("Registration successful! Please log in.", "success")
            return redirect(url_for('login'))
    return render_template('register.html')

# Create the necessary tables if they don't exist
with app.app_context():
    db.create_all()

# Route to add a new task
@app.route('/add_task/<int:crop_id>', methods=['POST'])
def add_task(crop_id):
    task_type = request.form['task_type']
    due_date = datetime.strptime(request.form['due_date'], '%Y-%m-%d')
    comments = request.form.get('comments', '')
    new_task = Task(task_type=task_type, due_date=due_date, comments=comments, crop_id=crop_id)
    
    db.session.add(new_task)
    db.session.commit()
    flash("New task added successfully!", "success")
    return redirect(url_for('dashboard', user_id=session['user_id']))

# Route to mark task as done
@app.route('/mark_task_done/<int:task_id>', methods=['POST'])
def mark_task_done(task_id):
    task = Task.query.get_or_404(task_id)
    task.status = "Done"
    db.session.commit()
    flash("Task marked as done!", "success")
    return redirect(url_for('dashboard', user_id=session['user_id']))

# Route to snooze a task
@app.route('/snooze_task/<int:task_id>', methods=['POST'])
def snooze_task(task_id):
    task = Task.query.get_or_404(task_id)
    task.status = "Snoozed"
    db.session.commit()
    flash("Task snoozed!", "success")
    return redirect(url_for('dashboard', user_id=session['user_id']))

# Route to delete a task
@app.route('/delete_task/<int:task_id>', methods=['POST'])
def delete_task(task_id):
    task = Task.query.get_or_404(task_id)
    db.session.delete(task)
    db.session.commit()
    flash("Task deleted successfully!", "success")
    return redirect(url_for('dashboard', user_id=session['user_id']))
if __name__ == '__main__':
    app.run(debug=True)
