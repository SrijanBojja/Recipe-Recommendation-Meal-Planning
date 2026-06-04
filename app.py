# ============================================================
# PERSONALIZED NUTRITION AND MEAL PLANNING SYSTEM
# Using Machine Learning
# ============================================================
# This is a Streamlit-based web application that provides
# personalized meal plans using ML algorithms like
# Decision Tree, KNN, and Random Forest.
# ============================================================

# ----- Import all required libraries -----
import streamlit as st
import pandas as pd
import numpy as np
import random
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import LabelEncoder

# ============================================================
# PAGE CONFIGURATION
# ============================================================
st.set_page_config(
    page_title="NutriPlan - Meal Planning System",
    page_icon="🥗",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# CUSTOM CSS STYLING
# ============================================================
def apply_custom_css():
    """Apply custom CSS to make the app look clean and attractive."""
    st.markdown("""
    <style>
        /* ----- Main background and font ----- */
        .main {
            background-color: #f8f9fa;
        }

        /* ----- Sidebar styling ----- */
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #2e7d32, #1b5e20);
        }
        [data-testid="stSidebar"] * {
            color: white !important;
        }
        [data-testid="stSidebar"] .stRadio label {
            font-size: 16px;
            padding: 5px 0;
        }

        /* ----- Card styling for meal plan ----- */
        .meal-card {
            background: white;
            border-radius: 12px;
            padding: 20px;
            margin: 10px 0;
            box-shadow: 0 2px 8px rgba(0,0,0,0.1);
            border-left: 5px solid #4caf50;
        }
        .meal-card h4 {
            color: #2e7d32;
            margin-bottom: 10px;
        }

        /* ----- BMI result card ----- */
        .bmi-card {
            background: linear-gradient(135deg, #e8f5e9, #c8e6c9);
            border-radius: 15px;
            padding: 25px;
            text-align: center;
            margin: 15px 0;
        }
        .bmi-value {
            font-size: 48px;
            font-weight: bold;
            color: #2e7d32;
        }
        .bmi-category {
            font-size: 22px;
            color: #388e3c;
            margin-top: 5px;
        }

        /* ----- Stats card ----- */
        .stat-card {
            background: white;
            border-radius: 12px;
            padding: 20px;
            text-align: center;
            box-shadow: 0 2px 8px rgba(0,0,0,0.08);
        }
        .stat-number {
            font-size: 36px;
            font-weight: bold;
            color: #2e7d32;
        }
        .stat-label {
            font-size: 14px;
            color: #666;
            margin-top: 5px;
        }

        /* ----- Header styling ----- */
        .page-header {
            background: linear-gradient(135deg, #4caf50, #2e7d32);
            color: white;
            padding: 20px 30px;
            border-radius: 12px;
            margin-bottom: 25px;
        }
        .page-header h2 {
            color: white;
            margin: 0;
        }
        .page-header p {
            color: #c8e6c9;
            margin: 5px 0 0 0;
        }

        /* ----- Recommendation box ----- */
        .recommendation-box {
            background: #fff3e0;
            border-left: 5px solid #ff9800;
            padding: 15px 20px;
            border-radius: 8px;
            margin: 10px 0;
        }

        /* ----- Day header in meal plan ----- */
        .day-header {
            background: linear-gradient(90deg, #4caf50, #81c784);
            color: white;
            padding: 10px 20px;
            border-radius: 8px;
            font-size: 18px;
            font-weight: bold;
            margin: 15px 0 5px 0;
        }
    </style>
    """, unsafe_allow_html=True)


# ============================================================
# SAMPLE FOOD DATASET
# ============================================================
def get_sample_food_data():
    """
    Returns a sample food dataset as a Pandas DataFrame.
    This acts as our built-in food database.
    """
    food_data = {
        'Food Name': [
            'Oatmeal', 'Boiled Eggs', 'Greek Yogurt', 'Banana',
            'Grilled Chicken', 'Brown Rice', 'Mixed Vegetables', 'Dal (Lentils)',
            'Chapati', 'Paneer Tikka', 'Apple', 'Salad',
            'Fish Curry', 'Milk', 'Almonds', 'Idli',
            'Dosa', 'Poha', 'Upma', 'Fruit Smoothie',
            'Chicken Biryani', 'Vegetable Pulao', 'Curd Rice', 'Sprouts Salad',
            'Egg Omelette', 'Toast with Peanut Butter', 'Khichdi', 'Roti with Sabzi',
            'Moong Dal Soup', 'Grilled Fish'
        ],
        'Food Category': [
            'Grain', 'Protein', 'Dairy', 'Fruit',
            'Protein', 'Grain', 'Vegetable', 'Protein',
            'Grain', 'Protein', 'Fruit', 'Vegetable',
            'Protein', 'Dairy', 'Nuts', 'Grain',
            'Grain', 'Grain', 'Grain', 'Beverage',
            'Grain', 'Grain', 'Grain', 'Vegetable',
            'Protein', 'Grain', 'Grain', 'Grain',
            'Protein', 'Protein'
        ],
        'Calories': [
            150, 155, 100, 105,
            250, 215, 80, 180,
            120, 260, 95, 50,
            220, 150, 160, 80,
            130, 110, 120, 180,
            400, 280, 200, 90,
            170, 250, 200, 230,
            100, 200
        ]
    }
    return pd.DataFrame(food_data)


# ============================================================
# SAMPLE TRAINING DATA FOR ML MODEL
# ============================================================
def get_training_data():
    """
    Creates a sample training dataset for our ML model.
    Features: BMI, Daily Calorie Goal, Age
    Target: Recommended meal category (Low/Medium/High calorie meals)
    """
    # Generate sample training data
    np.random.seed(42)
    num_samples = 200

    # Create features
    bmi_values = np.random.uniform(15, 40, num_samples)
    calorie_goals = np.random.randint(1200, 3000, num_samples)
    ages = np.random.randint(15, 65, num_samples)

    # Create target labels based on simple rules
    # This simulates what a nutritionist might recommend
    labels = []
    for i in range(num_samples):
        bmi = bmi_values[i]
        cal = calorie_goals[i]

        if bmi < 18.5:
            # Underweight - recommend high calorie meals
            if cal > 2000:
                labels.append('High Calorie')
            else:
                labels.append('Medium Calorie')
        elif 18.5 <= bmi <= 24.9:
            # Normal weight - recommend medium calorie meals
            if cal > 2200:
                labels.append('High Calorie')
            elif cal < 1500:
                labels.append('Low Calorie')
            else:
                labels.append('Medium Calorie')
        elif 25 <= bmi <= 29.9:
            # Overweight - recommend low to medium calorie meals
            if cal < 1800:
                labels.append('Low Calorie')
            else:
                labels.append('Medium Calorie')
        else:
            # Obese - recommend low calorie meals
            labels.append('Low Calorie')

    # Create DataFrame
    training_data = pd.DataFrame({
        'BMI': bmi_values,
        'Calorie_Goal': calorie_goals,
        'Age': ages,
        'Meal_Category': labels
    })

    return training_data


# ============================================================
# MACHINE LEARNING MODEL TRAINING
# ============================================================
@st.cache_resource
def train_ml_models():
    """
    Train three ML models:
    1. Decision Tree Classifier
    2. K-Nearest Neighbors (KNN)
    3. Random Forest Classifier

    Returns trained models and their accuracy scores.
    """
    # Get training data
    data = get_training_data()

    # Separate features (X) and target (y)
    X = data[['BMI', 'Calorie_Goal', 'Age']]
    y = data['Meal_Category']

    # Encode the target labels (convert text to numbers)
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    # Split data into training and testing sets (80% train, 20% test)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.2, random_state=42
    )

    # ----- Model 1: Decision Tree -----
    decision_tree = DecisionTreeClassifier(random_state=42, max_depth=5)
    decision_tree.fit(X_train, y_train)
    dt_accuracy = accuracy_score(y_test, decision_tree.predict(X_test))

    # ----- Model 2: KNN (K=5) -----
    knn_model = KNeighborsClassifier(n_neighbors=5)
    knn_model.fit(X_train, y_train)
    knn_accuracy = accuracy_score(y_test, knn_model.predict(X_test))

    # ----- Model 3: Random Forest -----
    random_forest = RandomForestClassifier(n_estimators=50, random_state=42)
    random_forest.fit(X_train, y_train)
    rf_accuracy = accuracy_score(y_test, random_forest.predict(X_test))

    # Store all models and info in a dictionary
    models = {
        'Decision Tree': {
            'model': decision_tree,
            'accuracy': dt_accuracy
        },
        'KNN': {
            'model': knn_model,
            'accuracy': knn_accuracy
        },
        'Random Forest': {
            'model': random_forest,
            'accuracy': rf_accuracy
        },
        'label_encoder': label_encoder,
        'training_data': data
    }

    return models


def predict_meal_category(models, bmi, calorie_goal, age, algorithm='Random Forest'):
    """
    Use the selected ML model to predict the recommended meal category.
    Input: BMI, Calorie Goal, Age
    Output: Predicted meal category (Low/Medium/High Calorie)
    """
    # Prepare input data as a DataFrame (same format as training data)
    input_data = pd.DataFrame({
        'BMI': [bmi],
        'Calorie_Goal': [calorie_goal],
        'Age': [age]
    })

    # Get the selected model
    model = models[algorithm]['model']
    label_encoder = models['label_encoder']

    # Make prediction
    prediction_encoded = model.predict(input_data)
    prediction = label_encoder.inverse_transform(prediction_encoded)

    return prediction[0]


# ============================================================
# BMI CALCULATION FUNCTION
# ============================================================
def calculate_bmi(weight, height_cm):
    """
    Calculate BMI using the formula:
    BMI = weight (kg) / height (m)^2
    """
    height_m = height_cm / 100  # Convert cm to meters
    bmi = weight / (height_m ** 2)
    return round(bmi, 2)


def get_bmi_category(bmi):
    """Categorize the BMI value into a health category."""
    if bmi < 18.5:
        return "Underweight"
    elif 18.5 <= bmi <= 24.9:
        return "Normal Weight"
    elif 25.0 <= bmi <= 29.9:
        return "Overweight"
    else:
        return "Obese"


def get_bmi_color(category):
    """Return a color code based on BMI category."""
    colors = {
        "Underweight": "#2196f3",    # Blue
        "Normal Weight": "#4caf50",  # Green
        "Overweight": "#ff9800",     # Orange
        "Obese": "#f44336"           # Red
    }
    return colors.get(category, "#666")


# ============================================================
# MEAL PLAN GENERATION
# ============================================================
def generate_weekly_meal_plan(food_df, predicted_category, calorie_goal):
    """
    Generate a 7-day meal plan based on the ML prediction.
    Meals are selected to match the predicted calorie category.
    """
    # Classify foods into calorie categories
    food_df = food_df.copy()
    food_df['Calorie_Class'] = food_df['Calories'].apply(
        lambda x: 'Low Calorie' if x <= 150 else ('Medium Calorie' if x <= 300 else 'High Calorie')
    )

    # Filter foods based on the predicted category
    if predicted_category == 'Low Calorie':
        # Focus on low and some medium calorie foods
        preferred_foods = food_df[food_df['Calories'] <= 200]
        secondary_foods = food_df[food_df['Calories'] <= 300]
    elif predicted_category == 'Medium Calorie':
        # Mix of all foods
        preferred_foods = food_df[food_df['Calories'] <= 300]
        secondary_foods = food_df
    else:
        # Include higher calorie options
        preferred_foods = food_df[food_df['Calories'] >= 100]
        secondary_foods = food_df

    # Fallback if not enough foods
    if len(preferred_foods) < 3:
        preferred_foods = food_df
    if len(secondary_foods) < 3:
        secondary_foods = food_df

    days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    meal_plan = {}

    for day in days:
        # Select breakfast, lunch, dinner
        breakfast = preferred_foods.sample(1).iloc[0]
        lunch = secondary_foods.sample(1).iloc[0]
        dinner = preferred_foods.sample(1).iloc[0]

        total_calories = breakfast['Calories'] + lunch['Calories'] + dinner['Calories']

        meal_plan[day] = {
            'Breakfast': {'name': breakfast['Food Name'], 'calories': breakfast['Calories'], 'category': breakfast['Food Category']},
            'Lunch': {'name': lunch['Food Name'], 'calories': lunch['Calories'], 'category': lunch['Food Category']},
            'Dinner': {'name': dinner['Food Name'], 'calories': dinner['Calories'], 'category': dinner['Food Category']},
            'Total Calories': total_calories
        }

    return meal_plan


# ============================================================
# PAGE FUNCTIONS
# ============================================================

def show_home_page():
    """Display the Home Page with a welcome message and overview."""
    # Page header
    st.markdown("""
    <div class="page-header">
        <h2>🥗 NutriPlan - Personalized Nutrition & Meal Planning</h2>
        <p>Your AI-powered companion for healthy eating and smart meal planning</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Welcome to NutriPlan! 👋")
    st.write("""
    This application uses **Machine Learning** to provide personalized meal recommendations
    based on your body metrics and dietary preferences. It helps you plan healthy meals
    for the entire week!
    """)

    # Feature overview in columns
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div class="stat-card">
            <div style="font-size:40px;">👤</div>
            <div class="stat-label" style="font-size:16px; font-weight:bold; color:#333;">User Profile</div>
            <div class="stat-label">Set up your personal details and dietary preferences</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="stat-card">
            <div style="font-size:40px;">🤖</div>
            <div class="stat-label" style="font-size:16px; font-weight:bold; color:#333;">ML Predictions</div>
            <div class="stat-label">Get AI-powered meal category recommendations</div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="stat-card">
            <div style="font-size:40px;">📊</div>
            <div class="stat-label" style="font-size:16px; font-weight:bold; color:#333;">Analytics</div>
            <div class="stat-label">View detailed nutrition analytics and charts</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    # How to use section
    st.markdown("### 📝 How to Use This App")
    st.markdown("""
    1. **Set Up Profile** → Enter your name, age, height, weight, and calorie goal
    2. **Check BMI** → Calculate your Body Mass Index
    3. **Explore Foods** → View and add foods to the database
    4. **Generate Meal Plan** → Get a personalized 7-day meal plan using ML
    5. **Get Recommendations** → Receive nutrition advice based on your BMI
    6. **View Analytics** → Check your weekly calorie stats and charts
    """)

    st.markdown("---")

    # ML models info
    st.markdown("### 🧠 Machine Learning Models Used")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.info("🌳 **Decision Tree**\nClassifies meal categories using tree-based decisions")
    with col2:
        st.info("🔍 **K-Nearest Neighbors**\nFinds similar users to recommend meals")
    with col3:
        st.info("🌲 **Random Forest**\nUses multiple trees for better accuracy")


def show_user_profile():
    """Display User Profile page with input form."""
    st.markdown("""
    <div class="page-header">
        <h2>👤 User Profile</h2>
        <p>Enter your personal details to get personalized recommendations</p>
    </div>
    """, unsafe_allow_html=True)

    # Create input form
    with st.form("profile_form"):
        st.markdown("#### Enter Your Details")

        col1, col2 = st.columns(2)

        with col1:
            name = st.text_input("📛 Name", value=st.session_state.get('user_name', ''))
            age = st.number_input("🎂 Age", min_value=10, max_value=100,
                                  value=st.session_state.get('user_age', 25))
            gender = st.selectbox("⚧ Gender", ["Male", "Female", "Other"],
                                  index=["Male", "Female", "Other"].index(
                                      st.session_state.get('user_gender', 'Male')))

        with col2:
            height = st.number_input("📏 Height (cm)", min_value=100.0, max_value=250.0,
                                     value=float(st.session_state.get('user_height', 170.0)))
            weight = st.number_input("⚖️ Weight (kg)", min_value=30.0, max_value=200.0,
                                     value=float(st.session_state.get('user_weight', 70.0)))
            calorie_goal = st.number_input("🔥 Daily Calorie Goal", min_value=1000, max_value=4000,
                                           value=st.session_state.get('user_calorie_goal', 2000))

        # Food preference input
        food_preference = st.selectbox("🍽️ Food Preference",
                                       ["Vegetarian", "Non-Vegetarian", "Both"],
                                       index=["Vegetarian", "Non-Vegetarian", "Both"].index(
                                           st.session_state.get('user_food_pref', 'Both')))

        # Submit button
        submitted = st.form_submit_button("💾 Save Profile", use_container_width=True)

        if submitted:
            if name.strip() == "":
                st.error("Please enter your name!")
            else:
                # Save to session state
                st.session_state['user_name'] = name
                st.session_state['user_age'] = age
                st.session_state['user_gender'] = gender
                st.session_state['user_height'] = height
                st.session_state['user_weight'] = weight
                st.session_state['user_calorie_goal'] = calorie_goal
                st.session_state['user_food_pref'] = food_preference
                st.session_state['profile_created'] = True
                st.success(f"✅ Profile saved successfully for {name}!")

    # Display saved profile
    if st.session_state.get('profile_created', False):
        st.markdown("---")
        st.markdown("### 📋 Your Saved Profile")

        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown(f"""
            <div class="stat-card">
                <div class="stat-number">{st.session_state.get('user_name', 'N/A')}</div>
                <div class="stat-label">Name</div>
            </div>
            """, unsafe_allow_html=True)
        with col2:
            st.markdown(f"""
            <div class="stat-card">
                <div class="stat-number">{st.session_state.get('user_age', 0)}</div>
                <div class="stat-label">Age</div>
            </div>
            """, unsafe_allow_html=True)
        with col3:
            st.markdown(f"""
            <div class="stat-card">
                <div class="stat-number">{st.session_state.get('user_calorie_goal', 0)}</div>
                <div class="stat-label">Daily Calorie Goal</div>
            </div>
            """, unsafe_allow_html=True)

        # Show all details in a table
        profile_data = {
            'Field': ['Name', 'Age', 'Gender', 'Height (cm)', 'Weight (kg)',
                       'Daily Calorie Goal', 'Food Preference'],
            'Value': [
                st.session_state.get('user_name', ''),
                st.session_state.get('user_age', ''),
                st.session_state.get('user_gender', ''),
                st.session_state.get('user_height', ''),
                st.session_state.get('user_weight', ''),
                st.session_state.get('user_calorie_goal', ''),
                st.session_state.get('user_food_pref', '')
            ]
        }
        st.table(pd.DataFrame(profile_data))


def show_bmi_calculator():
    """Display BMI Calculator page."""
    st.markdown("""
    <div class="page-header">
        <h2>⚖️ BMI Calculator</h2>
        <p>Calculate your Body Mass Index and know your health category</p>
    </div>
    """, unsafe_allow_html=True)

    # Check if profile exists
    if not st.session_state.get('profile_created', False):
        st.warning("⚠️ Please create your profile first in the User Profile page!")
        return

    # Get values from profile
    weight = st.session_state.get('user_weight', 70.0)
    height = st.session_state.get('user_height', 170.0)
    name = st.session_state.get('user_name', 'User')

    # Calculate BMI
    bmi = calculate_bmi(weight, height)
    category = get_bmi_category(bmi)
    color = get_bmi_color(category)

    # Store BMI in session
    st.session_state['user_bmi'] = bmi
    st.session_state['bmi_category'] = category

    # Display BMI result
    st.markdown(f"""
    <div class="bmi-card">
        <p style="font-size:18px; color:#555;">Hello {name}, your BMI is:</p>
        <div class="bmi-value" style="color:{color};">{bmi}</div>
        <div class="bmi-category" style="color:{color};">{category}</div>
    </div>
    """, unsafe_allow_html=True)

    # BMI Scale visualization
    st.markdown("### 📊 BMI Scale")

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown("""
        <div style="background:#2196f3; color:white; padding:15px; border-radius:8px; text-align:center;">
            <b>Underweight</b><br>Below 18.5
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown("""
        <div style="background:#4caf50; color:white; padding:15px; border-radius:8px; text-align:center;">
            <b>Normal</b><br>18.5 - 24.9
        </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown("""
        <div style="background:#ff9800; color:white; padding:15px; border-radius:8px; text-align:center;">
            <b>Overweight</b><br>25.0 - 29.9
        </div>
        """, unsafe_allow_html=True)
    with col4:
        st.markdown("""
        <div style="background:#f44336; color:white; padding:15px; border-radius:8px; text-align:center;">
            <b>Obese</b><br>30.0 and above
        </div>
        """, unsafe_allow_html=True)

    # BMI Formula explanation
    st.markdown("---")
    st.markdown("### 📐 BMI Formula")
    st.latex(r"BMI = \frac{Weight \; (kg)}{Height \; (m)^2}")
    st.markdown(f"""
    **Your Calculation:**
    - Weight: {weight} kg
    - Height: {height} cm = {height/100:.2f} m
    - BMI = {weight} / ({height/100:.2f})² = **{bmi}**
    """)


def show_food_database():
    """Display Food Database page with options to view and add foods."""
    st.markdown("""
    <div class="page-header">
        <h2>🍎 Food Database</h2>
        <p>View and manage your food items with calorie information</p>
    </div>
    """, unsafe_allow_html=True)

    # Initialize food database in session state
    if 'food_database' not in st.session_state:
        st.session_state['food_database'] = get_sample_food_data()

    food_df = st.session_state['food_database']

    # Two tabs: View and Add
    tab1, tab2 = st.tabs(["📋 View Foods", "➕ Add New Food"])

    with tab1:
        st.markdown(f"**Total Foods in Database: {len(food_df)}**")

        # Filter by category
        categories = ['All'] + sorted(food_df['Food Category'].unique().tolist())
        selected_category = st.selectbox("Filter by Category:", categories)

        if selected_category != 'All':
            filtered_df = food_df[food_df['Food Category'] == selected_category]
        else:
            filtered_df = food_df

        # Add calorie classification column
        display_df = filtered_df.copy()
        display_df['Calorie Level'] = display_df['Calories'].apply(
            lambda x: '🟢 Low' if x <= 150 else ('🟡 Medium' if x <= 300 else '🔴 High')
        )

        # Display as a styled table
        st.dataframe(display_df, use_container_width=True, hide_index=True)

        # Quick stats
        st.markdown("### 📊 Food Database Statistics")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Average Calories", f"{food_df['Calories'].mean():.0f} cal")
        with col2:
            st.metric("Lowest Calorie Food", f"{food_df['Calories'].min()} cal")
        with col3:
            st.metric("Highest Calorie Food", f"{food_df['Calories'].max()} cal")

    with tab2:
        st.markdown("#### Add a New Food Item")
        with st.form("add_food_form"):
            new_food_name = st.text_input("Food Name")
            new_food_category = st.selectbox("Food Category",
                                              ["Grain", "Protein", "Dairy", "Fruit",
                                               "Vegetable", "Nuts", "Beverage", "Other"])
            new_food_calories = st.number_input("Calories", min_value=10, max_value=2000, value=150)

            add_btn = st.form_submit_button("➕ Add Food", use_container_width=True)

            if add_btn:
                if new_food_name.strip() == "":
                    st.error("Please enter a food name!")
                else:
                    # Create new row and add to dataframe
                    new_row = pd.DataFrame({
                        'Food Name': [new_food_name],
                        'Food Category': [new_food_category],
                        'Calories': [new_food_calories]
                    })
                    st.session_state['food_database'] = pd.concat(
                        [st.session_state['food_database'], new_row], ignore_index=True
                    )
                    st.success(f"✅ '{new_food_name}' added successfully! ({new_food_calories} cal)")


def show_meal_plan_generator():
    """Display Meal Plan Generator page using ML predictions."""
    st.markdown("""
    <div class="page-header">
        <h2>🗓️ Weekly Meal Plan Generator</h2>
        <p>Generate a personalized 7-day meal plan using Machine Learning</p>
    </div>
    """, unsafe_allow_html=True)

    # Check prerequisites
    if not st.session_state.get('profile_created', False):
        st.warning("⚠️ Please create your profile first!")
        return
    if not st.session_state.get('user_bmi'):
        st.warning("⚠️ Please calculate your BMI first!")
        return

    # Get user data
    bmi = st.session_state['user_bmi']
    calorie_goal = st.session_state['user_calorie_goal']
    age = st.session_state['user_age']

    # Algorithm selection
    st.markdown("### 🤖 Select ML Algorithm")
    algorithm = st.selectbox(
        "Choose the algorithm for prediction:",
        ["Random Forest", "Decision Tree", "KNN"]
    )

    # Train models
    models = train_ml_models()

    # Show model accuracy
    accuracy = models[algorithm]['accuracy']
    st.info(f"📊 **{algorithm}** model accuracy: **{accuracy*100:.1f}%**")

    # Generate button
    if st.button("🚀 Generate Meal Plan", use_container_width=True):
        # Make ML prediction
        predicted_category = predict_meal_category(models, bmi, calorie_goal, age, algorithm)

        # Store prediction
        st.session_state['predicted_category'] = predicted_category
        st.session_state['selected_algorithm'] = algorithm

        # Get food database
        food_df = st.session_state.get('food_database', get_sample_food_data())

        # Generate the meal plan
        meal_plan = generate_weekly_meal_plan(food_df, predicted_category, calorie_goal)
        st.session_state['meal_plan'] = meal_plan

        st.success("✅ Meal plan generated successfully!")

    # Display the meal plan if it exists
    if 'meal_plan' in st.session_state:
        predicted_category = st.session_state.get('predicted_category', 'N/A')
        selected_algo = st.session_state.get('selected_algorithm', 'N/A')

        st.markdown("---")
        st.markdown(f"### 📋 ML Prediction Result")
        st.markdown(f"""
        <div class="recommendation-box">
            <b>Algorithm Used:</b> {selected_algo}<br>
            <b>Your BMI:</b> {bmi} ({st.session_state.get('bmi_category', 'N/A')})<br>
            <b>Calorie Goal:</b> {calorie_goal} cal/day<br>
            <b>Predicted Meal Category:</b> <span style="color:#2e7d32; font-weight:bold;">{predicted_category}</span>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("### 🗓️ Your Weekly Meal Plan")

        meal_plan = st.session_state['meal_plan']
        days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

        for day in days:
            day_data = meal_plan[day]
            st.markdown(f"""
            <div class="day-header">📅 {day}</div>
            """, unsafe_allow_html=True)

            col1, col2, col3 = st.columns(3)

            with col1:
                st.markdown(f"""
                <div class="meal-card">
                    <h4>🌅 Breakfast</h4>
                    <b>{day_data['Breakfast']['name']}</b><br>
                    <span style="color:#666;">Category: {day_data['Breakfast']['category']}</span><br>
                    <span style="color:#2e7d32; font-weight:bold;">{day_data['Breakfast']['calories']} cal</span>
                </div>
                """, unsafe_allow_html=True)

            with col2:
                st.markdown(f"""
                <div class="meal-card">
                    <h4>☀️ Lunch</h4>
                    <b>{day_data['Lunch']['name']}</b><br>
                    <span style="color:#666;">Category: {day_data['Lunch']['category']}</span><br>
                    <span style="color:#2e7d32; font-weight:bold;">{day_data['Lunch']['calories']} cal</span>
                </div>
                """, unsafe_allow_html=True)

            with col3:
                st.markdown(f"""
                <div class="meal-card">
                    <h4>🌙 Dinner</h4>
                    <b>{day_data['Dinner']['name']}</b><br>
                    <span style="color:#666;">Category: {day_data['Dinner']['category']}</span><br>
                    <span style="color:#2e7d32; font-weight:bold;">{day_data['Dinner']['calories']} cal</span>
                </div>
                """, unsafe_allow_html=True)

            # Show daily total
            st.markdown(f"""
            <div style="text-align:right; padding:5px 10px; color:#555;">
                <b>Daily Total: {day_data['Total Calories']} calories</b>
            </div>
            """, unsafe_allow_html=True)


def show_nutrition_recommendations():
    """Display Nutrition Recommendations based on BMI and ML prediction."""
    st.markdown("""
    <div class="page-header">
        <h2>💡 Nutrition Recommendations</h2>
        <p>Get personalized nutrition advice based on your health profile</p>
    </div>
    """, unsafe_allow_html=True)

    # Check prerequisites
    if not st.session_state.get('profile_created', False):
        st.warning("⚠️ Please create your profile first!")
        return
    if not st.session_state.get('user_bmi'):
        st.warning("⚠️ Please calculate your BMI first!")
        return

    name = st.session_state.get('user_name', 'User')
    bmi = st.session_state.get('user_bmi', 0)
    bmi_category = st.session_state.get('bmi_category', 'Unknown')
    calorie_goal = st.session_state.get('user_calorie_goal', 2000)

    st.markdown(f"### Hello {name}! 👋")
    st.markdown("Here are your personalized nutrition recommendations:")

    # BMI-based recommendations
    st.markdown("#### 📊 Based on Your BMI")

    if bmi_category == "Underweight":
        st.markdown("""
        <div class="recommendation-box">
            <b>🔵 You are Underweight (BMI: """ + str(bmi) + """)</b><br><br>
            ✅ <b>Increase your daily calorie intake</b> by 300-500 calories above your current goal.<br>
            ✅ Include <b>protein-rich foods</b> like eggs, chicken, paneer, and lentils in every meal.<br>
            ✅ Add <b>healthy fats</b> such as nuts, ghee, and avocado to your diet.<br>
            ✅ Eat <b>5-6 small meals</b> instead of 3 large meals.<br>
            ✅ Include <b>complex carbohydrates</b> like brown rice, oats, and whole wheat chapati.<br>
            ✅ Drink <b>milk or smoothies</b> between meals for extra nutrition.
        </div>
        """, unsafe_allow_html=True)

    elif bmi_category == "Normal Weight":
        st.markdown("""
        <div class="recommendation-box">
            <b>🟢 You have Normal Weight (BMI: """ + str(bmi) + """)</b><br><br>
            ✅ <b>Maintain your current balanced diet</b> - great job!<br>
            ✅ Continue eating a <b>mix of proteins, carbs, and fats</b>.<br>
            ✅ Include <b>fruits and vegetables</b> in every meal.<br>
            ✅ Stay <b>physically active</b> with at least 30 minutes of exercise daily.<br>
            ✅ Drink <b>8-10 glasses of water</b> daily.<br>
            ✅ Avoid <b>processed and junk food</b> as much as possible.
        </div>
        """, unsafe_allow_html=True)

    elif bmi_category == "Overweight":
        st.markdown("""
        <div class="recommendation-box">
            <b>🟠 You are Overweight (BMI: """ + str(bmi) + """)</b><br><br>
            ✅ <b>Reduce daily calorie intake</b> by 300-500 calories from your current goal.<br>
            ✅ Choose <b>low-calorie, high-fiber foods</b> like salads, sprouts, and vegetables.<br>
            ✅ <b>Avoid fried and oily foods</b> as much as possible.<br>
            ✅ Increase <b>physical activity</b> - aim for 45+ minutes of exercise daily.<br>
            ✅ Eat more <b>protein</b> to maintain muscle while losing fat.<br>
            ✅ <b>Control portion sizes</b> and avoid late-night snacking.
        </div>
        """, unsafe_allow_html=True)

    else:  # Obese
        st.markdown("""
        <div class="recommendation-box">
            <b>🔴 You are Obese (BMI: """ + str(bmi) + """)</b><br><br>
            ✅ <b>Consult a healthcare professional</b> for a personalized diet plan.<br>
            ✅ <b>Significantly reduce</b> sugar, fried foods, and processed snacks.<br>
            ✅ Focus on <b>lean proteins and vegetables</b> in every meal.<br>
            ✅ Start with <b>light exercise</b> like walking 30 minutes daily.<br>
            ✅ <b>Track your daily food intake</b> to stay within calorie limits.<br>
            ✅ Drink <b>plenty of water</b> and avoid sugary beverages.
        </div>
        """, unsafe_allow_html=True)

    # Calorie adjustment suggestions
    st.markdown("---")
    st.markdown("#### 🔥 Calorie Suggestions")

    if bmi_category == "Underweight":
        suggested_cal = calorie_goal + 400
        st.info(f"📈 **Suggested Daily Calories:** {suggested_cal} cal (increase by ~400 from your goal of {calorie_goal})")
    elif bmi_category == "Normal Weight":
        st.success(f"✅ **Your calorie goal of {calorie_goal} cal/day is appropriate.** Keep it up!")
    elif bmi_category == "Overweight":
        suggested_cal = max(1200, calorie_goal - 400)
        st.warning(f"📉 **Suggested Daily Calories:** {suggested_cal} cal (reduce by ~400 from your goal of {calorie_goal})")
    else:
        suggested_cal = max(1200, calorie_goal - 600)
        st.error(f"📉 **Suggested Daily Calories:** {suggested_cal} cal (reduce by ~600 from your goal of {calorie_goal})")

    # General health tips
    st.markdown("---")
    st.markdown("#### 🌿 General Health Tips")

    tips = [
        "🥤 Drink at least 8 glasses of water daily.",
        "🥗 Eat a variety of colorful fruits and vegetables.",
        "🍳 Never skip breakfast - it kickstarts your metabolism.",
        "🚫 Limit sugary drinks and processed snacks.",
        "🥩 Include a source of protein in every meal.",
        "🧘 Practice mindful eating - chew slowly and enjoy your food.",
        "😴 Get 7-8 hours of quality sleep every night.",
        "🏃 Stay physically active - at least 30 min of exercise daily."
    ]

    for tip in tips:
        st.markdown(f"- {tip}")


def show_analytics_dashboard():
    """Display Analytics Dashboard with charts and statistics."""
    st.markdown("""
    <div class="page-header">
        <h2>📊 Analytics Dashboard</h2>
        <p>View your nutrition analytics, charts, and weekly statistics</p>
    </div>
    """, unsafe_allow_html=True)

    # Check if meal plan exists
    if 'meal_plan' not in st.session_state:
        st.warning("⚠️ Please generate a meal plan first to view analytics!")
        return

    meal_plan = st.session_state['meal_plan']
    days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

    # ----- Summary Statistics -----
    st.markdown("### 📈 Weekly Summary")

    # Calculate stats
    daily_calories = [meal_plan[day]['Total Calories'] for day in days]
    total_weekly_calories = sum(daily_calories)
    avg_daily_calories = total_weekly_calories / 7
    max_cal_day = days[daily_calories.index(max(daily_calories))]
    min_cal_day = days[daily_calories.index(min(daily_calories))]

    # Display stat cards
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.markdown(f"""
        <div class="stat-card">
            <div class="stat-number">{total_weekly_calories}</div>
            <div class="stat-label">Total Weekly Calories</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
        <div class="stat-card">
            <div class="stat-number">{avg_daily_calories:.0f}</div>
            <div class="stat-label">Avg Daily Calories</div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown(f"""
        <div class="stat-card">
            <div class="stat-number">{max(daily_calories)}</div>
            <div class="stat-label">Highest Day ({max_cal_day[:3]})</div>
        </div>
        """, unsafe_allow_html=True)

    with col4:
        st.markdown(f"""
        <div class="stat-card">
            <div class="stat-number">{min(daily_calories)}</div>
            <div class="stat-label">Lowest Day ({min_cal_day[:3]})</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    # ----- Chart 1: Daily Calorie Bar Chart -----
    st.markdown("### 📊 Daily Calorie Intake")

    fig1, ax1 = plt.subplots(figsize=(10, 5))
    colors = ['#4caf50' if cal <= avg_daily_calories else '#ff9800' for cal in daily_calories]
    bars = ax1.bar([d[:3] for d in days], daily_calories, color=colors, edgecolor='white', linewidth=1.5)

    # Add calorie goal line
    calorie_goal = st.session_state.get('user_calorie_goal', 2000)
    ax1.axhline(y=calorie_goal, color='#f44336', linestyle='--', linewidth=2, label=f'Goal: {calorie_goal} cal')

    # Add value labels on bars
    for bar, cal in zip(bars, daily_calories):
        ax1.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 10,
                 str(cal), ha='center', va='bottom', fontweight='bold', fontsize=10)

    ax1.set_ylabel('Calories', fontsize=12)
    ax1.set_title('Daily Calorie Intake for the Week', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=11)
    ax1.set_ylim(0, max(daily_calories + [calorie_goal]) * 1.15)
    ax1.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    st.pyplot(fig1)

    st.markdown("---")

    # ----- Chart 2: Food Category Distribution (Pie Chart) -----
    st.markdown("### 🍕 Food Category Distribution")

    col1, col2 = st.columns(2)

    with col1:
        # Count food categories used in meal plan
        category_counts = {}
        for day in days:
            for meal in ['Breakfast', 'Lunch', 'Dinner']:
                cat = meal_plan[day][meal]['category']
                category_counts[cat] = category_counts.get(cat, 0) + 1

        fig2, ax2 = plt.subplots(figsize=(7, 7))
        pie_colors = ['#4caf50', '#2196f3', '#ff9800', '#9c27b0', '#f44336',
                       '#00bcd4', '#795548', '#607d8b']
        wedges, texts, autotexts = ax2.pie(
            category_counts.values(),
            labels=category_counts.keys(),
            autopct='%1.1f%%',
            colors=pie_colors[:len(category_counts)],
            startangle=90,
            textprops={'fontsize': 11}
        )
        for autotext in autotexts:
            autotext.set_fontweight('bold')
        ax2.set_title('Food Categories in Meal Plan', fontsize=14, fontweight='bold')
        plt.tight_layout()
        st.pyplot(fig2)

    with col2:
        # Meal-wise calorie breakdown
        breakfast_cals = [meal_plan[d]['Breakfast']['calories'] for d in days]
        lunch_cals = [meal_plan[d]['Lunch']['calories'] for d in days]
        dinner_cals = [meal_plan[d]['Dinner']['calories'] for d in days]

        avg_breakfast = sum(breakfast_cals) / 7
        avg_lunch = sum(lunch_cals) / 7
        avg_dinner = sum(dinner_cals) / 7

        fig3, ax3 = plt.subplots(figsize=(7, 7))
        meal_labels = ['Breakfast', 'Lunch', 'Dinner']
        meal_avgs = [avg_breakfast, avg_lunch, avg_dinner]
        meal_colors = ['#ff9800', '#4caf50', '#2196f3']

        wedges2, texts2, autotexts2 = ax3.pie(
            meal_avgs,
            labels=meal_labels,
            autopct='%1.1f%%',
            colors=meal_colors,
            startangle=90,
            textprops={'fontsize': 12}
        )
        for autotext in autotexts2:
            autotext.set_fontweight('bold')
        ax3.set_title('Avg Calories by Meal Type', fontsize=14, fontweight='bold')
        plt.tight_layout()
        st.pyplot(fig3)

    st.markdown("---")

    # ----- Chart 3: Meal Comparison (Grouped Bar) -----
    st.markdown("### 🍽️ Meal-wise Calorie Comparison")

    fig4, ax4 = plt.subplots(figsize=(12, 5))
    x = np.arange(len(days))
    width = 0.25

    ax4.bar(x - width, breakfast_cals, width, label='Breakfast', color='#ff9800', edgecolor='white')
    ax4.bar(x, lunch_cals, width, label='Lunch', color='#4caf50', edgecolor='white')
    ax4.bar(x + width, dinner_cals, width, label='Dinner', color='#2196f3', edgecolor='white')

    ax4.set_xticks(x)
    ax4.set_xticklabels([d[:3] for d in days])
    ax4.set_ylabel('Calories', fontsize=12)
    ax4.set_title('Breakfast vs Lunch vs Dinner Calories', fontsize=14, fontweight='bold')
    ax4.legend(fontsize=11)
    ax4.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    st.pyplot(fig4)

    st.markdown("---")

    # ----- Data Table -----
    st.markdown("### 📋 Detailed Weekly Data")

    table_data = []
    for day in days:
        row = {
            'Day': day,
            'Breakfast': meal_plan[day]['Breakfast']['name'],
            'B-Cal': meal_plan[day]['Breakfast']['calories'],
            'Lunch': meal_plan[day]['Lunch']['name'],
            'L-Cal': meal_plan[day]['Lunch']['calories'],
            'Dinner': meal_plan[day]['Dinner']['name'],
            'D-Cal': meal_plan[day]['Dinner']['calories'],
            'Total': meal_plan[day]['Total Calories']
        }
        table_data.append(row)

    st.dataframe(pd.DataFrame(table_data), use_container_width=True, hide_index=True)

    # ----- ML Model Comparison -----
    st.markdown("---")
    st.markdown("### 🤖 ML Model Performance Comparison")

    models = train_ml_models()

    model_data = {
        'Algorithm': ['Decision Tree', 'KNN', 'Random Forest'],
        'Accuracy (%)': [
            round(models['Decision Tree']['accuracy'] * 100, 1),
            round(models['KNN']['accuracy'] * 100, 1),
            round(models['Random Forest']['accuracy'] * 100, 1)
        ]
    }
    st.table(pd.DataFrame(model_data))

    fig5, ax5 = plt.subplots(figsize=(8, 4))
    algo_names = model_data['Algorithm']
    accuracies = model_data['Accuracy (%)']
    bar_colors = ['#4caf50', '#2196f3', '#ff9800']

    bars = ax5.barh(algo_names, accuracies, color=bar_colors, edgecolor='white', height=0.5)
    for bar, acc in zip(bars, accuracies):
        ax5.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2.,
                 f'{acc}%', va='center', fontweight='bold', fontsize=12)

    ax5.set_xlim(0, 110)
    ax5.set_xlabel('Accuracy (%)', fontsize=12)
    ax5.set_title('ML Model Accuracy Comparison', fontsize=14, fontweight='bold')
    ax5.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    st.pyplot(fig5)


# ============================================================
# MAIN APPLICATION
# ============================================================
def main():
    """Main function that controls the Streamlit application."""

    # Apply custom CSS
    apply_custom_css()

    # ----- Sidebar Navigation -----
    st.sidebar.markdown("## 🥗 NutriPlan")
    st.sidebar.markdown("---")

    # Navigation menu
    page = st.sidebar.radio(
        "📌 Navigate to:",
        [
            "🏠 Home",
            "👤 User Profile",
            "⚖️ BMI Calculator",
            "🍎 Food Database",
            "🗓️ Meal Plan Generator",
            "💡 Nutrition Recommendations",
            "📊 Analytics Dashboard"
        ]
    )

    st.sidebar.markdown("---")

    # Show user info in sidebar if profile exists
    if st.session_state.get('profile_created', False):
        st.sidebar.markdown("### 👤 Quick Info")
        st.sidebar.markdown(f"**Name:** {st.session_state.get('user_name', 'N/A')}")
        st.sidebar.markdown(f"**BMI:** {st.session_state.get('user_bmi', 'Not calculated')}")
        st.sidebar.markdown(f"**Goal:** {st.session_state.get('user_calorie_goal', 'N/A')} cal/day")

    st.sidebar.markdown("---")
    st.sidebar.markdown("*Built with Streamlit & Scikit-learn*")
    st.sidebar.markdown("*AIML Mini Project 2025*")

    # ----- Page Routing -----
    if page == "🏠 Home":
        show_home_page()
    elif page == "👤 User Profile":
        show_user_profile()
    elif page == "⚖️ BMI Calculator":
        show_bmi_calculator()
    elif page == "🍎 Food Database":
        show_food_database()
    elif page == "🗓️ Meal Plan Generator":
        show_meal_plan_generator()
    elif page == "💡 Nutrition Recommendations":
        show_nutrition_recommendations()
    elif page == "📊 Analytics Dashboard":
        show_analytics_dashboard()


# Run the application
if __name__ == "__main__":
    main()
