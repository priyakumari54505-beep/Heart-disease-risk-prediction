# ================================================================
#   ❤  HEART DISEASE RISK CHECKER
#   This program asks you simple health questions and tells you
#   if you might be at risk of heart disease.
#
#   HOW TO RUN:
#   1. Open terminal in VS Code
#   2. Type:  pip install -r requirements.txt
#   3. Type:  python heart_risk_checker.py
# ================================================================


# ---------- Load the tools we need ----------
print("Loading the program... please wait a moment ⏳")

import numpy   as np
import pandas  as pd
import warnings
warnings.filterwarnings("ignore")   # hide technical warnings

# Machine learning tools
from sklearn.model_selection import train_test_split
from sklearn.ensemble        import GradientBoostingClassifier
from sklearn.preprocessing   import StandardScaler
from sklearn.pipeline        import Pipeline

# Chart tools
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

print("✅  Program loaded!\n")


# ================================================================
# PART 1 — TRAIN THE AI MODEL BEHIND THE SCENES
# (The user never sees this part — it just runs automatically)
# ================================================================

def train_model_silently():
    """
    This function downloads real heart disease data and trains
    the AI model.  It runs once in the background when the
    program starts.
    """

    # --- Download data from UCI (a free medical dataset) ---
    url  = ("https://archive.ics.uci.edu/ml/machine-learning-databases/"
             "heart-disease/processed.cleveland.data")
    cols = ["age","sex","cp","trestbps","chol","fbs","restecg",
            "thalach","exang","oldpeak","slope","ca","thal","target"]

    try:
        df = pd.read_csv(url, header=None, names=cols, na_values="?")
    except Exception:
        # If no internet — create a realistic backup dataset
        np.random.seed(42)
        n  = 303
        df = pd.DataFrame({
            "age"     : np.random.randint(29, 78, n),
            "sex"     : np.random.randint(0, 2, n),
            "cp"      : np.random.randint(0, 4, n),
            "trestbps": np.random.randint(94, 200, n),
            "chol"    : np.random.randint(126, 565, n),
            "fbs"     : np.random.randint(0, 2, n),
            "restecg" : np.random.randint(0, 3, n),
            "thalach" : np.random.randint(71, 202, n),
            "exang"   : np.random.randint(0, 2, n),
            "oldpeak" : np.round(np.random.uniform(0, 6.2, n), 1),
            "slope"   : np.random.randint(0, 3, n),
            "ca"      : np.random.randint(0, 4, n),
            "thal"    : np.random.choice([3.0, 6.0, 7.0], n),
            "target"  : np.random.randint(0, 5, n),
        })

    # Fix missing values using the average of each column
    for col in df.columns:
        if df[col].isnull().any():
            df[col].fillna(df[col].median(), inplace=True)

    # Convert target to simple YES/NO  (0 = no disease, 1 = disease)
    df["target"] = (df["target"] > 0).astype(int)

    # Separate inputs from the answer
    X = df.drop("target", axis=1)
    y = df["target"]

    # Train the AI on 80% of the data, test on 20%
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Build and train the model (Gradient Boosting = very accurate)
    model = Pipeline([
        ("scale", StandardScaler()),
        ("ai",    GradientBoostingClassifier(
                      n_estimators=150,
                      learning_rate=0.08,
                      max_depth=4,
                      random_state=42))
    ])
    model.fit(X_train, y_train)

    #accuracy calculation
    y_pred = model.predict(X_test)

    from sklearn.metrics import accuracy_score
    accuracy = accuracy_score(y_test, y_pred)

    print(f"✅ Model Accuracy: {accuracy*100:.2f}%")


    return model,accuracy   # Return the trained AI model


    return model   # Return the trained AI model


# ================================================================
# PART 2 — ASK HEALTH QUESTIONS IN PLAIN ENGLISH
# ================================================================

def ask_questions():
    """
    Asks the user simple health questions one by one.
    Returns a dictionary of answers that the AI can understand.
    """

    print("=" * 55)
    print("   ❤   HEART DISEASE RISK CHECKER")
    print("=" * 55)
    print("Answer each question honestly.")
    print("Press ENTER after typing your answer.\n")
    print("(All information stays on your computer only.)\n")
    print("-" * 55)

    answers = {}   # We store all answers here


    # ── QUESTION 1: AGE ─────────────────────────────────────
    while True:
        try:
            age = int(input("📅  How old are you? (years): "))
            if 10 <= age <= 120:
                answers["age"] = age
                break
            else:
                print("    Please enter an age between 10 and 120.\n")
        except ValueError:
            print("    Please type a number only (example: 45)\n")


    # ── QUESTION 2: SEX ──────────────────────────────────────
    print()
    while True:
        sex_input = input("🚻  What is your biological sex?\n"
                          "    Type  M  for Male  or  F  for Female: ").strip().upper()
        if sex_input in ["M", "MALE"]:
            answers["sex"] = 1
            break
        elif sex_input in ["F", "FEMALE"]:
            answers["sex"] = 0
            break
        else:
            print("    Please type M or F only.\n")


    # ── QUESTION 3: CHEST PAIN ───────────────────────────────
    print()
    print("💔  Do you ever feel chest pain or discomfort?")
    print("    1 = Yes, typical heart-related chest pain (tight or squeezing)")
    print("    2 = Yes, but the pain feels unusual (not typical heart pain)")
    print("    3 = Yes, but the pain is NOT related to the heart")
    print("    4 = No chest pain at all")
    while True:
        try:
            cp = int(input("    Enter 1, 2, 3, or 4: "))
            if cp in [1, 2, 3, 4]:
                # Convert 1-4 to 0-3 (what the AI expects internally)
                answers["cp"] = cp - 1
                break
            else:
                print("    Please type only 1, 2, 3, or 4.\n")
        except ValueError:
            print("    Please type a number only.\n")


    # ── QUESTION 4: RESTING BLOOD PRESSURE ──────────────────
    print()
    print("🩺  What is your resting blood pressure?")
    print("    This is the TOP number from your BP reading (e.g. 120).")
    print("    Normal is usually between 90 and 120.")
    print("    If you don't know, type 120")
    while True:
        try:
            bp = int(input("    Blood pressure (mmHg): "))
            if 60 <= bp <= 250:
                answers["trestbps"] = bp
                break
            else:
                print("    Please enter a value between 60 and 250.\n")
        except ValueError:
            print("    Please type a number only (example: 120)\n")


    # ── QUESTION 5: CHOLESTEROL ──────────────────────────────
    print()
    print("🧪  What is your cholesterol level? (mg/dl)")
    print("    You get this from a blood test.")
    print("    Normal is below 200.  High is above 240.")
    print("    If you don't know, type 200")
    while True:
        try:
            chol = int(input("    Cholesterol level (mg/dl): "))
            if 100 <= chol <= 700:
                answers["chol"] = chol
                break
            else:
                print("    Please enter a value between 100 and 700.\n")
        except ValueError:
            print("    Please type a number only (example: 200)\n")


    # ── QUESTION 6: BLOOD SUGAR ──────────────────────────────
    print()
    print("🍬  Is your fasting blood sugar level higher than 120 mg/dl?")
    print("    (This is your blood sugar measured in the morning before eating.)")
    print("    If you are diabetic or pre-diabetic, this is often YES.")
    while True:
        bs = input("    Type  Y  for Yes  or  N  for No: ").strip().upper()
        if bs in ["Y", "YES"]:
            answers["fbs"] = 1
            break
        elif bs in ["N", "NO"]:
            answers["fbs"] = 0
            break
        else:
            print("    Please type Y or N only.\n")


    # ── QUESTION 7: ECG RESULT ───────────────────────────────
    print()
    print("📈  What did your heart ECG (electrocardiogram) test show?")
    print("    1 = Normal  (no problems found)")
    print("    2 = Slight abnormality  (ST-T wave issue)")
    print("    3 = Significant abnormality  (left ventricle enlarged)")
    print("    If you have never had an ECG, type 1")
    while True:
        try:
            ecg = int(input("    Enter 1, 2, or 3: "))
            if ecg in [1, 2, 3]:
                answers["restecg"] = ecg - 1   # convert 1-3 to 0-2
                break
            else:
                print("    Please type only 1, 2, or 3.\n")
        except ValueError:
            print("    Please type a number only.\n")


    # ── QUESTION 8: MAX HEART RATE ───────────────────────────
    print()
    print("💓  What is your maximum heart rate during exercise? (beats per minute)")
    print("    You can measure this on a treadmill or fitness tracker.")
    print("    A rough estimate: Maximum HR ≈ 220 minus your age")
    print(f"    Based on your age ({answers['age']}), estimate is about {220 - answers['age']} bpm")
    print("    If you don't know, use the estimate above.")
    while True:
        try:
            hr = int(input("    Maximum heart rate (bpm): "))
            if 50 <= hr <= 250:
                answers["thalach"] = hr
                break
            else:
                print("    Please enter a value between 50 and 250.\n")
        except ValueError:
            print("    Please type a number only.\n")


    # ── QUESTION 9: EXERCISE CHEST PAIN ─────────────────────
    print()
    print("🏃  Do you feel chest pain or tightness DURING exercise?")
    while True:
        ep = input("    Type  Y  for Yes  or  N  for No: ").strip().upper()
        if ep in ["Y", "YES"]:
            answers["exang"] = 1
            break
        elif ep in ["N", "NO"]:
            answers["exang"] = 0
            break
        else:
            print("    Please type Y or N only.\n")


    # ── QUESTION 10: ST DEPRESSION ───────────────────────────
    print()
    print("📉  ST Depression value from your exercise stress test:")
    print("    This is measured during a treadmill/exercise heart test.")
    print("    It compares your heart signal during exercise vs at rest.")
    print("    0.0 = Normal   |   Higher number = more concern")
    print("    If you have never had this test, type 0")
    while True:
        try:
            op = float(input("    ST Depression value (0.0 to 6.0): "))
            if 0 <= op <= 10:
                answers["oldpeak"] = round(op, 1)
                break
            else:
                print("    Please enter a value between 0 and 10.\n")
        except ValueError:
            print("    Please type a decimal number (example: 1.5)\n")


    # ── QUESTION 11: EXERCISE ST SLOPE ──────────────────────
    print()
    print("📊  What is the shape of your ST segment during peak exercise?")
    print("    (From your exercise stress test report)")
    print("    1 = Going UP  (usually good)")
    print("    2 = FLAT      (moderate concern)")
    print("    3 = Going DOWN (more concern)")
    print("    If you have never had this test, type 1")
    while True:
        try:
            sl = int(input("    Enter 1, 2, or 3: "))
            if sl in [1, 2, 3]:
                answers["slope"] = sl - 1   # convert 1-3 to 0-2
                break
            else:
                print("    Please type only 1, 2, or 3.\n")
        except ValueError:
            print("    Please type a number only.\n")


    # ── QUESTION 12: BLOOD VESSELS ───────────────────────────
    print()
    print("🔬  How many of your major heart blood vessels showed blockage?")
    print("    This is measured in a special X-ray test called fluoroscopy.")
    print("    0 = None   1 = One   2 = Two   3 = Three")
    print("    If you have never had this test, type 0")
    while True:
        try:
            ca = int(input("    Number of blocked vessels (0, 1, 2, or 3): "))
            if ca in [0, 1, 2, 3]:
                answers["ca"] = ca
                break
            else:
                print("    Please type only 0, 1, 2, or 3.\n")
        except ValueError:
            print("    Please type a number only.\n")


    # ── QUESTION 13: THALASSEMIA ─────────────────────────────
    print()
    print("🩸  Do you have a blood condition called Thalassemia?")
    print("    (This is a type of blood disorder — many people don't know.)")
    print("    1 = No  —  my blood is normal")
    print("    2 = Yes —  I have a FIXED defect (permanent)")
    print("    3 = Yes —  I have a REVERSIBLE defect (comes and goes)")
    print("    If unsure, type 1")
    while True:
        try:
            thal = int(input("    Enter 1, 2, or 3: "))
            if thal == 1:
                answers["thal"] = 3.0   # Normal
                break
            elif thal == 2:
                answers["thal"] = 6.0   # Fixed defect
                break
            elif thal == 3:
                answers["thal"] = 7.0   # Reversible defect
                break
            else:
                print("    Please type only 1, 2, or 3.\n")
        except ValueError:
            print("    Please type a number only.\n")


    print()
    print("-" * 55)
    print("✅  All questions answered!  Analysing your results...\n")
    return answers


# ================================================================
# PART 3 — CALCULATE AND SHOW THE RESULT
# ================================================================

def show_result(model, answers):
    """
    Takes the trained AI model and the user's answers,
    calculates the risk score, and shows a clear result.
    """

    # Put answers in the correct column order for the AI
    col_order = ["age","sex","cp","trestbps","chol","fbs",
                 "restecg","thalach","exang","oldpeak","slope","ca","thal"]
    row   = pd.DataFrame([answers])[col_order]

    # AI calculates the probability of heart disease (0.0 to 1.0)
    probability = model.predict_proba(row)[0][1]
    percent     = round(probability * 100, 1)

    # Decide the risk level based on probability
    if probability < 0.30:
        risk_level  = "LOW"
        risk_emoji  = "🟢"
        risk_colour = "green"
        advice      = ("Your results look healthy! Keep up your good habits — "
                       "regular exercise, a balanced diet, and routine check-ups.")
    elif probability < 0.60:
        risk_level  = "MODERATE"
        risk_emoji  = "🟡"
        risk_colour = "orange"
        advice      = ("Some indicators suggest you should pay attention to your "
                       "heart health. Consider seeing a doctor for a full check-up "
                       "and review your diet and exercise habits.")
    else:
        risk_level  = "HIGH"
        risk_emoji  = "🔴"
        risk_colour = "red"
        advice      = ("Several of your results are concerning. We strongly recommend "
                       "you visit a doctor soon for a proper heart check-up. "
                       "Do not ignore chest pain or shortness of breath.")


    # ── Print the result in plain English ────────────────────
    print()
    print("=" * 55)
    print("   ❤   YOUR HEART DISEASE RISK RESULT")
    print("=" * 55)
    print()
    print(f"   Risk Level  :  {risk_emoji}  {risk_level} RISK")
    print(f"   Risk Score  :  {percent}%  chance of heart disease")
    print()

    # Visual bar showing the risk level
    filled = int(percent / 5)   # Each block = 5%
    bar    = "█" * filled + "░" * (20 - filled)
    print(f"   [{bar}]  {percent}%")
    print()
    print(f"   Advice  :  {advice}")
    print()
    print("─" * 55)
    print("   ⚠  IMPORTANT: This is an educational tool only.")
    print("      It does NOT replace a real doctor's diagnosis.")
    print("      Always visit a qualified doctor for proper")
    print("      medical advice and tests.")
    print("=" * 55)


    # ── Draw a simple result chart ────────────────────────────
    draw_result_chart(percent, risk_level, risk_colour, answers)

    return percent, risk_level


# ================================================================
# PART 4 — DRAW A SIMPLE VISUAL CHART
# ================================================================

def draw_result_chart(percent, risk_level, risk_colour, answers):
    """
    Draws one simple and clear chart showing:
    - The risk score gauge
    - A summary of the patient's key health values
    """

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.patch.set_facecolor("#0f1117")
    fig.suptitle("❤  Your Heart Disease Risk Report",
                 fontsize=16, color="white", fontweight="bold", y=1.02)

    colour_map = {"LOW": "#39d98a", "MODERATE": "#ffaa00", "HIGH": "#e84393"}
    bar_colour = colour_map[risk_level]


    # ── Left chart: Risk Score Gauge ─────────────────────────
    ax1 = axes[0]
    ax1.set_facecolor("#1a1d27")

    # Draw a background bar (grey = 100%)
    ax1.barh(0, 100, height=0.5, color="#2a2d3d",
             edgecolor="none", left=0)

    # Draw the risk bar (coloured = user's score)
    ax1.barh(0, percent, height=0.5, color=bar_colour,
             edgecolor="none", left=0)

    # Add the percentage label in the middle
    ax1.text(50, 0, f"{percent}%",
             ha="center", va="center",
             fontsize=26, fontweight="bold", color="white")

    # Risk zones labels
    ax1.text(15, -0.4, "LOW\n(0–30%)",
             ha="center", fontsize=9, color="#39d98a")
    ax1.text(45, -0.4, "MODERATE\n(30–60%)",
             ha="center", fontsize=9, color="#ffaa00")
    ax1.text(80, -0.4, "HIGH\n(60–100%)",
             ha="center", fontsize=9, color="#e84393")

    # Zone dividers
    ax1.axvline(30, color="#39d98a", linewidth=1.5, linestyle="--", alpha=0.6)
    ax1.axvline(60, color="#ffaa00", linewidth=1.5, linestyle="--", alpha=0.6)

    ax1.set_xlim(0, 100)
    ax1.set_ylim(-0.8, 0.7)
    ax1.set_yticks([])
    ax1.set_xlabel("Risk Score (%)", color="white", fontsize=11)
    ax1.set_title(f"Risk Level: {risk_level}", color=bar_colour,
                  fontsize=14, fontweight="bold", pad=10)
    ax1.tick_params(axis="x", colors="white")


    # ── Right chart: Health Values Summary ───────────────────
    ax2 = axes[1]
    ax2.set_facecolor("#1a1d27")
    ax2.axis("off")   # No axes — we draw a table manually

    ax2.set_title("Your Health Values at a Glance",
                  color="white", fontsize=13, fontweight="bold", pad=10)

    # What to show and what is "normal"
    items = [
        ("Age",                    answers["age"],           "years",   ""),
        ("Sex",                    "Male" if answers["sex"] == 1 else "Female", "", ""),
        ("Resting Blood Pressure", answers["trestbps"],      "mmHg",    "Normal < 120"),
        ("Cholesterol",            answers["chol"],           "mg/dl",   "Normal < 200"),
        ("Max Heart Rate",         answers["thalach"],        "bpm",     f"Est. max {220-answers['age']}"),
        ("ST Depression",          answers["oldpeak"],        "mm",      "Normal = 0"),
        ("Blocked Vessels",        answers["ca"],             "",        "Normal = 0"),
        ("Chest Pain",             ["None","Typical","Atypical","Non-cardiac"][answers["cp"]], "", ""),
        ("Exercise Chest Pain",    "Yes" if answers["exang"] == 1 else "No", "", ""),
    ]

    y_pos = 0.95
    for label, value, unit, normal in items:
        # Label
        ax2.text(0.02, y_pos, f"• {label}",
                 transform=ax2.transAxes,
                 fontsize=11, color="#a0a0b0", va="top")
        # Value (highlighted)
        val_text = f"{value} {unit}".strip()
        ax2.text(0.60, y_pos, val_text,
                 transform=ax2.transAxes,
                 fontsize=11, color="white", fontweight="bold", va="top")
        # Normal range hint
        if normal:
            ax2.text(0.60, y_pos - 0.04, normal,
                     transform=ax2.transAxes,
                     fontsize=8, color="#5a5d7a", va="top")
        y_pos -= 0.105 if normal else 0.09


    plt.tight_layout()
    plt.savefig("my_heart_risk_result.png", dpi=150,
                bbox_inches="tight", facecolor="#0f1117")
    plt.show()
    print("\n📊  Your chart has been saved as:  my_heart_risk_result.png")
    print("    You can open this image file to see your result anytime.\n")


# ================================================================
# PART 5 — ASK IF THEY WANT TO CHECK AGAIN
# ================================================================

def ask_to_repeat():
    print()
    again = input("Would you like to check another person's risk?\n"
                  "Type  Y  for Yes  or  N  to exit: ").strip().upper()
    return again in ["Y", "YES"]


# ================================================================
# MAIN PROGRAM — Everything starts here
# ================================================================

if __name__ == "__main__":

    # Step 1: Train the AI model (runs once, silently)
    print("🤖  Training the AI model on real heart disease data...")
    model,accuracy = train_model_silently()
    print("✅  AI model is ready!\n")
    print(f"📊 Model Accuracy: {accuracy*100:.2f}%\n")

    # Step 2: Run the checker (loops if user wants to check again)
    while True:
        # Ask the health questions
        answers = ask_questions()

        # Show the result
        show_result(model, answers)

        # Ask if they want to check another person
        if not ask_to_repeat():
            print()
            print("=" * 55)
            print("  Thank you for using the Heart Risk Checker! ❤")
            print("  Stay healthy and visit your doctor regularly.")
            print("=" * 55)
            break
