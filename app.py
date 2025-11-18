# app.py - robust replacement (overwrite your current app.py)
import os, sqlite3, json, joblib, datetime
from flask import Flask, render_template, request, flash, Response, send_from_directory, redirect, url_for
import pandas as pd
import matplotlib.pyplot as plt

BASE = os.path.dirname(__file__)
DB = os.path.join(BASE, "olympics.db")                   # absolute path to DB
MODEL = os.path.join(BASE, "model_olympics.pkl")
FEATURES = os.path.join(BASE, "feature_columns.json")
OUTPUTS = os.path.join(BASE, "outputs")
STATIC_CHARTS = os.path.join(BASE, "static", "charts")

# ensure required folders exist
os.makedirs(OUTPUTS, exist_ok=True)
os.makedirs(STATIC_CHARTS, exist_ok=True)

app = Flask(__name__)
app.secret_key = "olympics_secret_final_v1"

# Ensure predictions table exists at startup
def ensure_predictions_table():
    conn = sqlite3.connect(DB)
    conn.execute("""
    CREATE TABLE IF NOT EXISTS predictions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp TEXT,
        country TEXT,
        year INTEGER,
        sport TEXT,
        gender TEXT,
        prev_medals INTEGER,
        predicted_medal_count REAL
    );
    """)
    conn.commit()
    conn.close()

ensure_predictions_table()

# Load model if present (optional)
def load_model():
    if os.path.exists(MODEL):
        try:
            return joblib.load(MODEL)
        except Exception as e:
            print("Model load failed:", e)
    return None

model = load_model()

# Build feature vector from form
def get_feature_vector(form):
    country = form.get("country") or "Unknown"
    year = int(form.get("year") or 0)
    prev_override = form.get("prev_medals") or ""
    # read last 3 years of historical totals for the country
    conn = sqlite3.connect(DB)
    try:
        rows = conn.execute("SELECT year, medal_count FROM country_year WHERE country=? ORDER BY year DESC LIMIT 3", (country,)).fetchall()
    except Exception:
        rows = []
    finally:
        conn.close()
    lag = [0,0,0]
    for i, r in enumerate(rows):
        if i < 3:
            try:
                lag[i] = int(r[1] or 0)
            except:
                lag[i] = 0
    if prev_override.strip() != "":
        try:
            lag[0] = int(prev_override)
        except:
            pass
    # features expected by model_build.py: year, lag1, lag2, lag3
    data = {"year": year, "lag1": lag[0], "lag2": lag[1], "lag3": lag[2]}
    if os.path.exists(FEATURES):
        with open(FEATURES, "r") as f:
            cols = json.load(f)
        row = dict.fromkeys(cols, 0.0)
        for k, v in data.items():
            if k in row:
                row[k] = v
        X = pd.DataFrame([row], columns=cols).fillna(0.0)
        return X, (country, year, data)
    else:
        X = pd.DataFrame([[year, lag[0], lag[1], lag[2]]], columns=["year","lag1","lag2","lag3"])
        return X, (country, year, data)

# Home page
@app.route("/")
def index():
    conn = sqlite3.connect(DB)
    try:
        total = conn.execute("SELECT COUNT(*) FROM olympics_raw").fetchone()[0]
    except:
        total = 0
    conn.close()
    thumbs = []
    for f in os.listdir(STATIC_CHARTS):
        if f.endswith(".png"):
            thumbs.append("charts/" + f)
    return render_template("index.html", total=total, charts=thumbs, model_loaded=(model is not None))

# Predict page - POST will save prediction and redirect to /predictions (so user sees saved results + charts)
@app.route("/predict", methods=["GET","POST"])
def predict():
    prediction = None
    saved = False
    details = {}
    if request.method == "POST":
        X, meta = get_feature_vector(request.form)
        country, year, data = meta
        sport = request.form.get("sport") or ""
        gender = request.form.get("gender") or ""
        prev = request.form.get("prev_medals") or ""
        if model is None:
            flash("Model not available. Run model_build.py to create model_olympics.pkl", "error")
            # stay on form page so user can still save? better redirect back to form
            return redirect(url_for("predict"))
        try:
            pred_val = model.predict(X)[0]
            prediction = float(pred_val)
        except Exception as e:
            flash("Prediction error: " + str(e), "error")
            return redirect(url_for("predict"))

        # Insert prediction into database
        try:
            conn = sqlite3.connect(DB)
            conn.execute(
                "INSERT INTO predictions (timestamp,country,year,sport,gender,prev_medals,predicted_medal_count) VALUES (?,?,?,?,?,?,?)",
                (datetime.datetime.utcnow().isoformat(), country, year, sport, gender, prev if prev != "" else None, prediction)
            )
            conn.commit()
            conn.close()
            saved = True
            flash("✅ Prediction saved successfully.", "success")
            # regenerate charts for this country (so saved page shows them)
            try:
                generate_and_save_charts(country)
            except Exception as ex:
                print("Chart generation failed:", ex)
            # Redirect to saved predictions page so the user sees saved entry + charts
            return redirect(url_for("predictions"))
        except Exception as e:
            flash("Saving to DB failed: " + str(e), "error")
            return redirect(url_for("predict"))

    # GET - render form dropdowns
    conn = sqlite3.connect(DB)
    try:
        countries = [r[0] for r in conn.execute("SELECT DISTINCT country FROM country_year ORDER BY country").fetchall()]
    except:
        countries = []
    try:
        sports = [r[0] for r in conn.execute("SELECT DISTINCT sport FROM olympics_raw ORDER BY sport").fetchall()]
    except:
        sports = []
    conn.close()
    return render_template("predict.html", prediction=prediction, saved=saved, details=details, countries=countries, sports=sports, model_loaded=(model is not None))

@app.route("/sql")
def sql_page():
    conn = sqlite3.connect(DB)
    try:
        df1 = pd.read_sql_query("SELECT country, SUM(medal_count) AS total_medals FROM country_year GROUP BY country ORDER BY total_medals DESC LIMIT 20;", conn)
    except Exception as e:
        print("Error in df1:", e)
        df1 = pd.DataFrame()
    try:
        df2 = pd.read_sql_query("SELECT year, SUM(medal_count) AS total_medals FROM country_year GROUP BY year ORDER BY year;", conn)
    except Exception as e:
        print("Error in df2:", e)
        df2 = pd.DataFrame()
    try:
        df3 = pd.read_sql_query("SELECT sport, SUM(medal_count) AS medals FROM olympics_raw GROUP BY sport ORDER BY medals DESC LIMIT 20;", conn)
    except Exception as e:
        print("Error in df3:", e)
        df3 = pd.DataFrame()
    conn.close()
    print("SQL Data:", len(df1), len(df2), len(df3))
    return render_template('sql.html', df1=df1.to_dict(orient='records'), df2=df2.to_dict(orient='records'), df3=df3.to_dict(orient='records'))


# Saved predictions listing + show generated charts
@app.route('/predictions')
def predictions():
    conn = sqlite3.connect(DB)
    try:
        df = pd.read_sql_query('SELECT * FROM predictions ORDER BY id DESC LIMIT 500;', conn)
    except:
        df = pd.DataFrame()
    conn.close()
    records = df.to_dict(orient='records') if not df.empty else []

    # 🆕 Group latest charts by country
    chart_groups = {}
    output_dir = os.path.join(BASE, 'outputs')
    if os.path.exists(output_dir):
        for f in os.listdir(output_dir):
            if f.endswith('.png'):
                country = f.split('_')[0]  # extract country name from filename prefix
                chart_groups.setdefault(country, []).append('outputs/' + f)

    return render_template('predictions.html', records=records, chart_groups=chart_groups)


# Download CSV export route
@app.route("/download_predictions")
def download_predictions():
    conn = sqlite3.connect(DB)
    try:
        df = pd.read_sql_query("SELECT * FROM predictions ORDER BY id DESC;", conn)
    except:
        df = pd.DataFrame()
    conn.close()
    if df.empty:
        flash("No predictions to download.", "error")
        return redirect(url_for("predictions"))
    csv_text = df.to_csv(index=False)
    return Response(csv_text, mimetype="text/csv", headers={"Content-Disposition":"attachment; filename=predictions_export.csv"})

# Serve outputs images (generated charts)
@app.route("/outputs/<path:filename>")
def outputs(filename):
    # Normalize path for both Windows and Flask (Linux-like)
    filename = filename.replace("\\", "/")
    safe_path = os.path.basename(filename)  # prevent directory traversal
    output_folder = os.path.join(BASE, "outputs")
    return send_from_directory(output_folder, safe_path)


# Utility: generate & save charts for a given country (called after each saved prediction)
def generate_and_save_charts(country):
    conn = sqlite3.connect(DB)
    try:
        hist = pd.read_sql_query("SELECT * FROM country_year WHERE country=? ORDER BY year;", conn, params=(country,))
    except:
        hist = pd.DataFrame()
    try:
        preds = pd.read_sql_query("SELECT * FROM predictions WHERE country=? ORDER BY id DESC LIMIT 100;", conn, params=(country,))
    except:
        preds = pd.DataFrame()
    conn.close()

    # 1) trend: historical + predicted (mean per year if multiple)
    plt.figure(figsize=(8,4))
    if not hist.empty:
        plt.plot(hist["year"], hist["medal_count"], marker="o", label="Historical")
    if not preds.empty and "year" in preds.columns:
        p = preds.groupby("year", as_index=False)["predicted_medal_count"].mean().sort_values("year")
        if not p.empty:
            plt.scatter(p["year"], p["predicted_medal_count"], color="red", label="Predicted (avg)")
    plt.title(f"{country} — Medals: historical vs predicted")
    plt.xlabel("Year"); plt.ylabel("Medal count"); plt.grid(True); plt.legend()
    fname1 = f"{country}_trend.png"
    fpath1 = os.path.join(OUTPUTS, fname1)
    plt.tight_layout(); plt.savefig(fpath1); plt.savefig(os.path.join(STATIC_CHARTS, fname1)); plt.close()

    # 2) compare: last actual vs recent predicted entries
    plt.figure(figsize=(6,4))
    names = []; vals = []
    if not hist.empty:
        last = hist.iloc[-1]
        names.append(f"Actual {last['year']}")
        vals.append(last["medal_count"])
    if not preds.empty:
        top = preds.sort_values("id", ascending=False).head(3)
        for _, r in top.iterrows():
            names.append(f"Pred#{int(r['id'])} ({int(r['year'])})")
            vals.append(float(r["predicted_medal_count"]))
    if not names:
        names=["No data"]; vals=[0]
    plt.barh(names, vals)
    plt.title(f"{country} — recent predicted vs last actual")
    plt.xlabel("Medals")
    fname2 = f"{country}_compare.png"
    fpath2 = os.path.join(OUTPUTS, fname2)
    plt.tight_layout(); plt.savefig(fpath2); plt.savefig(os.path.join(STATIC_CHARTS, fname2)); plt.close()

    # 3) predicted share among countries
    conn = sqlite3.connect(DB)
    try:
        allpred = pd.read_sql_query("SELECT country, SUM(predicted_medal_count) as total_pred FROM predictions GROUP BY country ORDER BY total_pred DESC LIMIT 8;", conn)
    except:
        allpred = pd.DataFrame()
    conn.close()
    plt.figure(figsize=(6,6))
    if not allpred.empty:
        plt.pie(allpred["total_pred"].values + 1e-6, labels=allpred["country"].values, autopct="%1.1f%%")
        plt.title("Predicted medal share (top countries)")
    else:
        plt.text(0.1, 0.5, "No predictions yet", fontsize=12)
    fname3 = "predicted_share.png"
    fpath3 = os.path.join(OUTPUTS, fname3)
    plt.tight_layout(); plt.savefig(fpath3); plt.savefig(os.path.join(STATIC_CHARTS, fname3)); plt.close()

    return [fpath1, fpath2, fpath3]

if __name__ == "__main__":
    # helpful log for debugging
    print("Starting app. DB:", DB, "Model:", MODEL, "Outputs:", OUTPUTS)
    app.run(debug=True)
