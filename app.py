from flask import Flask, render_template, request, jsonify
import joblib
import pandas as pd
import os

app = Flask(__name__, template_folder="../frontend/templates", static_folder="../frontend/static")

# === Load Models ===
model_dir = os.path.join(os.path.dirname(__file__), "saved_models")

# Supervised Learning Models
svm_model = joblib.load(os.path.join(model_dir, "best_svm_classifier.pkl"))
knn_reg_model = joblib.load(os.path.join(model_dir, "best_knn_regressor.pkl"))
scaler_cls = joblib.load(os.path.join(model_dir, "scaler_classifier.pkl"))
scaler_reg = joblib.load(os.path.join(model_dir, "scaler_regressor.pkl"))
scaler_cluster = joblib.load(os.path.join(model_dir, "scaler_cluster.pkl"))
le = joblib.load(os.path.join(model_dir, "label_encoder.pkl"))
kmeans = joblib.load(os.path.join(model_dir, "kmeans_model.pkl"))

# Clustering-only models (for dashboard)
clustering_scaler = joblib.load(os.path.join(os.path.dirname(__file__), "scaler_for_clustering.joblib"))
clustering_model = joblib.load(os.path.join(os.path.dirname(__file__), "kmeans_product_groups.joblib"))

# ---------- ROUTES ----------
@app.route('/')
def home():
    return render_template('index.html')

@app.route('/clustering')
def clustering_page():
    return render_template('clustering.html')

# ---------- SUPERVISED LEARNING PREDICTION ----------
@app.route('/predict', methods=['POST'])
def predict():
    try:
        book_ratings = float(request.form['book_ratings'])
        book_review = float(request.form['book_review'])
        book_mrp = float(request.form['book_mrp'])
        book_discount = float(request.form['book_discount'])
        estimated_price = book_mrp - (book_mrp * (book_discount / 100.0))

        # --- Clustering for supervised learning ---
        cluster_input = pd.DataFrame([{
            'book_prices': estimated_price,
            'book_ratings': book_ratings,
            'book_review': book_review,
            'book_mrp': book_mrp,
            'book_discount': book_discount
        }])
        cluster_input = cluster_input.reindex(columns=list(scaler_cluster.feature_names_in_))
        cluster_input.fillna(0, inplace=True)
        X_cluster_scaled = scaler_cluster.transform(cluster_input)
        cluster_id = int(kmeans.predict(X_cluster_scaled)[0])

        # --- Category prediction ---
        cls_input = pd.DataFrame([{
            'book_ratings': book_ratings,
            'book_review': book_review,
            'book_mrp': book_mrp,
            'book_discount': book_discount,
            'Cluster_ID': cluster_id
        }])
        cls_input = cls_input.reindex(columns=list(scaler_cls.feature_names_in_))
        cls_input.fillna(0, inplace=True)
        X_cls_scaled = scaler_cls.transform(cls_input)

        pred_cat_encoded = svm_model.predict(X_cls_scaled)[0]
        predicted_category = le.inverse_transform([pred_cat_encoded])[0]

        # --- Price regression ---
        reg_input = cls_input.copy()
        reg_input = reg_input.reindex(columns=list(scaler_reg.feature_names_in_))
        reg_input.fillna(0, inplace=True)
        X_reg_scaled = scaler_reg.transform(reg_input)
        predicted_price = knn_reg_model.predict(X_reg_scaled)[0]

        result = {
            "predicted_category": predicted_category,
            "predicted_price": round(predicted_price, 2),
            "cluster_id": cluster_id
        }
        return render_template('index.html', result=result)
    except Exception as e:
        return jsonify({"error": str(e)})

# ---------- CLUSTERING PREDICTION ----------
@app.route('/cluster_predict', methods=['POST'])
def cluster_predict():
    try:
        book_prices = float(request.form['book_prices'])
        book_ratings = float(request.form['book_ratings'])
        book_review = float(request.form['book_review'])
        book_mrp = float(request.form['book_mrp'])
        book_discount = float(request.form['book_discount'])

        features = ['book_prices', 'book_ratings', 'book_review', 'book_mrp', 'book_discount']
        df_new = pd.DataFrame([{
            'book_prices': book_prices,
            'book_ratings': book_ratings,
            'book_review': book_review,
            'book_mrp': book_mrp,
            'book_discount': book_discount
        }], columns=features)

        X_scaled = clustering_scaler.transform(df_new)
        cluster_id = int(clustering_model.predict(X_scaled)[0])

        # Optional: interpretation
        cluster_labels = {
            0: "Deeply Discounted / Blockbuster Titles",
            1: "Premium / High-Value Titles",
            2: "Bestseller Titles",
            3: "Regular / Moderate Sale Titles"
        }
        label = cluster_labels.get(cluster_id, f"Cluster {cluster_id}")

        return render_template('clustering.html', cluster_id=cluster_id, cluster_label=label)
    except Exception as e:
        return jsonify({"error": str(e)})

if __name__ == '__main__':
    app.run(debug=True)
