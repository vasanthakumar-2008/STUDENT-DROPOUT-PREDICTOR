from flask import Flask, request, jsonify, render_template # 1. Add render_template
import joblib
import pandas as pd
import numpy as np

app = Flask(__name__)

# ... (load_artifacts function remains the same) ...
model = None
label_encoder = None
model_features = None

def load_artifacts():
    global model, label_encoder, model_features
    try:
        model = joblib.load('models/model.joblib')
        label_encoder = joblib.load('models/label_encoder.joblib')
        model_features = joblib.load('models/model_features.joblib')
        print("Artifacts loaded successfully.")
    except Exception as e:
        print(f"Error loading artifacts: {e}")

@app.route('/', methods=['GET'])
def home():
    # 2. Render the HTML file
    return render_template('index.html') 

@app.route('/predict', methods=['POST'])
def predict():
    # ... (predict function remains exactly the same) ...
    try:
        data = request.get_json()
        
        if not data or 'features' not in data:
            return jsonify({'error': "Invalid input. JSON must contain 'features' key."}), 400
        
        features = data['features']
        
        if len(features) != len(model_features):
            return jsonify({
                'error': f"Expected {len(model_features)} features, but got {len(features)}."
            }), 400
            
        input_df = pd.DataFrame([features], columns=model_features)
        
        prediction_index = model.predict(input_df)[0]
        prediction_label = label_encoder.inverse_transform([prediction_index])[0]
        
        probabilities = model.predict_proba(input_df)[0]
        probs_dict = {label_encoder.classes_[i]: float(prob) for i, prob in enumerate(probabilities)}

        return jsonify({
            'prediction': prediction_label,
            'confidence': float(probabilities[prediction_index]),
            'probabilities': probs_dict
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    load_artifacts()
    if model:
        app.run(debug=True, port=5000)
    else:
        print("Model could not be loaded. Server not started.")