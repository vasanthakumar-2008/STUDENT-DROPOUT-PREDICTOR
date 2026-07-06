import requests
import json

# This list contains 34 features matching your dataset columns
# Data taken from the first row of your dataset (excluding 'Target')
sample_features = [
    1, 8, 2, 11, 1, 1, 1, 1, 2, 6, 4, 1, 0, 1, 1, 1, 1, 19, 0, 0, 6, 14, 2, 
    10.0, 0, 0, 6, 6, 0, 0.0, 0, 13.9, -0.3, 0.79
]

url = 'http://localhost:5000/predict'
payload = {'features': sample_features}

try:
    response = requests.post(url, json=payload)
    print("Status Code:", response.status_code)
    
    if response.status_code == 200:
        print("Prediction Successful!")
        print(json.dumps(response.json(), indent=4))
    else:
        print("Error Response:")
        print(response.json())

except requests.exceptions.ConnectionError:
    print("Error: Could not connect to the server. Is app.py running?")