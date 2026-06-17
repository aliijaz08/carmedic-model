from flask import Flask, request, jsonify
from decimal import Decimal, ROUND_HALF_UP
import joblib
import numpy as np
import pandas as pd

app = Flask(__name__)

model        = joblib.load('model.pkl')
target_means = joblib.load('target_means.pkl')   # {col: {value: mean_cost}}
global_mean  = joblib.load('global_mean.pkl')    # fallback for unseen values
valid_values = joblib.load('valid_values.pkl')   # {brands: [...], ...}
_parts_ratio = joblib.load('parts_ratio.pkl')

print(f"Model loaded. Parts ratio: {_parts_ratio:.3f}")

REQUIRED_FIELDS = ['brand', 'model', 'year', 'fuel', 'problem_type', 'severity']
SEVERITY_ORD    = {'Minor': 1, 'Moderate': 2, 'Severe': 3}


def validate_field(value, field_name, valid_list):
    if value not in valid_list:
        raise ValueError(
            f"'{value}' is not a valid {field_name}. "
            f"Valid options: {sorted(valid_list)}"
        )


def target_encode(col, value):
    return target_means.get(col, {}).get(value, global_mean)


@app.route('/')
def home():
    return jsonify({'status': 'CarMedic API is running!', 'version': '2.0'})


@app.route('/options', methods=['GET'])
def options():
    """Returns all valid values for each input field — use this to populate dropdowns."""
    return jsonify(valid_values)


@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json(silent=True)
    if not data:
        return jsonify({'success': False, 'error': 'Request body must be valid JSON'}), 400

    missing = [f for f in REQUIRED_FIELDS if f not in data]
    if missing:
        return jsonify({'success': False, 'error': f'Missing required fields: {missing}'}), 400

    try:
        brand        = data['brand']
        car_model    = data['model']
        year         = int(data['year'])
        fuel         = data['fuel']
        problem_type = data['problem_type']
        severity     = data['severity']

        validate_field(brand,        'brand',        valid_values['brands'])
        validate_field(car_model,    'model',        valid_values['models'])
        validate_field(fuel,         'fuel',         valid_values['fuels'])
        validate_field(problem_type, 'problem_type', valid_values['problem_types'])
        validate_field(severity,     'severity',     valid_values['severities'])

        car_age      = 2024 - year
        severity_ord = SEVERITY_ORD[severity]

        brand_te    = target_encode('brand',        brand)
        model_te    = target_encode('model',        car_model)
        fuel_te     = target_encode('fuel',         fuel)
        problem_te  = target_encode('problem_type', problem_type)

        features = pd.DataFrame(
            [[brand_te, model_te, car_age, fuel_te, problem_te, severity_ord]],
            columns=['brand_te', 'model_te', 'car_age', 'fuel_te', 'problem_type_te', 'severity_ord']
        )

        log_prediction = float(model.predict(features)[0])
        prediction     = np.exp(log_prediction)   # undo log transform

        # Decimal arithmetic so parts + labour == total exactly
        TWO_DP     = Decimal('0.01')
        total_dec  = Decimal(str(prediction)).quantize(TWO_DP, rounding=ROUND_HALF_UP)
        parts_dec  = (total_dec * Decimal(str(_parts_ratio))).quantize(TWO_DP, rounding=ROUND_HALF_UP)
        labour_dec = total_dec - parts_dec

        return jsonify({
            'success':      True,
            'brand':        brand,
            'model':        car_model,
            'problem_type': problem_type,
            'severity':     severity,
            'parts_cost':   float(parts_dec),
            'labour_cost':  float(labour_dec),
            'total_cost':   float(total_dec),
            'currency':     'PKR'
        })

    except ValueError as e:
        return jsonify({'success': False, 'error': str(e)}), 400
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)
