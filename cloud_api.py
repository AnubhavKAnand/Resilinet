"""
cloud_api.py
============
ResiliNet — Local Cloud API Fallback
Wraps the CloudProcessor in a lightweight Flask server to bypass Azure ML quota limits.
"""

from flask import Flask, request, jsonify
import logging
from cloud_receiver import CloudProcessor, L_CUT, NUM_CLASSES

app = Flask(__name__)
logging.basicConfig(level=logging.INFO)

# Initialize the heavy PyTorch model once when the server starts
print("\n[+] Booting up ResiliNet Cloud Backend...")
processor = CloudProcessor(l_cut=L_CUT, num_classes=NUM_CLASSES)
print("[+] Cloud API Ready! Listening for drone telemetry...\n")

@app.route('/score', methods=['POST'])
def score():
    try:
        payload = request.get_json()
        if not payload:
            return jsonify({"error": "No JSON payload provided"}), 400
            
        # Pass the smashed data to the PyTorch receiver
        result = processor.process_payload(payload)
        return jsonify(result), 200
        
    except Exception as e:
        logging.exception("Error processing payload")
        return jsonify({"error": str(e), "status": "failed"}), 500

@app.route('/train_demo', methods=['POST'])
def train_demo():
    try:
        body = request.get_json()
        if not body:
            return jsonify({"error": "No JSON payload provided"}), 400

        dummy_label = int(body.get("dummy_label", 0))
        # Strip the extra key before passing to train_step
        payload = {k: v for k, v in body.items() if k != "dummy_label"}

        loss_val = processor.train_step(payload, dummy_label)
        return jsonify({"status": "success", "loss": round(loss_val, 6)}), 200

    except Exception as e:
        logging.exception("Error during train_demo")
        return jsonify({"error": str(e), "status": "failed"}), 500
    
if __name__ == '__main__':
    # Run on port 5001 to avoid conflicting with Streamlit (8501)
    app.run(host='0.0.0.0', port=5001, debug=False)