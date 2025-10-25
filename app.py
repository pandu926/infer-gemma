#!/usr/bin/env python3
"""
Gemma 3 1B Web Interface
Simple Flask web app for Gemma inference
"""

from flask import Flask, render_template, request, jsonify
from inference import GemmaInference
import os

app = Flask(__name__)

# Initialize Gemma model
print("Initializing Gemma model...")
gemma = GemmaInference()

@app.route('/')
def index():
    """Serve main page"""
    return render_template('index.html')

@app.route('/generate', methods=['POST'])
def generate():
    """Handle text generation request"""
    try:
        data = request.json
        prompt = data.get('prompt', '')

        if not prompt:
            return jsonify({'error': 'Prompt tidak boleh kosong'}), 400

        # Get parameters with defaults
        max_tokens = data.get('max_tokens', 256)
        temperature = data.get('temperature', 0.7)

        # Generate response
        response = gemma.generate(
            prompt=prompt,
            max_tokens=max_tokens,
            temperature=temperature
        )

        return jsonify({
            'success': True,
            'response': response
        })

    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/health')
def health():
    """Health check endpoint"""
    return jsonify({'status': 'ok', 'model': 'Gemma 3 1B INT4'})

if __name__ == '__main__':
    print("\n" + "=" * 60)
    print("Gemma 3 1B Web Interface")
    print("=" * 60)
    print("Starting server...")
    print("Access the web interface at: http://localhost:5000")
    print("Press Ctrl+C to stop")
    print("=" * 60 + "\n")

    app.run(host='0.0.0.0', port=5000, debug=False)
