"""
CIFAR-10 Image Classifier - Flask Web Application
Model Accuracy: 90.75%
"""

from flask import Flask, render_template, request, jsonify
import numpy as np
import cv2
import os
import base64
import io
from PIL import Image
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.layers import Dense
from werkzeug.utils import secure_filename
import matplotlib.pyplot as plt

# Suppress TensorFlow warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# ============================================
# CONFIGURATION
# ============================================

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max
app.config['ALLOWED_EXTENSIONS'] = {'png', 'jpg', 'jpeg', 'bmp'}

# Load normalization parameters
try:
    MEAN = np.load('cifar10_mean.npy')
    STD = np.load('cifar10_std.npy')
    print(f"✅ Loaded normalization: Mean={MEAN:.2f}, Std={STD:.2f}")
except:
    MEAN = 120.7075
    STD = 64.15
    print(f"⚠️ Using default normalization: Mean={MEAN:.2f}, Std={STD:.2f}")

# Class names
CLASS_NAMES = ['airplane', 'automobile', 'bird', 'cat', 'deer',
               'dog', 'frog', 'horse', 'ship', 'truck']

# ============================================
# TEMPLATE CONTEXT PROCESSOR (Moved before model loading)
# ============================================

@app.context_processor
def utility_processor():
    """Inject custom functions into template context"""
    def get_class_emoji(class_name):
        emoji_map = {
            'airplane': '✈️',
            'automobile': '🚗',
            'bird': '🐦',
            'cat': '🐱',
            'deer': '🦌',
            'dog': '🐕',
            'frog': '🐸',
            'horse': '🐴',
            'ship': '🚢',
            'truck': '🚚'
        }
        return emoji_map.get(class_name.lower(), '📦')
    
    return dict(get_class_emoji=get_class_emoji)

# ============================================
# FIXED MODEL LOADING
# ============================================

# Custom Dense layer for compatibility
class CompatibleDense(Dense):
    def __init__(self, *args, **kwargs):
        # Remove quantization_config if present (causes issues in older TF)
        kwargs.pop('quantization_config', None)
        super().__init__(*args, **kwargs)

def load_model_safe(model_path):
    """Safely load model across different TensorFlow versions"""
    print("Loading model...")
    
    try:
        # Try normal loading first
        model = load_model(model_path)
        print("✅ Model loaded normally")
        return model
    except TypeError as e:
        if 'quantization_config' in str(e):
            print("⚠️ Version mismatch detected, using compatibility mode...")
            
            # Load with custom objects
            custom_objects = {
                'Dense': CompatibleDense,
            }
            
            model = load_model(model_path, 
                              custom_objects=custom_objects,
                              compile=False)
            
            # Recompile
            model.compile(optimizer='adam',
                         loss='categorical_crossentropy',
                         metrics=['accuracy'])
            
            print("✅ Model loaded in compatibility mode")
            return model
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        raise

# Load the model
try:
    model = load_model_safe('cifar10_cnn_model.h5')
    print("✅ Model ready for predictions!")
except Exception as e:
    print(f"❌ Failed to load model: {e}")
    model = None

# Create upload folder
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# ============================================
# HELPER FUNCTIONS
# ============================================

def allowed_file(filename):
    """Check if file extension is allowed"""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']

def preprocess_image(image_data):
    """Preprocess image for model prediction"""
    # Convert to numpy array
    nparr = np.frombuffer(image_data, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    # Convert BGR to RGB
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Resize to 32x32
    img_resized = cv2.resize(img, (32, 32))
    
    # Apply Z-score normalization
    img_float = img_resized.astype('float32')
    img_normalized = (img_float - MEAN) / (STD + 1e-7)
    
    # Add batch dimension
    img_batch = np.expand_dims(img_normalized, axis=0)
    
    return img_batch, img_resized

def create_probability_plot(probabilities):
    """Create probability bar chart"""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Sort probabilities
    sorted_idx = np.argsort(probabilities)[::-1]
    sorted_probs = probabilities[sorted_idx]
    sorted_names = [CLASS_NAMES[i] for i in sorted_idx]
    
    # Create bars
    colors = plt.cm.Greens(np.linspace(0.8, 0.3, 10))
    bars = ax.barh(range(10), sorted_probs, color=colors)
    ax.set_yticks(range(10))
    ax.set_yticklabels(sorted_names)
    ax.set_xlabel('Probability')
    ax.set_title('Class Probabilities')
    ax.set_xlim(0, 1)
    
    # Add labels
    for i, (bar, prob) in enumerate(zip(bars, sorted_probs)):
        ax.text(prob + 0.01, bar.get_y() + bar.get_height()/2,
                f'{prob:.1%}', va='center')
    
    plt.tight_layout()
    
    # Convert to base64
    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=100)
    buf.seek(0)
    plot_base64 = base64.b64encode(buf.read()).decode('utf-8')
    plt.close()
    
    return plot_base64

# ============================================
# ROUTES
# ============================================

@app.route('/')
def index():
    """Home page"""
    return render_template('index.html', classes=CLASS_NAMES)

@app.route('/predict', methods=['POST'])
def predict():
    """Handle prediction requests"""
    
    if model is None:
        return jsonify({'error': 'Model not loaded'}), 500
    
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    
    file = request.files['file']
    
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    if not allowed_file(file.filename):
        return jsonify({'error': 'Invalid file type'}), 400
    
    try:
        # Read file
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        # Read and preprocess
        with open(filepath, 'rb') as f:
            img_data = f.read()
        
        img_batch, img_resized = preprocess_image(img_data)
        
        # Predict
        predictions = model.predict(img_batch, verbose=0)
        predicted_idx = np.argmax(predictions)
        confidence = float(np.max(predictions))
        probabilities = predictions[0].tolist()
        
        # Create probability plot
        plot_base64 = create_probability_plot(predictions[0])
        
        # Get top 3 predictions
        top_3_idx = np.argsort(predictions[0])[-3:][::-1]
        top_3 = [
            {'class': CLASS_NAMES[int(idx)], 'probability': float(predictions[0][idx])}
            for idx in top_3_idx
        ]
        
        # Convert uploaded image to base64 for display
        img_base64 = base64.b64encode(img_data).decode('utf-8')
        
        # Convert resized image to base64
        _, buffer = cv2.imencode('.png', cv2.cvtColor(img_resized, cv2.COLOR_RGB2BGR))
        resized_base64 = base64.b64encode(buffer).decode('utf-8')
        
        return jsonify({
            'success': True,
            'prediction': CLASS_NAMES[predicted_idx],
            'confidence': confidence,
            'probabilities': probabilities,
            'top_3': top_3,
            'image': img_base64,
            'resized_image': resized_base64,
            'plot': plot_base64,
            'all_probabilities': {CLASS_NAMES[i]: probabilities[i] for i in range(10)}
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500
    
    finally:
        # Clean up uploaded file
        if os.path.exists(filepath):
            os.remove(filepath)

@app.route('/health')
def health():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None,
        'tf_version': tf.__version__
    })

# ============================================
# RUN APPLICATION
# ============================================

if __name__ == '__main__':
    print(f"TensorFlow version: {tf.__version__}")
    app.run(debug=True, host='0.0.0.0', port=5000)