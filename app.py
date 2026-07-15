import os
import re
import pickle
import requests
from pathlib import Path
import json
import pandas as pd
import numpy as np
from flask import Flask, render_template, request, jsonify, session
from werkzeug.utils import secure_filename
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import time
import hashlib
import random

# Optional Gemini client
try:
    from google import genai
except Exception:
    genai = None

app = Flask(__name__)
app.secret_key = os.urandom(24).hex()  # Generate a secure random key
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Create upload directory
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# API Keys
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "AIzaSyD-hdWiQddkfFlkm1C4xmNjecncOhWtFYQ")
GOOGLE_MAPS_API_KEY = os.environ.get("GOOGLE_MAPS_API_KEY", "AIzaSyAZopCkA2QsYvjrifQJ5x32bi7HU4_LX4M")

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp', 'tiff'}

# Recipe caching and rate limiting
recipe_cache = {}
last_api_call = 0
MIN_API_INTERVAL = 2  # Minimum seconds between API calls

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def clean_line(line: str) -> str:
    if line is None:
        return ""
    return re.sub(r'^[\-\*\•\u2022\s\d\.\)]+', '', line).strip()

def get_cache_key(vegetable, state, category_type):
    key_str = f"{vegetable}_{state}_{category_type}"
    return hashlib.md5(key_str.encode()).hexdigest()

def get_cached_recipes(vegetable, state, category_type):
    """Cache recipes to avoid repeated API calls"""
    cache_key = get_cache_key(vegetable, state, category_type)
    if cache_key in recipe_cache:
        cached_data = recipe_cache[cache_key]
        # Check if cache is not too old (24 hours)
        if time.time() - cached_data['timestamp'] < 86400:
            return cached_data['data']
    return None

def set_cached_recipes(vegetable, state, category_type, data):
    cache_key = get_cache_key(vegetable, state, category_type)
    recipe_cache[cache_key] = {
        'data': data,
        'timestamp': time.time()
    }

def rate_limit_api():
    """Implement rate limiting to avoid 429 errors"""
    global last_api_call
    current_time = time.time()
    time_since_last_call = current_time - last_api_call
    
    if time_since_last_call < MIN_API_INTERVAL:
        sleep_time = MIN_API_INTERVAL - time_since_last_call
        time.sleep(sleep_time)
    
    last_api_call = time.time()

# =========================
# LOAD MODEL AND CLASS LABELS
# =========================
def load_classifier(checkpoint_path: str):
    try:
        model = tf.keras.models.load_model(checkpoint_path)
        
        # Load class indices
        class_indices_path = "class_indices.json"
        if not Path(class_indices_path).exists():
            possible_paths = [
                "class_indices.json",
                "class_labels.json",
                checkpoint_path.replace(".h5", "_class_indices.json"),
                checkpoint_path.replace(".h5", "_classes.json")
            ]
            for path in possible_paths:
                if Path(path).exists():
                    class_indices_path = path
                    break
        
        if Path(class_indices_path).exists():
            with open(class_indices_path, "r") as f:
                class_indices = json.load(f)
            class_names = {v: k for k, v in class_indices.items()}
            class_names_list = [class_names[i] for i in range(len(class_names))]
        else:
            pkl_try = checkpoint_path.replace(".h5", "_class_names.pkl")
            if Path(pkl_try).exists():
                with open(pkl_try, 'rb') as f:
                    class_names_list = pickle.load(f)
            else:
                csv_try = "vegetables_110_nutrients.csv"
                if Path(csv_try).exists():
                    df_csv = pd.read_csv(csv_try)
                    if len(df_csv.columns) > 0:
                        class_names_list = df_csv.iloc[:, 0].ast(str).tolist()
                else:
                    class_names_list = [f"Class_{i}" for i in range(model.output_shape[-1])]
        
        return model, class_names_list, "tensorflow"
    
    except Exception as e:
        raise ValueError(f"Error loading TensorFlow model: {e}")

# =========================
# PREDICT VEGETABLE
# =========================
def predict_from_image(model_obj, class_names, image_path: str, framework="tensorflow"):
    p = Path(image_path)
    if not p.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    img = image.load_img(image_path, target_size=(64, 64))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) / 255.0

    predictions = model_obj.predict(img_array)
    predicted_index = np.argmax(predictions[0])
    
    if isinstance(class_names, dict):
        predicted_label = class_names.get(predicted_index, f"Class_{predicted_index}")
    elif isinstance(class_names, list) and predicted_index < len(class_names):
        predicted_label = class_names[predicted_index]
    else:
        predicted_label = f"Class_{predicted_index}"
    
    confidence = float(predictions[0][predicted_index])

    return predicted_label, confidence

# =========================
# VEGETABLE DATABASE
# =========================
def load_veg_db(vectorizer_path='veg_lr_cluster_vectorizer.pkl', dataset_path='vegetables_110_nutrients.csv'):
    if not Path(vectorizer_path).exists():
        raise FileNotFoundError(f"Vectorizer not found: {vectorizer_path}")
    if not Path(dataset_path).exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")
    
    with open(vectorizer_path, 'rb') as f:
        vectorizer = pickle.load(f)
    df = pd.read_csv(dataset_path)
    veg_col = None
    for c in df.columns:
        if df[c].dtype == object:
            veg_col = c
            break
    if veg_col is None:
        raise ValueError("Could not detect vegetable name column in dataset")
    return vectorizer, df, veg_col

def get_veg_details(vectorizer, df, veg_col, name: str, threshold=0.1):
    from sklearn.metrics.pairwise import cosine_similarity
    
    exact_match = df[df[veg_col].str.lower() == name.lower()]
    if not exact_match.empty:
        details = exact_match.iloc[0].to_dict()
        return filter_details(details), 1.0
    
    name_vec = vectorizer.transform([name.lower()])
    X = vectorizer.transform(df[veg_col].str.lower())
    sim = cosine_similarity(name_vec, X)
    idx = sim.argmax()
    similarity_score = float(sim[0][idx])
    
    if similarity_score < threshold:
        return None, similarity_score
    
    details = df.iloc[idx].to_dict()
    return filter_details(details), similarity_score

def filter_details(details):
    filtered = {}
    for k, v in details.items():
        if isinstance(v, (int, float)):
            if v is not None and not (isinstance(v, float) and pd.isna(v)):
                filtered[k] = v
        elif isinstance(v, str):
            s = v.strip()
            if s and s.lower() not in ("0 mg", "0", "nan", "", "0.0"):
                filtered[k] = s
    return filtered

# =========================
# LOCATION DETECTION - IMPROVED WITH MULTIPLE FALLBACKS
# =========================
def get_location_details():
    """
    Enhanced location detection with multiple fallback strategies:
    1. Try multiple IP geolocation services
    2. Use browser geolocation if available via session
    3. Use manual location selection from user
    4. Use default location as last resort
    """
    location_info = {
        'country': 'Unknown',
        'state': 'Unknown', 
        'district': 'Unknown',
        'city': 'Unknown',
        'coordinates': '',
        'languages': ['English'],
        'source': 'unknown',
        'accuracy': 'low'
    }
    
    # Strategy 1: Check if user manually selected location
    manual_location = session.get('user_location')
    if manual_location:
        location_info.update(manual_location)
        location_info['source'] = 'manual'
        location_info['accuracy'] = 'high'
        return location_info
    
    # Strategy 2: Check session for previously detected location
    cached_location = session.get('detected_location')
    if cached_location:
        location_info.update(cached_location)
        location_info['source'] = 'cached'
        location_info['accuracy'] = 'medium'
        return location_info
    
    # Strategy 3: Try IP-based geolocation with multiple services
    ip_location = get_location_from_ip_services()
    if ip_location and ip_location.get('country') != 'Unknown':
        location_info.update(ip_location)
        location_info['source'] = 'ip_geolocation'
        location_info['accuracy'] = 'medium'
        # Cache the detected location
        session['detected_location'] = ip_location
        return location_info
    
    # Strategy 4: Use default location (India as fallback for recipe context)
    default_location = get_default_location()
    location_info.update(default_location)
    location_info['source'] = 'default'
    location_info['accuracy'] = 'low'
    
    return location_info

def get_location_from_ip_services():
    """Try multiple IP geolocation services with better error handling"""
    services = [
        {
            'url': 'https://ipinfo.io/json',
            'parser': lambda data: {
                'country': data.get('country', 'Unknown'),
                'state': data.get('region', 'Unknown'),
                'city': data.get('city', 'Unknown'),
                'coordinates': data.get('loc', ''),
                'district': data.get('city', 'Unknown')
            }
        },
        {
            'url': 'https://ipapi.co/json/',
            'parser': lambda data: {
                'country': data.get('country_name', 'Unknown'),
                'state': data.get('region', 'Unknown'),
                'city': data.get('city', 'Unknown'),
                'coordinates': f"{data.get('latitude', '')},{data.get('longitude', '')}",
                'district': data.get('city', 'Unknown')
            }
        },
        {
            'url': 'http://ip-api.com/json/',
            'parser': lambda data: {
                'country': data.get('country', 'Unknown'),
                'state': data.get('regionName', 'Unknown'),
                'city': data.get('city', 'Unknown'),
                'coordinates': f"{data.get('lat', '')},{data.get('lon', '')}",
                'district': data.get('city', 'Unknown')
            }
        },
        {
            'url': 'https://api.ipgeolocation.io/ipgeo?apiKey=demo',  # Free tier
            'parser': lambda data: {
                'country': data.get('country_name', 'Unknown'),
                'state': data.get('state_prov', 'Unknown'),
                'city': data.get('city', 'Unknown'),
                'coordinates': f"{data.get('latitude', '')},{data.get('longitude', '')}",
                'district': data.get('district', 'Unknown')
            }
        }
    ]
    
    for service in services:
        try:
            response = requests.get(service['url'], timeout=5)
            if response.status_code == 200:
                data = response.json()
                location_data = service['parser'](data)
                
                # Validate we got meaningful data
                if (location_data['country'] != 'Unknown' and 
                    location_data['state'] != 'Unknown'):
                    print(f"Location detected via {service['url']}: {location_data}")
                    return location_data
                    
        except requests.exceptions.Timeout:
            print(f"Timeout connecting to {service['url']}")
            continue
        except requests.exceptions.RequestException as e:
            print(f"Error connecting to {service['url']}: {e}")
            continue
        except json.JSONDecodeError:
            print(f"Invalid JSON from {service['url']}")
            continue
        except Exception as e:
            print(f"Unexpected error with {service['url']}: {e}")
            continue
    
    return None

def get_default_location():
    """Return a sensible default location (India-focused for recipes)"""
    return {
        'country': 'India',
        'state': 'Maharashtra', 
        'district': 'Mumbai',
        'city': 'Mumbai',
        'coordinates': '19.0760,72.8777',
        'languages': ['Hindi', 'English', 'Marathi']
    }

def detect_location_from_browser():
    """
    This function would be called from the frontend JavaScript
    using browser's geolocation API and then sent to the backend
    """
    # This is a placeholder - actual implementation would be in JavaScript
    # and the data would be sent via AJAX to a dedicated endpoint
    pass

# =========================
# LOCATION MANAGEMENT ROUTES
# =========================
@app.route('/set_location', methods=['POST'])
def set_user_location():
    """Allow users to manually set their location"""
    try:
        location_data = request.get_json()
        if not location_data:
            return jsonify({'error': 'No location data provided'})
        
        # Validate required fields
        required_fields = ['country', 'state']
        for field in required_fields:
            if field not in location_data or not location_data[field]:
                return jsonify({'error': f'Missing required field: {field}'})
        
        # Set languages based on country
        country = location_data['country']
        location_data['languages'] = get_languages_for_country(country)
        location_data['source'] = 'manual'
        
        # Store in session
        session['user_location'] = location_data
        
        return jsonify({
            'success': True,
            'message': 'Location set successfully',
            'location': location_data
        })
        
    except Exception as e:
        return jsonify({'error': f'Failed to set location: {str(e)}'})

@app.route('/detect_location', methods=['POST'])
def detect_location():
    """Endpoint for browser-based location detection"""
    try:
        location_data = request.get_json()
        if not location_data:
            return jsonify({'error': 'No location data provided'})
        
        # Process browser geolocation data
        processed_location = {
            'country': location_data.get('country', 'Unknown'),
            'state': location_data.get('region', 'Unknown'),
            'city': location_data.get('city', 'Unknown'),
            'coordinates': f"{location_data.get('latitude', '')},{location_data.get('longitude', '')}",
            'district': location_data.get('city', 'Unknown'),
            'source': 'browser_geolocation',
            'accuracy': 'high'
        }
        
        # Set languages based on country
        country = processed_location['country']
        processed_location['languages'] = get_languages_for_country(country)
        
        # Store in session
        session['detected_location'] = processed_location
        
        return jsonify({
            'success': True,
            'message': 'Location detected successfully',
            'location': processed_location
        })
        
    except Exception as e:
        return jsonify({'error': f'Failed to detect location: {str(e)}'})

@app.route('/get_location')
def get_current_location():
    """Return current location information"""
    location_info = get_location_details()
    return jsonify({
        'success': True,
        'location': location_info
    })

def get_languages_for_country(country):
    """Get common languages for a country"""
    country_languages = {
        'IN': ['Hindi', 'English', 'Tamil', 'Telugu', 'Kannada', 'Malayalam', 'Bengali', 'Marathi', 'Gujarati'],
        'US': ['English', 'Spanish'],
        'UK': ['English'],
        'CA': ['English', 'French'],
        'AU': ['English'],
        'DE': ['German'],
        'FR': ['French'],
        'IT': ['Italian'],
        'ES': ['Spanish'],
        'CN': ['Chinese'],
        'JP': ['Japanese'],
        'KR': ['Korean'],
        'PK': ['Urdu', 'English'],
        'BD': ['Bengali', 'English'],
        'LK': ['Sinhala', 'Tamil', 'English'],
        'NP': ['Nepali', 'English'],
        'BT': ['Dzongkha', 'English'],
        'MV': ['Dhivehi', 'English'],
        'MY': ['Malay', 'English', 'Chinese', 'Tamil'],
        'SG': ['English', 'Malay', 'Chinese', 'Tamil']
    }
    
    # Map country names to codes
    country_code_map = {
        'India': 'IN', 'United States': 'US', 'United Kingdom': 'UK',
        'Canada': 'CA', 'Australia': 'AU', 'Germany': 'DE', 'France': 'FR',
        'Italy': 'IT', 'Spain': 'ES', 'China': 'CN', 'Japan': 'JP',
        'South Korea': 'KR', 'Pakistan': 'PK', 'Bangladesh': 'BD',
        'Sri Lanka': 'LK', 'Nepal': 'NP', 'Bhutan': 'BT', 'Maldives': 'MV',
        'Malaysia': 'MY', 'Singapore': 'SG'
    }
    
    country_code = country_code_map.get(country, country)
    return country_languages.get(country_code, ['English'])

# =========================
# GEMINI FUNCTIONS - WITH RATE LIMITING
# =========================
def init_gemini_client():
    if genai is None:
        return None
    key = GEMINI_API_KEY or None
    if not key or "YOUR_GEMINI" in key or key.strip() == "":
        return None
    try:
        client = genai.Client(api_key=key)
        return client
    except Exception:
        return None

def safe_gemini_call(client, prompt, max_retries=3):
    """Make Gemini API calls with rate limiting and retries"""
    for attempt in range(max_retries):
        try:
            rate_limit_api()  # Apply rate limiting
            resp = client.models.generate_content(model="gemini-2.0-flash", contents=prompt)
            return resp.text
        except Exception as e:
            if "429" in str(e) and attempt < max_retries - 1:
                # Exponential backoff for rate limits
                wait_time = (2 ** attempt) + random.uniform(0, 1)
                print(f"Rate limit hit, waiting {wait_time:.2f} seconds before retry {attempt + 1}")
                time.sleep(wait_time)
                continue
            else:
                raise e
    return None

def get_recipe_categories_gemini(client, vegetable_name, location_info, language="English"):
    country = location_info.get('country', '')
    state = location_info.get('state', '')
    district = location_info.get('district', '')
    
    # Check if vegetable can be used in sweets
    sweet_vegetables = ['carrot', 'pumpkin', 'sweet potato', 'beetroot', 'corn', 'potato', 'coconut', 
                       'gourd', 'ash gourd', 'bottle gourd', 'ridge gourd', 'pointed gourd', 'yam',
                       'raw banana', 'plantain', 'jackfruit', 'mango', 'banana', 'apple', 'pineapple']
    can_make_sweets = any(sweet_veg in vegetable_name.lower() for sweet_veg in sweet_vegetables)
    
    # Handle location information
    if state != 'Unknown' and country != 'Unknown':
        region_info = f"{state}, {country}"
    elif country != 'Unknown':
        region_info = country
    else:
        region_info = "global cuisine"
    
    prompt = f"""
For the vegetable "{vegetable_name}" used in {region_info}, provide 15-20 authentic regional recipe names grouped into these categories:
1) Curries & Gravies (3-5)
2) Fry & Roast Items (3-5) 
3) Snacks & Starters (3-4)
4) Rice & Biryani (2-3)
5) Salads & Raitas (2-3)
{"6) Sweets & Desserts (2-3)" if can_make_sweets else ""}

IMPORTANT: 
- Focus on recipes specific to {region_info}. Include local names and traditional cooking methods.
- Use authentic regional names.
- Keep recipe names simple and clear.

Return plain text with category headers and one recipe per line, like:

Curries & Gravies:
- Tomato Curry
- Tomato Kuzhambu

Use local/regional names where relevant and output in {language}. No extra commentary.
    """.strip()
    
    try:
        return safe_gemini_call(client, prompt)
    except Exception as e:
        print(f"Gemini API error: {e}")
        return f"ERROR: {e}"

# ... [Rest of the Gemini functions remain the same] ...

def get_recipe_time_estimation(client, recipe_name, vegetable_name):
    """Get estimated cooking time for a recipe using Gemini"""
    prompt = f"""
For the recipe "{recipe_name}" using {vegetable_name}, provide ONLY the estimated time in this exact JSON format:
{{
    "preparation_time": X,
    "cooking_time": Y,
    "total_time": Z
}}

Where:
- preparation_time: time in minutes for preparation (chopping, marinating, etc.)
- cooking_time: time in minutes for actual cooking
- total_time: sum of preparation_time and cooking_time

Be realistic and consider this is home cooking. Return ONLY the JSON, no other text.
    """.strip()
    
    try:
        response_text = safe_gemini_call(client, prompt)
        if not response_text:
            return {'preparation': 15, 'cooking': 20, 'total': 35}
            
        # Extract JSON from response
        json_match = re.search(r'\{.*\}', response_text, re.DOTALL)
        if json_match:
            time_data = json.loads(json_match.group())
            return {
                'preparation': time_data.get('preparation_time', 15),
                'cooking': time_data.get('cooking_time', 20),
                'total': time_data.get('total_time', 35)
            }
        else:
            # Fallback if JSON parsing fails
            return {'preparation': 15, 'cooking': 20, 'total': 35}
            
    except Exception as e:
        print(f"Error getting time estimation: {e}")
        return {'preparation': 15, 'cooking': 20, 'total': 35}

def get_complete_recipe_gemini(client, recipe_name, vegetable_name, servings=2, language="English"):
    prompt = f"""
Provide a complete, beginner-friendly recipe for "{recipe_name}" using "{vegetable_name}" in {language}. Use home cooking measurements.

MUST FOLLOW THIS EXACT SECTION FORMAT:

PREPARATION_TIPS:
- Tip 1
- Tip 2

INGREDIENTS for {servings} people:
- Ingredient 1 — quantity
- Ingredient 2 — quantity

PROCEDURE:
Step 1: detailed step
Step 2: detailed step

ESTIMATED_TOTAL_TIME:
- Preparation: X minutes
- Cooking: Y minutes
- Total: Z minutes

FINAL_TIPS:
- Serving suggestion
- Storage advice

HEALTH_BENEFITS:
- Benefit 1
- Benefit 2

HEALTH_CONSIDERATIONS:
- Consideration 1

Return only the recipe text in this exact format and in {language}.
    """.strip()
    try:
        return safe_gemini_call(client, prompt)
    except Exception as e:
        return f"ERROR: {e}"

def parse_recipe_categories(text: str):
    categories = {}
    current_category = None
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.endswith(':'):
            current_category = line.rstrip(':').strip()
            categories[current_category] = []
            continue
        if line.startswith('-'):
            item = clean_line(line)
            if current_category is None:
                current_category = "General"
                categories[current_category] = []
            if item and item not in categories[current_category]:
                categories[current_category].append(item)
        else:
            if line and current_category:
                item = clean_line(line)
                if item and item not in categories[current_category]:
                    categories[current_category].append(item)
    return categories

def parse_complete_recipe(text: str):
    sections = {
        'preparation_tips': [],
        'ingredients': [],
        'procedure': [],
        'estimated_time': {},
        'final_tips': [],
        'health_benefits': [],
        'health_considerations': []
    }
    current = None
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        low = line.lower()
        if low.startswith('preparation_tips') or low.startswith('preparation tips'):
            current = 'preparation_tips'
            continue
        if low.startswith('ingredients'):
            current = 'ingredients'
            continue
        if low.startswith('procedure'):
            current = 'procedure'
            continue
        if low.startswith('estimated_total_time') or low.startswith('estimated total time'):
            current = 'estimated_time'
            continue
        if low.startswith('final_tips') or low.startswith('final tips'):
            current = 'final_tips'
            continue
        if low.startswith('health_benefits') or low.startswith('health benefits'):
            current = 'health_benefits'
            continue
        if low.startswith('health_considerations') or low.startswith('health considerations'):
            current = 'health_considerations'
            continue
        if current is None:
            continue

        if current in ('preparation_tips', 'final_tips', 'ingredients', 'health_benefits', 'health_considerations'):
            if line.startswith('-'):
                sections[current].append(clean_line(line))
            else:
                sections[current].append(clean_line(line))
        elif current == 'procedure':
            step_text = re.sub(r'^(Step\s*\d+\:?\s*)', '', line, flags=re.IGNORECASE).strip()
            minutes = extract_time_minutes(step_text)
            sections['procedure'].append((step_text, minutes))
        elif current == 'estimated_time':
            m = re.match(r'[-\s]*([A-Za-z ]+)\s*:\s*([\d\.]+)\s*(h|hr|hour|hours|m|min|mins|minute|minutes)?', line, re.IGNORECASE)
            if m:
                k = m.group(1).strip().title()
                val = float(m.group(2))
                unit = m.group(3) or 'min'
                minutes = convert_to_minutes(val, unit)
                sections['estimated_time'][k] = minutes
    return sections

def extract_time_minutes(text: str):
    total = 0
    found = False
    for part in re.findall(r'(\d+(?:\.\d+)?(?:\s*-\s*\d+(?:\.\d+)?)?)\s*(h|hr|hour|hours|m|min|mins|minute|minutes)\b', text, re.IGNORECASE):
        numpart, unit = part
        if '-' in numpart:
            left = float(numpart.split('-')[0])
            minutes_val = convert_to_minutes(left, unit)
        else:
            minutes_val = convert_to_minutes(float(numpart), unit)
        total += minutes_val
        found = True
    if found:
        return int(round(total))
    return None

def convert_to_minutes(value: float, unit: str):
    unit = (unit or '').lower()
    if unit.startswith('h'):
        return int(round(value * 60))
    else:
        return int(round(value))

# =========================
# FLASK ROUTES - WITH BETTER ERROR HANDLING
# =========================
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return jsonify({'error': 'No file selected'})
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'})
    
    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        # Load classifier
        candidates = [
            "vegetable_classifier_7layer.h5",
            "vegetable_classifier_final.h5",
            "vegetable_classifier.pth",
            "vegetable_classifier.pt"
        ]
        classifier_path = None
        for c in candidates:
            if Path(c).exists():
                classifier_path = c
                break
        
        if classifier_path is None:
            return jsonify({'error': 'No classifier found'})
        
        try:
            model_obj, class_names, framework = load_classifier(classifier_path)
            predicted_veg, confidence = predict_from_image(model_obj, class_names, filepath, framework)
            
            # Store in session
            session['predicted_veg'] = predicted_veg
            session['confidence'] = confidence
            session['image_path'] = filename
            
            return jsonify({
                'success': True,
                'vegetable': predicted_veg,
                'confidence': f"{confidence:.1%}",
                'image_url': f'/static/uploads/{filename}'
            })
        except Exception as e:
            return jsonify({'error': str(e)})
    
    return jsonify({'error': 'Invalid file type'})

@app.route('/nutrients')
def get_nutrients():
    vegetable = session.get('predicted_veg')
    if not vegetable:
        return jsonify({'error': 'No vegetable predicted'})
    
    try:
        vectorizer, df, veg_col = load_veg_db()
        details, similarity = get_veg_details(vectorizer, df, veg_col, vegetable)
        
        if details:
            return jsonify({
                'success': True,
                'nutrients': details,
                'similarity': similarity
            })
        else:
            return jsonify({
                'error': f'No nutritional data found for {vegetable}',
                'similarity': similarity
            })
    except Exception as e:
        return jsonify({'error': str(e)})

@app.route('/recipes')
def get_recipes():
    vegetable = session.get('predicted_veg')
    if not vegetable:
        return jsonify({'error': 'No vegetable predicted'})
    
    try:
        location_info = get_location_details()
        gemini_client = init_gemini_client()
        
        # Get state with fallback
        state = location_info.get('state', 'Unknown')
        country = location_info.get('country', 'Unknown')
        location_source = location_info.get('source', 'unknown')
        
        # Create regional focus text
        if state != 'Unknown' and country != 'Unknown':
            regional_focus = f"{state}, {country}"
        elif country != 'Unknown':
            regional_focus = country
        else:
            regional_focus = "Global Cuisine"
        
        # Check cache first
        cached_recipes = get_cached_recipes(vegetable, regional_focus, 'main')
        
        if cached_recipes:
            recipe_categories_text = cached_recipes
            print("Using cached recipes")
        else:
            print("Generating new recipes")
            if gemini_client is None:
                # Use fallback if Gemini is not available
                recipe_categories = get_fallback_recipes_categories(vegetable)
                all_recipes = create_recipes_from_categories(recipe_categories, vegetable)
                
                session['all_recipes'] = all_recipes
                session['location_info'] = location_info
                
                return jsonify({
                    'success': True,
                    'recipes': all_recipes,
                    'location': location_info,
                    'regional_focus': regional_focus,
                    'location_source': location_source,
                    'message': 'Using pre-defined recipes (AI service unavailable)'
                })
            
            try:
                recipe_categories_text = get_recipe_categories_gemini(gemini_client, vegetable, location_info, 'English')
                if recipe_categories_text and not recipe_categories_text.startswith("ERROR"):
                    set_cached_recipes(vegetable, regional_focus, 'main', recipe_categories_text)
                else:
                    recipe_categories_text = None
            except Exception as e:
                print(f"Gemini API failed: {e}")
                recipe_categories_text = None
        
        if recipe_categories_text and not recipe_categories_text.startswith("ERROR"):
            recipe_categories = parse_recipe_categories(recipe_categories_text)
        else:
            # Use fallback recipes
            recipe_categories = get_fallback_recipes_categories(vegetable)
        
        all_recipes = create_recipes_from_categories(recipe_categories, vegetable, gemini_client)
        
        session['all_recipes'] = all_recipes
        session['location_info'] = location_info
        
        return jsonify({
            'success': True,
            'recipes': all_recipes,
            'location': location_info,
            'regional_focus': regional_focus,
            'location_source': location_source
        })
    except Exception as e:
        return jsonify({'error': str(e)})

def create_recipes_from_categories(recipe_categories, vegetable, gemini_client=None):
    """Create recipe objects from categories without excessive API calls"""
    all_recipes = []
    
    for category, recipes in recipe_categories.items():
        for recipe in recipes:
            # Use cached time estimation or default
            time_cache_key = f"{vegetable}_{recipe}_time"
            if time_cache_key in recipe_cache:
                estimated_time = recipe_cache[time_cache_key]
            else:
                # Use smart default times based on category
                estimated_time = get_smart_time_estimation(category, recipe)
                recipe_cache[time_cache_key] = estimated_time
            
            all_recipes.append({
                'name': recipe, 
                'category': category,
                'estimated_time': estimated_time,
                'is_sweet': 'sweet' in category.lower() or 'dessert' in category.lower()
            })
    
    return all_recipes

def get_smart_time_estimation(category, recipe_name):
    """Provide smart time estimations without API calls"""
    category_lower = category.lower()
    recipe_lower = recipe_name.lower()
    
    # Base times
    if 'sweet' in category_lower or 'dessert' in category_lower:
        return {'preparation': 20, 'cooking': 30, 'total': 50}
    elif 'curry' in category_lower or 'gravy' in category_lower:
        return {'preparation': 15, 'cooking': 25, 'total': 40}
    elif 'fry' in category_lower or 'roast' in category_lower:
        return {'preparation': 10, 'cooking': 15, 'total': 25}
    elif 'snack' in category_lower or 'starter' in category_lower:
        return {'preparation': 15, 'cooking': 20, 'total': 35}
    elif 'rice' in category_lower or 'biryani' in category_lower:
        return {'preparation': 20, 'cooking': 25, 'total': 45}
    elif 'salad' in category_lower or 'raita' in category_lower:
        return {'preparation': 10, 'cooking': 0, 'total': 10}
    elif 'pickle' in category_lower or 'chutney' in category_lower:
        return {'preparation': 15, 'cooking': 5, 'total': 20}
    else:
        return {'preparation': 15, 'cooking': 20, 'total': 35}

def get_fallback_recipes_categories(vegetable):
    """Provide fallback recipes when location detection or Gemini fails"""
    common_recipes = {
        'Curries & Gravies': [
            f'{vegetable} Curry',
            f'{vegetable} Masala',
            f'{vegetable} Gravy',
            f'{vegetable} Korma'
        ],
        'Fry & Roast Items': [
            f'Fried {vegetable}',
            f'Roasted {vegetable}',
            f'{vegetable} Stir Fry',
            f'{vegetable} Bhaji'
        ],
        'Snacks & Starters': [
            f'{vegetable} Pakora',
            f'{vegetable} Chips',
            f'{vegetable} Fritters'
        ],
        'Rice & Biryani': [
            f'{vegetable} Rice',
            f'{vegetable} Pulao',
            f'{vegetable} Biryani'
        ],
        'Salads & Raitas': [
            f'{vegetable} Salad',
            f'{vegetable} Raita'
        ],
        'Pickles & Chutneys': [
            f'{vegetable} Pickle',
            f'{vegetable} Chutney'
        ]
    }
    
    # Add sweets for suitable vegetables
    sweet_vegetables = ['carrot', 'pumpkin', 'sweet potato', 'beetroot', 'corn', 'potato']
    if any(sweet_veg in vegetable.lower() for sweet_veg in sweet_vegetables):
        common_recipes['Sweets & Desserts'] = [
            f'{vegetable} Halwa',
            f'{vegetable} Kheer',
            f'{vegetable} Sweet',
            f'{vegetable} Payasam'
        ]
    
    return common_recipes

@app.route('/recipe_details')
def get_recipe_details():
    recipe_name = request.args.get('recipe')
    vegetable = session.get('predicted_veg')
    servings = request.args.get('servings', 2, type=int)
    
    if not recipe_name or not vegetable:
        return jsonify({'error': 'Missing recipe or vegetable information'})
    
    try:
        gemini_client = init_gemini_client()
        if gemini_client is None:
            return jsonify({
                'success': True,
                'recipe_name': recipe_name,
                'sections': get_fallback_recipe_details(recipe_name, vegetable, servings),
                'servings': servings,
                'message': 'Using pre-defined recipe template'
            })
        
        complete_recipe_text = get_complete_recipe_gemini(gemini_client, recipe_name, vegetable, servings, 'English')
        if complete_recipe_text.startswith("ERROR"):
            return jsonify({
                'success': True,
                'recipe_name': recipe_name,
                'sections': get_fallback_recipe_details(recipe_name, vegetable, servings),
                'servings': servings,
                'message': 'Using pre-defined recipe template'
            })
        
        recipe_sections = parse_complete_recipe(complete_recipe_text)
        
        return jsonify({
            'success': True,
            'recipe_name': recipe_name,
            'sections': recipe_sections,
            'servings': servings
        })
    except Exception as e:
        return jsonify({
            'success': True,
            'recipe_name': recipe_name,
            'sections': get_fallback_recipe_details(recipe_name, vegetable, servings),
            'servings': servings,
            'message': 'Using pre-defined recipe template'
        })

def get_fallback_recipe_details(recipe_name, vegetable, servings):
    """Provide fallback recipe details when Gemini fails"""
    return {
        'preparation_tips': [
            f'Wash and clean {vegetable} thoroughly',
            f'Chop {vegetable} into even-sized pieces',
            'Keep all ingredients ready before starting'
        ],
        'ingredients': [
            f'500g {vegetable}, chopped',
            '2 tbsp oil',
            '1 tsp salt',
            '1 tsp turmeric powder',
            '1 tsp red chili powder',
            '2 tomatoes, chopped',
            '1 onion, finely chopped',
            '2 green chilies, slit',
            '1 tsp ginger-garlic paste',
            '1 tsp garam masala',
            'Fresh coriander for garnish'
        ],
        'procedure': [
            ('Heat oil in a pan and sauté onions until golden brown', 5),
            (f'Add ginger-garlic paste and sauté for 1 minute', 1),
            (f'Add tomatoes and cook until soft', 5),
            (f'Add all spices and mix well', 2),
            (f'Add {vegetable} and mix with masala', 2),
            (f'Add water and cook until {vegetable} is tender', 15),
            ('Garnish with fresh coriander and serve hot', 1)
        ],
        'estimated_time': {'Preparation': 15, 'Cooking': 25, 'Total': 40},
        'final_tips': [
            'Serve hot with rice or roti',
            'Can be stored in refrigerator for 2 days',
            'Adjust spices according to taste'
        ],
        'health_benefits': [
            f'{vegetable} is rich in vitamins and minerals',
            'Good source of dietary fiber',
            'Helps in digestion and weight management'
        ],
        'health_considerations': [
            'Moderate consumption is recommended',
            'Consult doctor for specific dietary needs'
        ]
    }

@app.route('/about')
def about_info():
    """Enhanced about information"""
    return jsonify({
        'app_name': 'MaSTER CHEF',
        'description': """
        MaSTER CHEF is an AI-powered culinary assistant that revolutionizes your cooking experience. 
        Our advanced machine learning technology identifies vegetables from images and generates 
        authentic regional recipes tailored to your location and preferences.
        """
    })

if __name__ == '__main__':
    app.run(debug=True)