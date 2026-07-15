import os
import re
import pickle
import requests
from pathlib import Path
import json
import pandas as pd
import tkinter as tk
from tkinter import filedialog
import sys
import time
# TensorFlow imports
import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image
# Optional Gemini client; keep code tolerant if it's not installed
try:
    from google import genai
except Exception:
    genai = None
# Put your keys here (or export them as environment variables)
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "AIzaSyBggEH8iK71lBLNpl7Q0cBROBa6a9wrZUg")
GOOGLE_MAPS_API_KEY = os.environ.get("GOOGLE_MAPS_API_KEY", "AIzaSyAZopCkA2QsYvjrifQJ5x32bi7HU4_LX4M")

BOLD = '\033[1m'
RESET = '\033[0m'

def clean_line(line: str) -> str:
    if line is None:
        return ""
    return re.sub(r'^[\-\*\•\u2022\s\d\.\)]+', '', line).strip()

def select_image_file():
    root = tk.Tk()
    root.withdraw()
    root.attributes('-topmost', True)
    file_types = [
        ("Image files", "*.jpg *.jpeg *.png *.bmp *.tiff *.tif"),
        ("JPEG files", "*.jpg *.jpeg"),
        ("PNG files", "*.png"),
        ("All files", "*.*")
    ]
    file_path = filedialog.askopenfilename(title="Select Vegetable Image", filetypes=file_types)
    root.destroy()
    return file_path

# =========================
# LOAD MODEL AND CLASS LABELS (TensorFlow)
# =========================
def load_classifier(checkpoint_path: str):
    try:
        model = tf.keras.models.load_model(checkpoint_path)
        
        # Load class indices
        class_indices_path = "class_indices.json"
        if not Path(class_indices_path).exists():
            # Try to find class indices file with similar name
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
            # Reverse the mapping (index → class name)
            class_names = {v: k for k, v in class_indices.items()}
            # Convert to list format expected by the rest of the code
            class_names_list = [class_names[i] for i in range(len(class_names))]
        else:
            # Try to load from pickle or CSV
            pkl_try = checkpoint_path.replace(".h5", "_class_names.pkl")
            if Path(pkl_try).exists():
                with open(pkl_try, 'rb') as f:
                    class_names_list = pickle.load(f)
            else:
                csv_try = "vegetables_110_nutrients.csv"
                if Path(csv_try).exists():
                    df_csv = pd.read_csv(csv_try)
                    if len(df_csv.columns) > 0:
                        class_names_list = df_csv.iloc[:, 0].astype(str).tolist()
                else:
                    # Fallback: use generic names
                    class_names_list = [f"Class_{i}" for i in range(model.output_shape[-1])]
        
        return model, class_names_list, "tensorflow"
    
    except Exception as e:
        raise ValueError(f"Error loading TensorFlow model: {e}")
# =========================
# FUNCTION TO PREDICT VEGETABLE (TensorFlow)
# =========================
def predict_from_image(model_obj, class_names, image_path: str, framework="tensorflow"):
    p = Path(image_path)
    if not p.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    # Load and preprocess image
    img = image.load_img(image_path, target_size=(64, 64))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) / 255.0

    # Make prediction
    predictions = model_obj.predict(img_array)
    predicted_index = np.argmax(predictions[0])
    
    # Handle both list and dict formats for class_names
    if isinstance(class_names, dict):
        predicted_label = class_names.get(predicted_index, f"Class_{predicted_index}")
    elif isinstance(class_names, list) and predicted_index < len(class_names):
        predicted_label = class_names[predicted_index]
    else:
        predicted_label = f"Class_{predicted_index}"
    
    confidence = float(predictions[0][predicted_index])

    return predicted_label, confidence

# -------------------------
# Vegetables DB loader
# -------------------------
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

# -------------------------
# Location detection
# -------------------------
def get_location_details():
    try:
        ipinfo = requests.get("https://ipinfo.io/json", timeout=5).json()
        loc = ipinfo.get("loc", "")
        country = ipinfo.get("country", "") or "Unknown"
        region = ipinfo.get("region", "") or "Unknown"
        city = ipinfo.get("city", "") or "Unknown"
        district = city if city and city != "Unknown" else "Unknown"
        location_info = {
            'country': country,
            'state': region,
            'district': district,
            'city': city,
            'coordinates': loc
        }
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
            'KR': ['Korean']
        }
        location_info['languages'] = country_languages.get(country, ['English'])
        return location_info
    except Exception:
        return {
            'country': 'Unknown',
            'state': 'Unknown', 
            'district': 'Unknown',
            'city': 'Unknown',
            'languages': ['English']
        }

# -------------------------
# Gemini client init
# -------------------------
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

# -------------------------
# Gemini recipe functions (timings requested)
# -------------------------
def get_recipe_categories_gemini(client, vegetable_name, location_info, language="English"):
    country = location_info.get('country', '')
    state = location_info.get('state', '')
    district = location_info.get('district', '')
    prompt = f"""
For the vegetable "{vegetable_name}" used in {district}, {state}, {country}, provide 18-24 authentic regional recipe names grouped into these categories:
1) Curries & Gravies (3-7)
2) Fry & Roast Items (3-7)
3) Sambars & Rasams (2-3)
4) Snacks & Starters (3-7)
5) Rice & Biryani (2-3)
6) Salads & Raitas (1-3)
7) Pickles & Chutneys (1-3)
8) Sweets & Shakes (1-3)

Return plain text with category headers and one recipe per line, like:

Curries & Gravies:
- Tomato Curry
- Tomato Kuzhambu

Use local/regional names where relevant and output in {language}. No extra commentary.
    """.strip()
    try:
        resp = client.models.generate_content(model="gemini-2.0-flash", contents=prompt)
        return resp.text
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

# Enhanced prompt asks for timings per step and estimated total time
def get_complete_recipe_gemini(client, recipe_name, vegetable_name, servings=4, language="English"):
    prompt = f"""
Provide a complete, beginner-friendly recipe for "{recipe_name}" using "{vegetable_name}" in {language}. Use home cooking measurements.

MUST FOLLOW THIS EXACT SECTION FORMAT (use the headings exactly):

PREPARATION_TIPS:
- Tip 1
- Tip 2
- Tip 3

INGREDIENTS for {servings} people:
- Ingredient 1 — exact quantity (e.g., 2 tbsp, 1 cup, 200 g)
- Ingredient 2 — exact quantity

PROCEDURE:
Step 1: <detailed step> (include explicit timing where applicable, e.g., "saute for 5 minutes", "simmer 10 mins", "bake 20 minutes")
Step 2: ...
Provide about 10-15 clear, step-by-step lines for beginners. For each step that is an action taking time, include the duration inside the step text.

ESTIMATED_TOTAL_TIME:
- Preparation: X minutes
- Cooking: Y minutes
- Total: Z minutes

FINAL_TIPS:
- Serving suggestion
- Storage advice
- Variations

Return only the recipe text in this exact format and in {language}. Be explicit with timings and quantities.
    """.strip()
    try:
        resp = client.models.generate_content(model="gemini-2.0-flash", contents=prompt)
        return resp.text
    except Exception as e:
        return f"ERROR: {e}"

def parse_complete_recipe(text: str):
    sections = {
        'preparation_tips': [],
        'ingredients': [],
        'procedure': [],  # will store tuples (step_text, minutes_or_None)
        'estimated_time': {},  # dict with keys Preparation, Cooking, Total if present
        'final_tips': []
    }
    current = None
    proc_lines = []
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
        if current is None:
            continue

        if current in ('preparation_tips', 'final_tips', 'ingredients'):
            if line.startswith('-'):
                sections[current].append(clean_line(line))
            else:
                sections[current].append(clean_line(line))
        elif current == 'procedure':
            # record raw step line
            # remove leading "Step X:" if exists, but keep text
            step_text = re.sub(r'^(Step\s*\d+\:?\s*)', '', line, flags=re.IGNORECASE).strip()
            minutes = extract_time_minutes(step_text)
            sections['procedure'].append((step_text, minutes))
        elif current == 'estimated_time':
            # parse lines like "- Preparation: X minutes" or "Preparation: X min"
            m = re.match(r'[-\s]*([A-Za-z ]+)\s*:\s*([\d\.]+)\s*(h|hr|hour|hours|m|min|mins|minute|minutes)?', line, re.IGNORECASE)
            if m:
                k = m.group(1).strip().title()
                val = float(m.group(2))
                unit = m.group(3) or 'min'
                minutes = convert_to_minutes(val, unit)
                sections['estimated_time'][k] = minutes
            else:
                # try to find any number in line
                m2 = re.search(r'([\d\.]+)\s*(h|hr|hour|hours|m|min|mins|minute|minutes)', line, re.IGNORECASE)
                if m2:
                    val = float(m2.group(1))
                    unit = m2.group(2)
                    sections['estimated_time']['Unknown'] = convert_to_minutes(val, unit)
                else:
                    # store raw
                    sections['estimated_time'].setdefault('note', []).append(line)
    return sections

def extract_time_minutes(text: str):
    """
    Search for a time expression inside text and convert to minutes.
    Returns total minutes found in the text (sum if multiple) or None.
    """
    total = 0
    found = False
    # find patterns like '5 min', '5 minutes', '1.5 hours', '2 hrs', '30-40 minutes'
    for part in re.findall(r'(\d+(?:\.\d+)?(?:\s*-\s*\d+(?:\.\d+)?)?)\s*(h|hr|hour|hours|m|min|mins|minute|minutes)\b', text, re.IGNORECASE):
        numpart, unit = part
        # handle ranges like "30-40"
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

def estimate_total_time_from_steps(procedure_list):
    """
    Sum explicit timings from steps; if none, fallback to heuristic (5 min per step).
    Returns dict {Preparation: x, Cooking: y, Total: z} — heuristic splits: prep 30%, cook 70% if unknown.
    """
    total_minutes = 0
    explicit_minutes = 0
    count_steps = len(procedure_list)
    for step_text, minutes in procedure_list:
        if minutes:
            explicit_minutes += minutes
    if explicit_minutes > 0:
        # Use explicit minutes as total cooking+prep estimate
        total_minutes = explicit_minutes
        # Attempt to estimate split: steps including "prep", "chop", "slice" counted as prep
        prep_minutes = 0
        cook_minutes = 0
        for step_text, minutes in procedure_list:
            if minutes:
                if re.search(r'\b(chop|slice|prepare|peel|wash|marinate|mix|grind)\b', step_text, re.IGNORECASE):
                    prep_minutes += minutes
                else:
                    cook_minutes += minutes
        if prep_minutes == 0 and cook_minutes > 0:
            # assume 20% prep, 80% cook
            prep_minutes = int(round(total_minutes * 0.2))
            cook_minutes = total_minutes - prep_minutes
        return {'Preparation': prep_minutes, 'Cooking': cook_minutes, 'Total': total_minutes}
    else:
        # heuristic: 6 minutes per step (avg), split 30% prep 70% cook
        approx = max(1, count_steps) * 6
        prep = int(round(approx * 0.3))
        cook = approx - prep
        return {'Preparation': prep, 'Cooking': cook, 'Total': approx}

def print_nutritional_details(details):
    if not details:
        print("  No nutritional information available")
        return
    print(f"\n{BOLD}📊 COMPLETE NUTRITIONAL INFORMATION:{RESET}")
    print("-" * 60)
    for k in sorted(details.keys()):
        print(f"  • {k}: {details[k]}")
    print("-" * 60)

def print_recipe_with_sections(recipe_name, sections, language):
    print(f"\n{BOLD}🍳 {recipe_name} ({language}){RESET}")
    print("=" * 80)
    if sections['preparation_tips']:
        print(f"\n{BOLD}🎯 PREPARATION TIPS:{RESET}")
        for tip in sections['preparation_tips']:
            print(f"   💡 {tip}")
    if sections['ingredients']:
        print(f"\n{BOLD}🛒 INGREDIENTS:{RESET}")
        for ing in sections['ingredients']:
            print(f"   ✅ {ing}")
    # estimate total time
    times = sections.get('estimated_time') or {}
    if not times:
        times = estimate_total_time_from_steps(sections['procedure'])
    print(f"\n{BOLD}⏱️ ESTIMATED TIME:{RESET}")
    prep_str = f"{times.get('Preparation', 'N/A')} min" if times.get('Preparation') is not None else "N/A"
    cook_str = f"{times.get('Cooking', 'N/A')} min" if times.get('Cooking') is not None else "N/A"
    total_str = f"{times.get('Total', 'N/A')} min" if times.get('Total') is not None else "N/A"
    print(f"   • Preparation: {prep_str}")
    print(f"   • Cooking:     {cook_str}")
    print(f"   • Total:       {total_str}")
    if sections['procedure']:
        print(f"\n{BOLD}👩‍🍳 PROCEDURE (steps with timings if present):{RESET}")
        for i, (step_text, minutes) in enumerate(sections['procedure'], 1):
            if minutes:
                print(f"   {i}. {step_text}  —  ({minutes} min)")
            else:
                print(f"   {i}. {step_text}")
    if sections['final_tips']:
        print(f"\n{BOLD}💫 FINAL TIPS:{RESET}")
        for tip in sections['final_tips']:
            print(f"   🌟 {tip}")
    print("=" * 80)

def find_sample_images():
    common_dirs = [
        "Vegetable Images/train",
        "Vegetable Images/validation", 
        "Vegetable Images/test"
    ]
    image_extensions = ['.jpg', '.jpeg', '.png']
    found_images = []
    for dir_path in common_dirs:
        if Path(dir_path).exists():
            for ext in image_extensions:
                images = list(Path(dir_path).rglob(f"*{ext}"))
                found_images.extend(images[:2])
    return found_images[:6]

def get_language_preference(available_languages):
    target_list = ['Telugu', 'Tamil', 'Hindi', 'English', 'Malayalam']
    combined = []
    for t in target_list + available_languages:
        if t not in combined:
            combined.append(t)
    print(f"\n{BOLD}🌍 LANGUAGE PREFERENCE:{RESET}")
    for i, lang in enumerate(combined, 1):
        print(f"{i}. {lang}")
    while True:
        choice = input(f"\n{BOLD}Choose language (1-{len(combined)}): {RESET}").strip()
        if choice.isdigit() and 1 <= int(choice) <= len(combined):
            return combined[int(choice) - 1]
        print("❌ Invalid choice. Please try again.")

# -------------------------
# MAIN FUNCTION
# -------------------------
def main():
    print(f"{BOLD}=== 🥦 VEGETABLE RECOGNITION & REGIONAL RECIPE SYSTEM ==={RESET}\n")
    print(f"{BOLD}📍 Detecting your location...{RESET}")
    location_info = get_location_details()
    country = location_info.get('country', 'Unknown')
    state = location_info.get('state', 'Unknown')
    district = location_info.get('district', 'Unknown')
    available_languages = location_info.get('languages', ['English'])
    print(f"📍 Location detected: State: {state}, District/City: {district}, Country: {country}")
    selected_language = get_language_preference(available_languages)
    print(f"✅ Selected language: {selected_language}")

    candidates = [
        "vegetable_classifier_7layer.h5",
        "vegetable_cnn_full_details.h5",
        "vegetable_classifier_final.h5",
        "vegetable_classifier_final.pth",
        "vegetable_classifier.pth",
        "vegetable_classifier.pt"
    ]
    classifier_path = None
    for c in candidates:
        if Path(c).exists():
            classifier_path = c
            print(f"\n{BOLD}🤖 Found classifier: {c}{RESET}")
            break
    if classifier_path is None:
        print("❌ No classifier found in working directory. Please place your trained model file (either .pth/.pt or .h5).")
        return

    try:
        model_obj, class_names, framework = load_classifier(classifier_path)
        print(f"✅ Loaded {framework} classifier with {len(class_names)} classes")
    except Exception as e:
        print(f"❌ Error loading classifier: {e}")
        return

    try:
        vectorizer, df, veg_col = load_veg_db()
        print(f"✅ Loaded vegetable database with {len(df)} entries (name column: {veg_col})")
    except Exception as e:
        print(f"❌ Error loading vegetable database: {e}")
        return

    print(f"\n{BOLD}🖼️ IMAGE SELECTION:{RESET}")
    print("1. 📁 Upload image file (file dialog)")
    print("2. 📸 Use sample image (from sample folders)")
    print("3. ⌨️ Enter file path manually")
    choice = input(f"\n{BOLD}Choose option (1-3): {RESET}").strip()
    image_path = None
    if choice == "1":
        image_path = select_image_file()
        if not image_path:
            print("❌ No file selected")
            return
        print(f"✅ Selected: {image_path}")
    elif choice == "2":
        sample_images = find_sample_images()
        if sample_images:
            print(f"\n{BOLD}Sample Images:{RESET}")
            for i, img_path in enumerate(sample_images, 1):
                print(f"{i}. {img_path}")
            img_choice = input(f"\n{BOLD}Choose image (1-{len(sample_images)}): {RESET}").strip()
            if img_choice.isdigit() and 1 <= int(img_choice) <= len(sample_images):
                image_path = str(sample_images[int(img_choice) - 1])
            else:
                print("❌ Invalid choice")
                return
        else:
            print("❌ No sample images found")
            return
    elif choice == "3":
        image_path = input(f"\n{BOLD}Enter image file path: {RESET}").strip()
        image_path = re.sub(r'^r["\']|["\']$', '', image_path)
    else:
        print("❌ Invalid option")
        return

    if not image_path or not Path(image_path).exists():
        print(f"❌ Image not found: {image_path}")
        return

    try:
        print(f"\n{BOLD}🔍 ANALYZING IMAGE (using TensorFlow model only)...{RESET}")
        predicted_veg, confidence = predict_from_image(model_obj, class_names, image_path, framework)
        print(f"\n{BOLD}🎯 PREDICTION RESULTS:{RESET}")
        print(f"🥦 Vegetable: {BOLD}{predicted_veg}{RESET}")
        print(f"📈 Confidence: {confidence:.1%}")
    except Exception as e:
        print(f"❌ Error during prediction: {e}")
        return

    try:
        details, similarity = get_veg_details(vectorizer, df, veg_col, predicted_veg)
        if details:
            print_nutritional_details(details)
        else:
            print(f"⚠️ No close match for '{predicted_veg}' in nutrition DB (similarity {similarity:.3f}).")
    except Exception as e:
        print(f"⚠️ Could not get nutritional details: {e}")

    want_recipes = input(f"\n{BOLD}🍳 Generate regional recipes for {predicted_veg}? (y/n): {RESET}").strip().lower()
    if want_recipes not in ('y', 'yes'):
        print(f"\n{BOLD}🙏 Thank you for using our Vegetable Recognition System!{RESET}")
        return

    gemini_client = init_gemini_client()
    if gemini_client is None:
        print("❌ Gemini API client not available or API key not set. Set GEMINI_API_KEY and install google.genai to use recipe generation.")
        return
    
    try:
        print(f"\n{BOLD}🍲 GETTING AUTHENTIC {state.upper()} RECIPES (via Gemini)...{RESET}")
        recipe_categories_text = get_recipe_categories_gemini(gemini_client, predicted_veg, location_info, selected_language)
        if recipe_categories_text.startswith("ERROR"):
            print(f"❌ Error from Gemini when fetching recipe categories: {recipe_categories_text}")
            return
        recipe_categories = parse_recipe_categories(recipe_categories_text)
        if not recipe_categories:
            print("❌ No recipes found or parsing failed.")
            return

        print(f"\n{BOLD}📋 AVAILABLE {predicted_veg.upper()} RECIPES ({state} STYLE):{RESET}")
        all_recipes = []
        for category, recipes in recipe_categories.items():
            print(f"\n{BOLD}{category}:{RESET}")
            for r in recipes:
                idx = len(all_recipes) + 1
                print(f"  {idx}. {r}")
                all_recipes.append((r, category))
        if not all_recipes:
            print("❌ No recipes listed.")
            return
        
        while True:
            choice = input(f"\n{BOLD}Choose recipe number (1-{len(all_recipes)}): {RESET}").strip()
            if choice.isdigit() and 1 <= int(choice) <= len(all_recipes):
                selected_recipe, recipe_category = all_recipes[int(choice) - 1]
                break
            print("❌ Invalid choice. Please try again.")

        servings = input(f"\n{BOLD}👥 Number of people to serve (default 4): {RESET}").strip()
        try:
            servings = int(servings) if servings else 4
        except ValueError:
            servings = 4

        print(f"\n{BOLD}📖 GETTING COMPLETE RECIPE: {selected_recipe}{RESET}")
        complete_recipe_text = get_complete_recipe_gemini(gemini_client, selected_recipe, predicted_veg, servings, selected_language)
        if complete_recipe_text.startswith("ERROR"):
            print(f"❌ Error from Gemini when fetching full recipe: {complete_recipe_text}")
            return
        recipe_sections = parse_complete_recipe(complete_recipe_text)
        print_recipe_with_sections(selected_recipe, recipe_sections, selected_language)
    except Exception as e:
        print(f"❌ Error getting recipes: {e}")
if __name__ == "__main__":
    main()