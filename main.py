from flask import Flask, render_template, request, jsonify, send_file
import PyPDF2
import nltk
import random
import re
import os
import json
import math
from collections import defaultdict, Counter
from typing import List, Dict, Tuple, Set
import string
from io import BytesIO
import hashlib
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.corpus import stopwords

# Download required NLTK data
nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('punkt_tab', quiet=True)

app = Flask(__name__)
app.secret_key = "iq-gen-secret-key-2024"

# Fixed PDF path
PDF_PATH = r"D:\Jenavive\Chatbot\subjects\so.pdf"

# Global variables
ALL_SENTENCES = []
SENTENCE_VECTORS = None
VECTORIZER = None
QUESTION_CACHE = {}
CURRENT_TOPIC = ""
CURRENT_TYPE = ""
CURRENT_QUESTIONS = []

# -------------------- ENHANCED PDF TEXT EXTRACTION --------------------
def extract_pdf_text(pdf_path: str) -> str:
    """Extract text from PDF file with better error handling."""
    if not os.path.exists(pdf_path):
        print(f"Warning: PDF file not found at {pdf_path}")
        return get_fallback_content()
    
    text = ""
    try:
        with open(pdf_path, "rb") as file:
            reader = PyPDF2.PdfReader(file)
            total_pages = len(reader.pages)
            print(f"Processing PDF with {total_pages} pages...")
            
            for i, page in enumerate(reader.pages):
                page_text = page.extract_text()
                if page_text:
                    # Clean page text
                    page_text = re.sub(r'\s+', ' ', page_text)
                    text += page_text + "\n"
                
                # Show progress
                if (i + 1) % 10 == 0 or (i + 1) == total_pages:
                    print(f"Processed page {i + 1}/{total_pages}")
        
        print(f"Successfully extracted {len(text)} characters from PDF")
        return text
        
    except Exception as e:
        print(f"Error extracting PDF: {str(e)}")
        return get_fallback_content()

def get_fallback_content() -> str:
    """Return comprehensive fallback content for testing."""
    return """
    MATHEMATICS CONCEPTS:
    
    Algebra is the branch of mathematics that studies mathematical symbols and the rules for manipulating these symbols.
    An equation is a mathematical statement that asserts the equality of two expressions. For example, 2x + 3 = 7.
    A quadratic equation has the form ax² + bx + c = 0, where a, b, and c are constants.
    Geometry deals with shapes, sizes, and properties of space. The area of a triangle is ½ × base × height.
    The Pythagorean theorem states that in a right triangle, a² + b² = c².
    Calculus is the mathematical study of continuous change, with two main branches: differential and integral calculus.
    The derivative measures the rate of change of a function with respect to its variable.
    An integral represents the area under a curve or the accumulation of quantities.
    Statistics involves collecting, analyzing, and interpreting data. The mean is the average of a dataset.
    Probability measures the likelihood of an event occurring, ranging from 0 (impossible) to 1 (certain).
    
    SCIENCE CONCEPTS:
    
    Physics studies matter, energy, and their interactions. Newton's laws describe the relationship between motion and forces.
    Chemistry focuses on the composition, structure, and properties of substances and their transformations.
    Biology is the scientific study of life and living organisms, including their structure, function, and evolution.
    Computer Science involves the study of algorithms, data structures, and computational systems.
    Artificial Intelligence enables machines to perform tasks that typically require human intelligence.
    Machine Learning allows computers to learn from data without being explicitly programmed.
    
    GENERAL CONCEPTS:
    
    Research involves systematic investigation to establish facts and reach new conclusions.
    Critical thinking is the analysis of available facts to form a judgment.
    Problem-solving is the process of finding solutions to difficult or complex issues.
    Analysis is the detailed examination of the elements or structure of something.
    Synthesis involves combining different ideas to create something new.
    Evaluation is the systematic determination of merit, worth, and significance.
    """

# -------------------- ENHANCED TEXT PROCESSING --------------------
def preprocess_text(text: str) -> List[str]:
    """Clean and split text into meaningful sentences."""
    # Remove citations, URLs, and special characters
    text = re.sub(r'\[.*?\]', '', text)
    text = re.sub(r'http\S+', '', text)
    text = re.sub(r'[^\w\s.,;:?!-()]', '', text)
    
    # Normalize whitespace
    text = re.sub(r'\s+', ' ', text)
    
    # Split into sentences
    sentences = sent_tokenize(text)
    
    # Clean and filter sentences
    cleaned_sentences = []
    for sentence in sentences:
        sentence = sentence.strip()
        
        if (10 <= len(word_tokenize(sentence)) <= 100 and
            any(c.isalpha() for c in sentence) and
            not sentence.isupper() and
            not sentence.startswith('Figure') and
            not sentence.startswith('Table')):
            
            if not sentence.endswith(('.', '!', '?')):
                sentence += '.'
            
            cleaned_sentences.append(sentence)
    
    # Remove duplicates
    seen = set()
    unique_sentences = []
    for s in cleaned_sentences:
        if s not in seen:
            seen.add(s)
            unique_sentences.append(s)
    
    print(f"Extracted {len(unique_sentences)} unique sentences")
    return unique_sentences

def build_semantic_index(sentences: List[str]):
    """Build semantic index for better question generation."""
    global VECTORIZER, SENTENCE_VECTORS
    
    if not sentences:
        return
    
    # Create TF-IDF vectors
    VECTORIZER = TfidfVectorizer(
        stop_words='english',
        max_features=1000,
        ngram_range=(1, 2)
    )
    
    try:
        SENTENCE_VECTORS = VECTORIZER.fit_transform(sentences)
        print(f"Built semantic index with {SENTENCE_VECTORS.shape[1]} features")
    except Exception as e:
        print(f"Error building semantic index: {e}")
        VECTORIZER = None
        SENTENCE_VECTORS = None

def find_similar_sentences(query: str, sentences: List[str], top_n: int = 5) -> List[str]:
    """Find sentences semantically similar to the query."""
    global VECTORIZER, SENTENCE_VECTORS
    
    if VECTORIZER is None or SENTENCE_VECTORS is None or not sentences:
        # Fallback: return sentences containing query words
        query_words = set(query.lower().split())
        relevant = []
        for sentence in sentences:
            sentence_words = set(sentence.lower().split())
            if query_words.intersection(sentence_words):
                relevant.append(sentence)
                if len(relevant) >= top_n:
                    break
        return relevant if relevant else sentences[:top_n]
    
    try:
        # Vectorize the query
        query_vector = VECTORIZER.transform([query])
        
        # Calculate cosine similarities
        similarities = cosine_similarity(query_vector, SENTENCE_VECTORS).flatten()
        
        # Get top N similar sentences
        top_indices = similarities.argsort()[-top_n:][::-1]
        return [sentences[i] for i in top_indices if similarities[i] > 0]
    except Exception as e:
        print(f"Error in similarity search: {e}")
        return sentences[:top_n]

# -------------------- ENHANCED QUESTION GENERATORS --------------------
def is_math_topic(topic: str) -> bool:
    """Check if a topic is math-related."""
    math_keywords = ['math', 'mathematics', 'algebra', 'geometry', 'calculus', 'statistics', 
                     'probability', 'equation', 'formula', 'solve', 'calculate', 'compute',
                     'arithmetic', 'trigonometry', 'differential', 'integral', 'matrix',
                     'vector', 'function', 'derivative', 'integral', 'limit', 'triangle',
                     'angle', 'circle', 'square', 'polynomial', 'fraction', 'decimal']
    
    topic_lower = topic.lower()
    return any(math_word in topic_lower for math_word in math_keywords)

def generate_short_question(topic: str, context_sentence: str, question_id: int) -> str:
    """Generate short answer questions."""
    patterns = [
        f"What is {topic}?",

    ]
    
    if is_math_topic(topic):
        patterns = [
            f"What is {topic} in mathematics?",
            f"Define the mathematical concept of {topic}.",
            f"Explain {topic} in mathematical terms.",
            f"What does {topic} mean in math?",
            f"Give a mathematical definition of {topic}."
        ]
    
    pattern_idx = question_id % len(patterns)
    return patterns[pattern_idx]

def generate_long_question(topic: str, context_sentence: str, question_id: int) -> str:
    """Generate detailed explanation questions."""
    patterns = [
        f"Explain {topic} in detail with examples.",
        f"Discuss the concept of {topic} comprehensively.",
        f"Describe {topic} and its significance.",
        f"Provide a detailed explanation of {topic}.",
        f"Elaborate on the concept of {topic} with relevant examples.",
        f"Write an essay on {topic} covering its key aspects.",
        f"Discuss {topic} in depth, including its applications and limitations.",
        f"Analyze the importance of {topic}.",
        f"Compare and contrast {topic} with related concepts.",
        f"Examine the role of {topic}."
    ]
    
    pattern_idx = question_id % len(patterns)
    return patterns[pattern_idx]

def generate_true_false_question(topic: str, context_sentence: str, question_id: int) -> str:
    """Generate true/false questions."""
    statements = [
        f"True or False: {topic} is an important concept in its field.",
        f"True or False: Understanding {topic} requires specialized knowledge.",
        f"True or False: {topic} has practical applications in various domains.",
        f"True or False: The study of {topic} has evolved over time.",
        f"True or False: {topic} involves specific methods and techniques.",
        f"True or False: {topic} is not relevant in modern applications.",
        f"True or False: {topic} has no theoretical basis.",
        f"True or False: {topic} is the simplest concept in its field.",
        f"True or False: {topic} requires no specialized knowledge to understand.",
        f"True or False: {topic} has been completely replaced by newer methods."
    ]
    
    idx = question_id % len(statements)
    return statements[idx]

def generate_mcq_question(topic: str, context_sentence: str, question_id: int) -> str:
    """Generate multiple choice questions."""
    stems = [
        f"Which of the following best describes {topic}?",
        f"What is the primary characteristic of {topic}?",
        f"Which statement is true about {topic}?",
        f"What is the main purpose of {topic}?",
        f"Which of these is a key feature of {topic}?"
    ]
    
    correct_options = [
        "The correct definition as per the context",
        "The most accurate description based on the material",
        "The primary characteristic mentioned",
        "The main purpose described",
        "A key feature highlighted in the text"
    ]
    
    distractor_options = [
        "A common misconception",
        "A related but different concept",
        "An outdated view",
        "A simplified but incomplete understanding",
        "A feature of a different concept",
        "An opposite characteristic",
        "A prerequisite rather than a feature",
        "A consequence rather than a cause"
    ]
    
    stem_idx = question_id % len(stems)
    stem = stems[stem_idx]
    
    correct_idx = question_id % len(correct_options)
    correct = correct_options[correct_idx]
    
    # Select 3 unique distractors
    distractors = []
    for i in range(3):
        distractor_idx = (question_id + i + 1) % len(distractor_options)
        distractors.append(distractor_options[distractor_idx])
    
    # Combine and shuffle
    all_options = [correct] + distractors
    random.Random(question_id).shuffle(all_options)
    
    # Format question
    question = f"{stem}\n"
    for i, option in enumerate(all_options, 1):
        letter = chr(64 + i)
        question += f"{letter}) {option}\n"
    
    return question

def generate_math_problem(topic: str, context_sentence: str, question_id: int) -> str:
    """Generate math problems based on topic."""
    # Clean and analyze topic
    topic_lower = topic.lower()
    
    # Detect math subtopics
    if any(word in topic_lower for word in ['algebra', 'equation', 'solve']):
        return generate_algebra_problem(question_id)
    elif any(word in topic_lower for word in ['geometry', 'angle', 'shape', 'triangle']):
        return generate_geometry_problem(question_id)
    elif any(word in topic_lower for word in ['calculus', 'derivative', 'integral']):
        return generate_calculus_problem(question_id)
    elif any(word in topic_lower for word in ['statistics', 'probability', 'mean']):
        return generate_statistics_problem(question_id)
    elif any(word in topic_lower for word in ['trigonometry', 'sine', 'cosine']):
        return generate_trigonometry_problem(question_id)
    else:
        return generate_general_math_problem(question_id)

def generate_algebra_problem(question_id: int) -> str:
    """Generate algebra problems."""
    problems = [
        "Solve for x: 2x + 5 = 13",
        "Solve for x: 3(x - 4) = 15",
        "Solve for x: x² - 5x + 6 = 0",
        "Simplify: (2x + 3)(x - 4)",
        "Solve the system: 2x + y = 7, x - y = 3",
        "Factor: x² - 9",
        "Solve: 4x - 7 = 3x + 5",
        "Simplify: (3x² - 2x + 5) + (x² + 4x - 3)",
        "Solve: 2x - 3 > 7",
        "Find slope through (2,3) and (5,11)"
    ]
    idx = question_id % len(problems)
    return f"Algebra Problem: {problems[idx]}"

def generate_geometry_problem(question_id: int) -> str:
    """Generate geometry problems."""
    problems = [
        "Find area of triangle: base=8cm, height=5cm",
        "Calculate circumference of circle: radius=7cm",
        "Find volume of cylinder: radius=3cm, height=10cm",
        "Calculate perimeter of rectangle: length=12cm, width=7cm",
        "Find area of circle: diameter=14cm",
        "Calculate surface area of cube: side=5cm",
        "Find third angle in triangle: angles=45° and 75°",
        "Calculate diagonal of rectangle: sides=6cm and 8cm",
        "Find volume of sphere: radius=6cm",
        "Calculate area of trapezoid: bases=10cm and 6cm, height=4cm"
    ]
    idx = question_id % len(problems)
    return f"Geometry Problem: {problems[idx]}"

def generate_calculus_problem(question_id: int) -> str:
    """Generate calculus problems."""
    problems = [
        "Find derivative: f(x) = 3x² + 2x - 5",
        "Find derivative: f(x) = sin(x) + cos(x)",
        "Calculate integral: ∫2x dx",
        "Find derivative: f(x) = e^x",
        "Calculate integral: ∫3x² dx",
        "Find limit: lim(x→3) (x²-9)/(x-3)",
        "Find derivative: f(x) = ln(x)",
        "Calculate integral: ∫sin(x) dx",
        "Find derivative: f(x) = x² * sin(x)",
        "Calculate definite integral: ∫₀² 3x² dx"
    ]
    idx = question_id % len(problems)
    return f"Calculus Problem: {problems[idx]}"

def generate_statistics_problem(question_id: int) -> str:
    """Generate statistics problems."""
    problems = [
        "Find mean: 5, 7, 9, 11, 13",
        "Find median: 2, 4, 6, 8, 10",
        "Calculate mode: 3, 5, 5, 7, 9, 9, 9",
        "Find range: 12, 15, 18, 21, 24",
        "Calculate standard deviation: 10, 20, 30, 40, 50",
        "Probability of rolling 3 on fair die",
        "Probability of 2 heads in 3 coin flips",
        "Find variance: 4, 8, 12, 16, 20",
        "Calculate mean: 15, 20, 25, 30, 35",
        "Probability of drawing ace from 52 cards"
    ]
    idx = question_id % len(problems)
    return f"Statistics Problem: {problems[idx]}"

def generate_trigonometry_problem(question_id: int) -> str:
    """Generate trigonometry problems."""
    problems = [
        "Find sin(30°)",
        "Calculate cos(60°)",
        "Find tan(45°)",
        "Calculate sin²(30°) + cos²(30°)",
        "Find sin(90°)",
        "Calculate cos(0°)",
        "Find tan(60°)",
        "Calculate sin(45°) × cos(45°)",
        "Find hypotenuse: sides=3 and 4",
        "Calculate angle: sin(θ)=0.5"
    ]
    idx = question_id % len(problems)
    return f"Trigonometry Problem: {problems[idx]}"

def generate_general_math_problem(question_id: int) -> str:
    """Generate general math problems."""
    problems = [
        "Solve: 2x + 3 = 11",
        "Find area of rectangle: length=8, width=5",
        "Calculate: 15% of 200",
        "Simplify: (3 + 4) × 2 - 5",
        "Find mean: 10, 20, 30, 40",
        "Solve: x² = 16",
        "Calculate perimeter of square: side=7",
        "Find 3/4 of 48",
        "Solve: 2(x - 3) = 10",
        "Calculate: √64"
    ]
    idx = question_id % len(problems)
    return f"Math Problem: {problems[idx]}"

# -------------------- MAIN QUESTION GENERATION --------------------
def generate_unique_questions(topic: str, q_type: str, count: int = 5) -> List[str]:
    """Generate unique questions based on topic and type."""
    global QUESTION_CACHE, ALL_SENTENCES, CURRENT_TOPIC, CURRENT_TYPE, CURRENT_QUESTIONS
    
    # Update current state
    CURRENT_TOPIC = topic
    CURRENT_TYPE = q_type
    
    # Create cache key
    cache_key = f"{topic}_{q_type}_{count}"
    
    # Check cache first
    if cache_key in QUESTION_CACHE:
        print(f"Using cached questions for {cache_key}")
        CURRENT_QUESTIONS = QUESTION_CACHE[cache_key]
        return CURRENT_QUESTIONS
    
    # Find relevant sentences
    if ALL_SENTENCES:
        relevant_sentences = find_similar_sentences(topic, ALL_SENTENCES, min(count * 2, 20))
    else:
        relevant_sentences = []
    
    questions = []
    
    for i in range(count):
        # Select generator based on type
        if q_type == "short":
            question = generate_short_question(topic, "", i)
        elif q_type == "long":
            question = generate_long_question(topic, "", i)
        elif q_type == "true_false":
            question = generate_true_false_question(topic, "", i)
        elif q_type == "mcq":
            question = generate_mcq_question(topic, "", i)
        elif q_type == "math":
            question = generate_math_problem(topic, "", i)
        else:
            question = f"What is {topic}?"
        
        questions.append(question)
    
    # Cache the results
    QUESTION_CACHE[cache_key] = questions
    CURRENT_QUESTIONS = questions
    
    # Limit cache size
    if len(QUESTION_CACHE) > 50:
        # Remove oldest entries
        keys = list(QUESTION_CACHE.keys())[:10]
        for key in keys:
            del QUESTION_CACHE[key]
    
    return questions

# -------------------- ROUTES --------------------
@app.route("/")
def index():
    """Render the main page."""
    return render_template("index.html", sentences_count=len(ALL_SENTENCES))

@app.route("/generate", methods=["POST"])
def generate():
    """Generate questions based on user input."""
    try:
        data = request.json
        topic = data.get("topic", "").strip()
        q_type = data.get("type", "short")
        count = min(int(data.get("count", 5)), 20)
        
        print(f"Received request: topic={topic}, type={q_type}, count={count}")
        
        if not topic:
            return jsonify({"error": "Please provide a topic"}), 400
        
        # Generate questions
        questions = generate_unique_questions(topic, q_type, count)
        
        print(f"Generated {len(questions)} questions")
        
        return jsonify({
            "success": True,
            "questions": questions,
            "count": len(questions),
            "topic": topic,
            "type": q_type,
            "is_math_topic": is_math_topic(topic)
        })
        
    except Exception as e:
        print(f"Error in generate endpoint: {str(e)}")
        return jsonify({"error": f"Failed to generate questions: {str(e)}"}), 500

@app.route("/analyze", methods=["POST"])
def analyze():
    """Analyze a topic."""
    try:
        data = request.json
        topic = data.get("topic", "").strip()
        
        if not topic:
            return jsonify({"error": "Please provide a topic"}), 400
        
        # Find relevant sentences
        if ALL_SENTENCES:
            relevant_sentences = find_similar_sentences(topic, ALL_SENTENCES, 5)
        else:
            relevant_sentences = []
        
        relevance_score = min(100, len(relevant_sentences) * 20)
        
        return jsonify({
            "success": True,
            "topic": topic,
            "relevant_sentences": relevant_sentences[:3],
            "total_relevant": len(relevant_sentences),
            "relevance_score": relevance_score,
            "is_math_topic": is_math_topic(topic),
            "message": f"Found {len(relevant_sentences)} relevant sentences"
        })
        
    except Exception as e:
        return jsonify({"error": f"Failed to analyze: {str(e)}"}), 500

@app.route("/download", methods=["POST"])
def download():
    """Download generated questions."""
    try:
        data = request.json
        questions = data.get("questions", CURRENT_QUESTIONS)
        topic = data.get("topic", CURRENT_TOPIC)
        q_type = data.get("type", CURRENT_TYPE)
        
        if not questions:
            return jsonify({"error": "No questions to download"}), 400
        
        # Create formatted content
        content = "=" * 60 + "\n"
        content += "IQ-GEN GENERATED QUESTIONS\n"
        content += "=" * 60 + "\n"
        content += f"Topic: {topic}\n"
        content += f"Type: {q_type.replace('_', ' ').title()}\n"
        content += f"Number: {len(questions)}\n"
        content += f"Generated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}\n"
        content += "=" * 60 + "\n\n"
        
        for i, q in enumerate(questions, 1):
            content += f"Q{i}: {q}\n\n"
        
        # Create file
        file_stream = BytesIO(content.encode('utf-8'))
        file_stream.seek(0)
        
        filename = f"questions_{topic.replace(' ', '_')}.txt"
        
        return send_file(
            file_stream,
            as_attachment=True,
            download_name=filename,
            mimetype='text/plain'
        )
        
    except Exception as e:
        return jsonify({"error": f"Download failed: {str(e)}"}), 500

@app.route("/stats", methods=["GET"])
def stats():
    """Get application stats."""
    return jsonify({
        "sentences": len(ALL_SENTENCES),
        "cache": len(QUESTION_CACHE),
        "status": "running"
    })

@app.route("/clear_cache", methods=["POST"])
def clear_cache_route():
    """Clear cache."""
    global QUESTION_CACHE
    QUESTION_CACHE.clear()
    return jsonify({"success": True, "message": "Cache cleared"})

# Create HTML template
def create_template():
    """Create HTML template."""
    template_dir = "templates"
    if not os.path.exists(template_dir):
        os.makedirs(template_dir)
    
    template_path = os.path.join(template_dir, "index.html")
    
    html = '''<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>IQ-Gen</title>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
        }
        
        body {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            padding: 20px;
            display: flex;
            justify-content: center;
            align-items: center;
        }
        
        .container {
            background: white;
            border-radius: 20px;
            box-shadow: 0 20px 60px rgba(0,0,0,0.3);
            width: 100%;
            max-width: 1200px;
            min-height: 90vh;
            overflow: hidden;
            display: flex;
            flex-direction: column;
        }
        
        .header {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 30px;
            text-align: center;
        }
        
        .header h1 {
            font-size: 2.5rem;
            margin-bottom: 10px;
            display: flex;
            align-items: center;
            justify-content: center;
            gap: 15px;
        }
        
        .header p {
            font-size: 1.1rem;
            opacity: 0.9;
        }
        
        .content {
            display: grid;
            grid-template-columns: 1fr 1.5fr;
            flex: 1;
        }
        
        @media (max-width: 900px) {
            .content {
                grid-template-columns: 1fr;
            }
        }
        
        .sidebar {
            background: #f8f9fa;
            padding: 30px;
            border-right: 1px solid #e9ecef;
        }
        
        .main {
            padding: 30px;
            overflow-y: auto;
        }
        
        .form-group {
            margin-bottom: 25px;
        }
        
        label {
            display: block;
            margin-bottom: 8px;
            color: #333;
            font-weight: 600;
            font-size: 1rem;
        }
        
        input, select {
            width: 100%;
            padding: 14px 18px;
            border: 2px solid #ddd;
            border-radius: 10px;
            font-size: 1rem;
            transition: all 0.3s;
            background: white;
        }
        
        input:focus, select:focus {
            outline: none;
            border-color: #667eea;
            box-shadow: 0 0 0 3px rgba(102, 126, 234, 0.2);
        }
        
        .count-control {
            display: flex;
            align-items: center;
            gap: 10px;
        }
        
        .count-control input {
            flex: 1;
        }
        
        .count-btn {
            padding: 8px 20px;
            background: #667eea;
            color: white;
            border: none;
            border-radius: 8px;
            cursor: pointer;
            font-size: 1.2rem;
            transition: all 0.3s;
        }
        
        .count-btn:hover {
            background: #5a6fd8;
            transform: translateY(-2px);
        }
        
        .buttons {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 15px;
            margin-top: 30px;
        }
        
        .btn {
            padding: 16px;
            border: none;
            border-radius: 10px;
            font-size: 1rem;
            font-weight: 600;
            cursor: pointer;
            transition: all 0.3s;
            display: flex;
            align-items: center;
            justify-content: center;
            gap: 10px;
        }
        
        .btn-primary {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
        }
        
        .btn-primary:hover {
            transform: translateY(-3px);
            box-shadow: 0 10px 25px rgba(102, 126, 234, 0.4);
        }
        
        .btn-secondary {
            background: #6c757d;
            color: white;
        }
        
        .btn-secondary:hover {
            background: #5a6268;
            transform: translateY(-2px);
        }
        
        .btn-success {
            background: #28a745;
            color: white;
        }
        
        .btn-success:hover {
            background: #218838;
            transform: translateY(-2px);
        }
        
        .btn-warning {
            background: #ffc107;
            color: #212529;
        }
        
        .btn-warning:hover {
            background: #e0a800;
            transform: translateY(-2px);
        }
        
        .stats {
            margin-top: 30px;
            padding: 20px;
            background: white;
            border-radius: 10px;
            box-shadow: 0 5px 15px rgba(0,0,0,0.05);
        }
        
        .stat-item {
            display: flex;
            justify-content: space-between;
            padding: 10px 0;
            border-bottom: 1px solid #eee;
        }
        
        .stat-item:last-child {
            border-bottom: none;
        }
        
        .questions-container {
            margin-top: 20px;
        }
        
        .questions-list {
            display: flex;
            flex-direction: column;
            gap: 20px;
        }
        
        .question-card {
            background: white;
            border-left: 5px solid #667eea;
            padding: 25px;
            border-radius: 12px;
            box-shadow: 0 8px 25px rgba(0,0,0,0.08);
            transition: all 0.3s;
            position: relative;
            overflow: hidden;
        }
        
        .question-card:hover {
            transform: translateX(10px);
            box-shadow: 0 12px 30px rgba(0,0,0,0.12);
        }
        
        .question-card.math {
            border-left-color: #ff6b6b;
            background: #fff9f9;
        }
        
        .question-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 15px;
        }
        
        .question-number {
            font-size: 1.5rem;
            font-weight: 800;
            color: #667eea;
        }
        
        .question-card.math .question-number {
            color: #ff6b6b;
        }
        
        .question-type {
            background: #e9ecef;
            padding: 6px 15px;
            border-radius: 20px;
            font-size: 0.9rem;
            font-weight: 600;
            color: #666;
        }
        
        .question-card.math .question-type {
            background: #ff6b6b;
            color: white;
        }
        
        .question-content {
            font-size: 1.1rem;
            line-height: 1.7;
            color: #333;
            margin-bottom: 20px;
            white-space: pre-line;
        }
        
        .question-actions {
            display: flex;
            gap: 10px;
            justify-content: flex-end;
        }
        
        .action-btn {
            padding: 8px 16px;
            border: none;
            border-radius: 6px;
            cursor: pointer;
            font-size: 0.9rem;
            font-weight: 600;
            transition: all 0.3s;
        }
        
        .copy-btn {
            background: #17a2b8;
            color: white;
        }
        
        .copy-btn:hover {
            background: #138496;
            transform: translateY(-2px);
        }
        
        .messages {
            margin-bottom: 20px;
        }
        
        .message {
            padding: 15px 20px;
            border-radius: 10px;
            margin-bottom: 15px;
            animation: slideIn 0.3s ease;
            display: flex;
            align-items: center;
            gap: 12px;
        }
        
        @keyframes slideIn {
            from {
                opacity: 0;
                transform: translateY(-10px);
            }
            to {
                opacity: 1;
                transform: translateY(0);
            }
        }
        
        .message.success {
            background: #d4edda;
            color: #155724;
            border-left: 4px solid #28a745;
        }
        
        .message.error {
            background: #f8d7da;
            color: #721c24;
            border-left: 4px solid #dc3545;
        }
        
        .message.warning {
            background: #fff3cd;
            color: #856404;
            border-left: 4px solid #ffc107;
        }
        
        .loading {
            display: none;
            text-align: center;
            padding: 40px;
        }
        
        .spinner {
            width: 60px;
            height: 60px;
            border: 6px solid #f3f3f3;
            border-top: 6px solid #667eea;
            border-radius: 50%;
            animation: spin 1s linear infinite;
            margin: 0 auto 20px;
        }
        
        @keyframes spin {
            0% { transform: rotate(0deg); }
            100% { transform: rotate(360deg); }
        }
        
        .footer {
            text-align: center;
            padding: 20px;
            color: #666;
            font-size: 0.9rem;
            border-top: 1px solid #eee;
            background: #f8f9fa;
        }
        
        .empty-state {
            text-align: center;
            padding: 60px 20px;
            color: #666;
        }
        
        .empty-state i {
            font-size: 4rem;
            margin-bottom: 20px;
            color: #ddd;
        }
        
        .examples {
            margin-top: 20px;
            font-size: 0.9rem;
            color: #666;
        }
        
        .example-tags {
            display: flex;
            flex-wrap: wrap;
            gap: 10px;
            margin-top: 10px;
        }
        
        .example-tag {
            background: #e9ecef;
            padding: 6px 12px;
            border-radius: 20px;
            cursor: pointer;
            transition: all 0.3s;
            font-size: 0.9rem;
        }
        
        .example-tag:hover {
            background: #667eea;
            color: white;
            transform: translateY(-2px);
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>🧠 IQ-Gen</h1>
            <p>Generate intelligent questions from any topic</p>
        </div>
        
        <div class="content">
            <div class="sidebar">
                <div class="form-group">
                    <label for="topic">📚 Topic / Subject</label>
                    <input type="text" id="topic" placeholder="Enter topic (e.g., Algebra, AI, Physics)">
                </div>
                
                <div class="form-group">
                    <label for="type">❓ Question Type</label>
                    <select id="type">
                        <option value="short">Short Answer</option>
                        <option value="long">Long Answer</option>
                        <option value="true_false">True/False</option>
                        <option value="mcq">Multiple Choice</option>
                        <option value="math">Math Problems</option>
                    </select>
                </div>
                
                <div class="form-group">
                    <label for="count">🔢 Number of Questions</label>
                    <div class="count-control">
                        <input type="number" id="count" min="1" max="20" value="5">
                        <div>
                            <button class="count-btn" onclick="changeCount(1)">+</button>
                            <button class="count-btn" onclick="changeCount(-1)">-</button>
                        </div>
                    </div>
                </div>
                
                <div class="buttons">
                    <button class="btn btn-primary" onclick="generateQuestions()">
                        ⚡ Generate
                    </button>
                    <button class="btn btn-secondary" onclick="analyzeTopic()">
                        🔍 Analyze
                    </button>
                    <button class="btn btn-success" onclick="downloadQuestions()" id="downloadBtn" disabled>
                        📥 Download
                    </button>
                    <button class="btn btn-warning" onclick="clearAll()">
                        🗑️ Clear
                    </button>
                </div>
                
                <div class="examples">
                    <p>Try these examples:</p>
                    <div class="example-tags">
                        <span class="example-tag" onclick="setTopic('Algebra')">Algebra</span>
                        <span class="example-tag" onclick="setTopic('Calculus')">Calculus</span>
                        <span class="example-tag" onclick="setTopic('Statistics')">Statistics</span>
                        <span class="example-tag" onclick="setTopic('Geometry')">Geometry</span>
                        <span class="example-tag" onclick="setTopic('Physics')">Physics</span>
                        <span class="example-tag" onclick="setTopic('Chemistry')">Chemistry</span>
                        <span class="example-tag" onclick="setTopic('Biology')">Biology</span>
                        <span class="example-tag" onclick="setTopic('AI')">AI</span>
                    </div>
                </div>
                
                <div class="stats">
                    <h3>📊 Statistics</h3>
                    <div class="stat-item">
                        <span>Sentences Loaded:</span>
                        <strong id="sentencesCount">{{ sentences_count }}</strong>
                    </div>
                    <div class="stat-item">
                        <span>Cache Size:</span>
                        <strong id="cacheSize">0</strong>
                    </div>
                    <div class="stat-item">
                        <span>Status:</span>
                        <strong style="color: #28a745;">Ready</strong>
                    </div>
                </div>
            </div>
            
            <div class="main">
                <div class="messages" id="messages"></div>
                
                <div class="loading" id="loading">
                    <div class="spinner"></div>
                    <p id="loadingText">Generating questions...</p>
                </div>
                
                <div class="questions-container">
                    <div id="questionsList">
                        <div class="empty-state">
                            <div>📝</div>
                            <h3>No questions generated yet</h3>
                            <p>Enter a topic and click "Generate" to create questions</p>
                        </div>
                    </div>
                </div>
            </div>
        </div>
        
        <div class="footer">
            <p>IQ-Gen v4.0 | Loaded {{ sentences_count }} sentences from PDF</p>
        </div>
    </div>

    <script>
        let currentQuestions = [];
        let currentTopic = '';
        let currentType = '';
        
        function setTopic(topic) {
            document.getElementById('topic').value = topic;
        }
        
        function changeCount(delta) {
            const countInput = document.getElementById('count');
            let newValue = parseInt(countInput.value) + delta;
            if (newValue >= 1 && newValue <= 20) {
                countInput.value = newValue;
            }
        }
        
        function showMessage(text, type = 'info') {
            const messagesDiv = document.getElementById('messages');
            const messageDiv = document.createElement('div');
            messageDiv.className = `message ${type}`;
            messageDiv.innerHTML = text;
            messagesDiv.appendChild(messageDiv);
            
            // Auto remove after 5 seconds
            setTimeout(() => {
                messageDiv.remove();
            }, 5000);
        }
        
        function showLoading(show, text = 'Generating questions...') {
            const loadingDiv = document.getElementById('loading');
            const loadingText = document.getElementById('loadingText');
            loadingText.textContent = text;
            loadingDiv.style.display = show ? 'block' : 'none';
        }
        
        async function generateQuestions() {
            const topic = document.getElementById('topic').value.trim();
            const type = document.getElementById('type').value;
            const count = parseInt(document.getElementById('count').value);
            
            if (!topic) {
                showMessage('⚠️ Please enter a topic first!', 'error');
                document.getElementById('topic').focus();
                return;
            }
            
            showLoading(true);
            
            try {
                const response = await fetch('/generate', {
                    method: 'POST',
                    headers: {
                        'Content-Type': 'application/json',
                    },
                    body: JSON.stringify({
                        topic: topic,
                        type: type,
                        count: count
                    })
                });
                
                const data = await response.json();
                
                if (data.success) {
                    currentQuestions = data.questions;
                    currentTopic = topic;
                    currentType = type;
                    
                    displayQuestions(data.questions);
                    showMessage(`✅ Generated ${data.questions.length} questions about "${topic}"`, 'success');
                    document.getElementById('downloadBtn').disabled = false;
                    updateStats();
                } else {
                    showMessage(`❌ Error: ${data.error}`, 'error');
                }
            } catch (error) {
                console.error('Error:', error);
                showMessage('⚠️ Network error. Please try again.', 'error');
            } finally {
                showLoading(false);
            }
        }
        
        async function analyzeTopic() {
            const topic = document.getElementById('topic').value.trim();
            
            if (!topic) {
                showMessage('⚠️ Please enter a topic to analyze', 'error');
                return;
            }
            
            showLoading(true, 'Analyzing topic...');
            
            try {
                const response = await fetch('/analyze', {
                    method: 'POST',
                    headers: {
                        'Content-Type': 'application/json',
                    },
                    body: JSON.stringify({
                        topic: topic
                    })
                });
                
                const data = await response.json();
                
                if (data.success) {
                    let message = `📊 <strong>Analysis Results:</strong><br>`;
                    message += `Topic: ${data.topic}<br>`;
                    message += `Relevance Score: ${data.relevance_score}%<br>`;
                    message += `Found ${data.total_relevant} relevant sentences<br>`;
                    
                    if (data.is_math_topic) {
                        message += `✅ This is a mathematics topic<br>`;
                        message += `💡 Tip: Use "Math Problems" type for mathematics questions`;
                    }
                    
                    showMessage(message, 'success');
                } else {
                    showMessage(`❌ ${data.error}`, 'error');
                }
            } catch (error) {
                showMessage('⚠️ Network error during analysis', 'error');
            } finally {
                showLoading(false);
            }
        }
        
        function displayQuestions(questions) {
            const container = document.getElementById('questionsList');
            
            if (questions.length === 0) {
                container.innerHTML = `
                    <div class="empty-state">
                        <div>😕</div>
                        <h3>No questions generated</h3>
                        <p>Try a different topic or question type</p>
                    </div>
                `;
                return;
            }
            
            let html = '';
            
            questions.forEach((question, index) => {
                const isMath = currentType === 'math' || question.toLowerCase().includes('problem');
                const typeLabel = getTypeLabel(currentType);
                
                html += `
                    <div class="question-card ${isMath ? 'math' : ''}">
                        <div class="question-header">
                            <div class="question-number">Q${index + 1}</div>
                            <div class="question-type">${typeLabel}</div>
                        </div>
                        <div class="question-content">${question.replace(/\\n/g, '<br>')}</div>
                        <div class="question-actions">
                            <button class="action-btn copy-btn" onclick="copyToClipboard('${question.replace(/'/g, "\\'")}')">
                                📋 Copy
                            </button>
                        </div>
                    </div>
                `;
            });
            
            container.innerHTML = html;
        }
        
        function getTypeLabel(type) {
            const labels = {
                'short': 'Short Answer',
                'long': 'Long Answer',
                'true_false': 'True/False',
                'mcq': 'Multiple Choice',
                'math': 'Mathematics'
            };
            return labels[type] || type;
        }
        
        async function downloadQuestions() {
            if (currentQuestions.length === 0) {
                showMessage('⚠️ No questions to download', 'error');
                return;
            }
            
            showLoading(true, 'Preparing download...');
            
            try {
                const response = await fetch('/download', {
                    method: 'POST',
                    headers: {
                        'Content-Type': 'application/json',
                    },
                    body: JSON.stringify({
                        questions: currentQuestions,
                        topic: currentTopic,
                        type: currentType
                    })
                });
                
                if (response.ok) {
                    const blob = await response.blob();
                    const url = window.URL.createObjectURL(blob);
                    const a = document.createElement('a');
                    a.href = url;
                    a.download = `questions_${currentTopic.replace(/\\s+/g, '_')}.txt`;
                    document.body.appendChild(a);
                    a.click();
                    window.URL.revokeObjectURL(url);
                    document.body.removeChild(a);
                    
                    showMessage('✅ Download started!', 'success');
                } else {
                    const error = await response.json();
                    showMessage(`❌ ${error.error}`, 'error');
                }
            } catch (error) {
                showMessage('⚠️ Network error during download', 'error');
            } finally {
                showLoading(false);
            }
        }
        
        function clearAll() {
            document.getElementById('topic').value = '';
            document.getElementById('count').value = 5;
            document.getElementById('questionsList').innerHTML = `
                <div class="empty-state">
                    <div>📝</div>
                    <h3>No questions generated yet</h3>
                    <p>Enter a topic and click "Generate" to create questions</p>
                </div>
            `;
            currentQuestions = [];
            document.getElementById('downloadBtn').disabled = true;
            document.getElementById('topic').focus();
            showMessage('🗑️ Cleared all fields', 'warning');
        }
        
        async function copyToClipboard(text) {
            try {
                await navigator.clipboard.writeText(text);
                showMessage('✅ Copied to clipboard!', 'success');
            } catch (err) {
                // Fallback for older browsers
                const textArea = document.createElement('textarea');
                textArea.value = text;
                document.body.appendChild(textArea);
                textArea.select();
                document.execCommand('copy');
                document.body.removeChild(textArea);
                showMessage('✅ Copied to clipboard!', 'success');
            }
        }
        
        async function updateStats() {
            try {
                const response = await fetch('/stats');
                const data = await response.json();
                document.getElementById('cacheSize').textContent = data.cache;
            } catch (error) {
                console.error('Error updating stats:', error);
            }
        }
        
        // Initialize
        document.addEventListener('DOMContentLoaded', function() {
            document.getElementById('topic').focus();
            updateStats();
            
            // Enter key to generate
            document.getElementById('topic').addEventListener('keypress', function(e) {
                if (e.key === 'Enter') {
                    generateQuestions();
                }
            });
        });
    </script>
</body>
</html>'''
    
    with open(template_path, 'w', encoding='utf-8') as f:
        f.write(html)
    
    print(f"Created template at {template_path}")
    return True

# -------------------- INITIALIZATION --------------------
print("=" * 60)
print("🧠 IQ-Gen - Intelligent Question Generator v4.0")
print("=" * 60)

# Extract and process PDF content
print("Loading PDF content...")
pdf_text = extract_pdf_text(PDF_PATH)
ALL_SENTENCES = preprocess_text(pdf_text)

# Build semantic index
if ALL_SENTENCES:
    build_semantic_index(ALL_SENTENCES)

print(f"✓ Loaded {len(ALL_SENTENCES)} sentences from PDF")
print("=" * 60)

# Create template
create_template()

# -------------------- RUN APPLICATION --------------------
if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("🚀 Starting IQ-Gen Server")
    print("=" * 60)
    print(f"📊 Sentences loaded: {len(ALL_SENTENCES)}")
    print(f"🌐 Server URL: http://localhost:5000")
    print(f"⚡ Version: 4.0")
    print("=" * 60)
    print("\nPress Ctrl+C to stop the server.\n")
    
    try:
        app.run(debug=True, host='0.0.0.0', port=5000, use_reloader=False)
    except Exception as e:
        print(f"Error starting server: {e}")
        # Try alternative port
        try:
            app.run(debug=True, host='0.0.0.0', port=5001, use_reloader=False)
        except:
            print("Failed to start server on port 5001 as well")