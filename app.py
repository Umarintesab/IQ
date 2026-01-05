from flask import Flask, render_template, request, jsonify, send_file, session
import os
import json
import threading
from datetime import datetime
from io import BytesIO
import hashlib
import pandas as pd
from knowledge_base import KnowledgeBase
from question_templates import QuestionTemplates
import traceback

app = Flask(__name__)
app.secret_key = "question-gen-ai-2024"
app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024  # 500MB max
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['KNOWLEDGE_FOLDER'] = 'knowledge'
app.config['CONCEPTS_FILE'] = 'knowledge/concepts.json'
app.config['MODELS_FOLDER'] = 'knowledge/models'

# Create necessary directories
for folder in [app.config['UPLOAD_FOLDER'], 
               app.config['KNOWLEDGE_FOLDER'],
               app.config['MODELS_FOLDER']]:
    os.makedirs(folder, exist_ok=True)

# Initialize knowledge base and question templates
knowledge_base = KnowledgeBase(
    concepts_file=app.config['CONCEPTS_FILE'],
    models_folder=app.config['MODELS_FOLDER']
)

question_templates = QuestionTemplates()

# Learning status
learning_status = {
    'active': False,
    'progress': 0,
    'current_file': '',
    'total_files': 0,
    'status': 'Idle',
    'concepts_learned': 0,
    'start_time': None
}

class PDFQuestionGenerator:
    def __init__(self, knowledge_base, question_templates):
        self.knowledge_base = knowledge_base
        self.question_templates = question_templates
        self.generated_questions = []
        
    def generate_questions(self, topic, question_type, count=5):
        """Generate questions based on learned knowledge."""
        questions = []
        
        # Get relevant concepts for the topic
        relevant_concepts = self.knowledge_base.get_relevant_concepts(topic, limit=count*3)
        
        if not relevant_concepts:
            # Use topic as concept
            relevant_concepts = [{'name': topic, 'category': 'general'}]
        
        for i in range(count):
            # Select concept (rotate through available concepts)
            concept_idx = i % len(relevant_concepts)
            concept = relevant_concepts[concept_idx]
            
            # Generate question based on type
            if question_type == 'short':
                question = self.question_templates.generate_short_question(
                    concept['name'], concept.get('category', 'general'), i
                )
            elif question_type == 'long':
                question = self.question_templates.generate_long_question(
                    concept['name'], concept.get('category', 'general'), i
                )
            elif question_type == 'mcq':
                question = self.question_templates.generate_mcq_question(
                    concept['name'], concept.get('category', 'general'), i
                )
            elif question_type == 'true_false':
                question = self.question_templates.generate_true_false_question(
                    concept['name'], concept.get('category', 'general'), i
                )
            elif question_type == 'math':
                question = self.question_templates.generate_math_question(
                    concept['name'], concept.get('category', 'general'), i
                )
            else:
                question = f"What is {concept['name']}?"
            
            questions.append({
                'question': question,
                'type': question_type,
                'concept': concept['name'],
                'category': concept.get('category', 'general'),
                'index': i + 1
            })
        
        self.generated_questions = questions
        return questions
    
    def export_questions(self, format='txt'):
        """Export generated questions."""
        if not self.generated_questions:
            return None
        
        if format == 'txt':
            content = "=" * 60 + "\n"
            content += "GENERATED QUESTIONS\n"
            content += "=" * 60 + "\n\n"
            
            for q in self.generated_questions:
                content += f"Q{q['index']} ({q['type'].upper()}):\n"
                content += f"{q['question']}\n"
                content += f"Concept: {q['concept']}\n"
                content += "-" * 40 + "\n\n"
            
            return content.encode('utf-8')
        
        return None

# Initialize generator
generator = PDFQuestionGenerator(knowledge_base, question_templates)

@app.route('/')
def index():
    """Render main page."""
    stats = knowledge_base.get_stats()
    return render_template('index.html', stats=stats)

@app.route('/upload', methods=['POST'])
def upload_pdf():
    """Handle PDF upload for learning."""
    try:
        if 'pdf' not in request.files:
            return jsonify({'error': 'No file uploaded'}), 400
        
        pdf_file = request.files['pdf']
        
        if pdf_file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        if not pdf_file.filename.lower().endswith('.pdf'):
            return jsonify({'error': 'Only PDF files are allowed'}), 400
        
        # Save file with timestamp
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f"{timestamp}_{pdf_file.filename}"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        pdf_file.save(filepath)
        
        # Start learning in background
        start_learning([filepath])
        
        return jsonify({
            'success': True,
            'message': f'File uploaded. Learning started.',
            'filename': filename,
            'size': os.path.getsize(filepath)
        })
        
    except Exception as e:
        return jsonify({'error': f'Upload failed: {str(e)}'}), 500

@app.route('/learn', methods=['POST'])
def learn_from_uploads():
    """Learn from all uploaded PDFs."""
    try:
        # Get all PDFs from uploads folder
        pdf_files = []
        for f in os.listdir(app.config['UPLOAD_FOLDER']):
            if f.lower().endswith('.pdf'):
                pdf_files.append(os.path.join(app.config['UPLOAD_FOLDER'], f))
        
        if not pdf_files:
            return jsonify({'error': 'No PDF files found in uploads folder'}), 400
        
        # Start learning in background
        start_learning(pdf_files)
        
        return jsonify({
            'success': True,
            'message': f'Learning started from {len(pdf_files)} PDF(s)',
            'files': [os.path.basename(f) for f in pdf_files]
        })
        
    except Exception as e:
        return jsonify({'error': f'Learning failed: {str(e)}'}), 500

def start_learning(pdf_files):
    """Start learning process in background thread."""
    global learning_status
    
    if learning_status['active']:
        return False
    
    learning_status.update({
        'active': True,
        'progress': 0,
        'current_file': '',
        'total_files': len(pdf_files),
        'status': 'Starting...',
        'concepts_learned': 0,
        'start_time': datetime.now().isoformat()
    })
    
    def learning_thread():
        global learning_status
        
        try:
            total_concepts = 0
            for i, pdf_path in enumerate(pdf_files):
                filename = os.path.basename(pdf_path)
                learning_status.update({
                    'current_file': filename,
                    'progress': int((i / len(pdf_files)) * 100),
                    'status': f'Processing {filename}...'
                })
                
                # Learn from PDF
                concepts = knowledge_base.learn_from_pdf(pdf_path)
                total_concepts += len(concepts)
                
                learning_status['concepts_learned'] = total_concepts
                
                # Update progress
                learning_status['progress'] = int(((i + 1) / len(pdf_files)) * 100)
            
            learning_status.update({
                'status': f'Learning complete! Learned {total_concepts} concepts.',
                'active': False
            })
            
            # Save knowledge base
            knowledge_base.save()
            
        except Exception as e:
            learning_status.update({
                'status': f'Error: {str(e)}',
                'active': False
            })
    
    # Start thread
    thread = threading.Thread(target=learning_thread, daemon=True)
    thread.start()
    
    return True

@app.route('/generate', methods=['POST'])
def generate():
    """Generate questions based on topic and type."""
    try:
        data = request.json
        topic = data.get('topic', '').strip()
        question_type = data.get('type', 'short')
        count = min(max(int(data.get('count', 5)), 1), 50)
        
        if not topic:
            return jsonify({'error': 'Topic is required'}), 400
        
        # Generate questions
        questions = generator.generate_questions(topic, question_type, count)
        
        return jsonify({
            'success': True,
            'questions': questions,
            'topic': topic,
            'type': question_type,
            'count': len(questions),
            'knowledge_based': knowledge_base.has_knowledge(),
            'concepts_used': list(set([q['concept'] for q in questions]))
        })
        
    except Exception as e:
        return jsonify({'error': f'Generation failed: {str(e)}'}), 500

@app.route('/analyze', methods=['POST'])
def analyze_topic():
    """Analyze a topic and find related concepts."""
    try:
        data = request.json
        topic = data.get('topic', '').strip()
        
        if not topic:
            return jsonify({'error': 'Topic is required'}), 400
        
        # Get analysis from knowledge base
        analysis = knowledge_base.analyze_topic(topic)
        
        return jsonify({
            'success': True,
            'topic': topic,
            'analysis': analysis
        })
        
    except Exception as e:
        return jsonify({'error': f'Analysis failed: {str(e)}'}), 500

@app.route('/concepts', methods=['GET'])
def get_concepts():
    """Get all learned concepts."""
    try:
        search = request.args.get('search', '')
        limit = min(int(request.args.get('limit', 50)), 200)
        
        concepts = knowledge_base.search_concepts(search, limit)
        
        return jsonify({
            'success': True,
            'concepts': concepts,
            'total': len(concepts)
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/stats', methods=['GET'])
def get_stats():
    """Get system statistics."""
    stats = knowledge_base.get_stats()
    stats['learning_status'] = learning_status
    
    return jsonify({
        'success': True,
        'stats': stats
    })

@app.route('/export', methods=['GET'])
def export():
    """Export generated questions."""
    try:
        format_type = request.args.get('format', 'txt')
        
        if not generator.generated_questions:
            return jsonify({'error': 'No questions to export'}), 400
        
        content = generator.export_questions(format_type)
        
        if not content:
            return jsonify({'error': 'Unsupported format'}), 400
        
        # Create file response
        filename = f"questions_{datetime.now().strftime('%Y%m%d_%H%M%S')}.{format_type}"
        
        return send_file(
            BytesIO(content),
            mimetype='text/plain',
            as_attachment=True,
            download_name=filename
        )
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/download_knowledge', methods=['GET'])
def download_knowledge():
    """Download the knowledge base."""
    try:
        if not os.path.exists(app.config['CONCEPTS_FILE']):
            return jsonify({'error': 'No knowledge base found'}), 404
        
        with open(app.config['CONCEPTS_FILE'], 'r') as f:
            content = f.read()
        
        return send_file(
            BytesIO(content.encode('utf-8')),
            mimetype='application/json',
            as_attachment=True,
            download_name=f'knowledge_base_{datetime.now().strftime("%Y%m%d")}.json'
        )
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/clear', methods=['POST'])
def clear_knowledge():
    """Clear the knowledge base."""
    try:
        knowledge_base.clear()
        return jsonify({
            'success': True,
            'message': 'Knowledge base cleared'
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/learning_status', methods=['GET'])
def get_learning_status():
    """Get current learning status."""
    return jsonify({
        'success': True,
        'status': learning_status
    })

@app.route('/suggest', methods=['GET'])
def suggest_topics():
    """Suggest topics based on learned concepts."""
    try:
        suggestions = knowledge_base.suggest_topics()
        return jsonify({
            'success': True,
            'suggestions': suggestions
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    print("=" * 60)
    print("📚 PDF Question Generator System")
    print("=" * 60)
    print(f"📁 Uploads Folder: {app.config['UPLOAD_FOLDER']}")
    print(f"🧠 Knowledge Base: {app.config['KNOWLEDGE_FOLDER']}")
    
    # Load existing knowledge
    if os.path.exists(app.config['CONCEPTS_FILE']):
        knowledge_base.load()
        stats = knowledge_base.get_stats()
        print(f"✓ Loaded knowledge base:")
        print(f"  - Concepts: {stats.get('total_concepts', 0)}")
        print(f"  - Categories: {stats.get('categories', 0)}")
        print(f"  - Documents: {stats.get('documents', 0)}")
    
    # Check for existing PDFs
    pdf_files = [f for f in os.listdir(app.config['UPLOAD_FOLDER']) 
                 if f.lower().endswith('.pdf')]
    
    if pdf_files:
        print(f"\n📄 Found {len(pdf_files)} PDF file(s) ready for learning")
        print("💡 Use the web interface to start learning")
    
    print(f"\n🌐 Starting server at: http://localhost:5000")
    print("=" * 60)
    
    app.run(debug=True, host='0.0.0.0', port=5000)
# Add automatic learning if knowledge base is empty
if __name__ == '__main__':
    print("=" * 60)
    print("📚 PDF Question Generator System")
    print("=" * 60)
    print(f"📁 Uploads Folder: {app.config['UPLOAD_FOLDER']}")
    print(f"🧠 Knowledge Base: {app.config['KNOWLEDGE_FOLDER']}")
    
    # Load existing knowledge
    if os.path.exists(app.config['CONCEPTS_FILE']):
        knowledge_base.load()
        stats = knowledge_base.get_stats()
        print(f"✓ Loaded knowledge base:")
        print(f"  - Concepts: {stats.get('total_concepts', 0)}")
        print(f"  - Categories: {stats.get('categories', 0)}")
        print(f"  - Documents: {stats.get('documents', 0)}")
    else:
        print("⚠️ No knowledge base found. Starting automatic learning...")
        
        # Check for PDFs in uploads folder
        pdf_files = [f for f in os.listdir(app.config['UPLOAD_FOLDER']) 
                     if f.lower().endswith('.pdf')]
        
        if pdf_files:
            print(f"📄 Found {len(pdf_files)} PDF file(s)")
            print("🔍 Starting automatic learning in background...")
            
            # Start learning in background
            def auto_learn():
                for pdf_file in pdf_files:
                    pdf_path = os.path.join(app.config['UPLOAD_FOLDER'], pdf_file)
                    try:
                        print(f"  Learning from: {pdf_file}")
                        concepts = knowledge_base.learn_from_pdf(pdf_path)
                        print(f"    Learned {len(concepts)} concepts")
                    except Exception as e:
                        print(f"    Error: {e}")
                
                # Save knowledge base
                knowledge_base.save()
                print("✓ Automatic learning completed!")
            
            # Start in background thread
            import threading
            thread = threading.Thread(target=auto_learn, daemon=True)
            thread.start()
        else:
            print("⚠️ No PDF files found in uploads folder")
            print("💡 Upload PDFs using the web interface")
    
    # Check for existing PDFs
    pdf_files = [f for f in os.listdir(app.config['UPLOAD_FOLDER']) 
                if f.lower().endswith('.pdf')]
    
    if pdf_files:
        print(f"\n📄 Found {len(pdf_files)} PDF file(s) ready for learning")
        print("💡 Use the web interface to start learning")
    
    print(f"\n🌐 Starting server at: http://localhost:5000")
    print("=" * 60)
    
    app.run(debug=True, host='0.0.0.0', port=5000)