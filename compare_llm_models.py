"""
LLM Model Comparison Script for Airline RAG System
Compares responses from 3 LLM models across 5 test questions
Saves results to CSV file
"""

import sys
import os
from pathlib import Path
import csv
import time
from datetime import datetime

# Fix Unicode encoding on Windows
if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from src.kg_connector import Neo4jConnector
from src.hybrid_retriever import HybridRetriever
from src.openrouter_llm import OpenRouterLLM

try:
    from reportlab.lib.pagesizes import letter, A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import inch
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak, Table, TableStyle
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY
    PDF_AVAILABLE = True
except ImportError:
    PDF_AVAILABLE = False
    print("⚠ reportlab not installed. Install with: pip install reportlab")


# Configuration
LLM_MODELS = {
    'Gemini 2.0 Flash Lite': 'google/gemini-2.0-flash-lite-001',
    'GPT-4.1 Nano': 'openai/gpt-4.1-nano',
    'Llama 3.1 8B': 'meta-llama/llama-3.1-8b-instruct'
}

TEST_QUESTIONS = [
    "Which flights have the most delays?",
    "Show me comfortable long-haul options",
    "What's the food quality in Economy?",
    "Best routes for customer experience?",
    "Quick connections between cities"
]


def initialize_system():
    """Initialize Neo4j connector and retriever"""
    print("Initializing system...")

    # Connect to Neo4j
    kg = Neo4jConnector()
    kg.connect()
    print("✓ Connected to Neo4j")

    # Detect current embedding model
    detect_query = """
    MATCH (f:Flight)
    WHERE f.embedding IS NOT NULL
    RETURN size(f.embedding) as dim, f.embedding_model as model
    LIMIT 1
    """
    result = kg.execute_query(detect_query)

    if result:
        dim = result[0]['dim']
        embedding_model = result[0].get('model', '')
        if not embedding_model:
            embedding_model = 'all-MiniLM-L6-v2' if dim == 384 else 'all-mpnet-base-v2'
        print(f"✓ Detected embedding model: {embedding_model} ({dim}-dim)")
    else:
        embedding_model = 'all-mpnet-base-v2'
        print(f"⚠ No embeddings found, using default: {embedding_model}")

    # Initialize retriever
    retriever = HybridRetriever(kg, model_name=embedding_model)
    print("✓ Retriever initialized")

    return kg, retriever


def process_query(query, retriever, llm):
    """Process a single query through the RAG pipeline"""
    try:
        retrieval_results = retriever.retrieve(query)
        context = llm.format_context(retrieval_results)
        prompt = llm.build_prompt(query, context)
        system_message = llm.build_system_message()

        start_time = time.time()
        response = llm.generate_response(
            prompt,
            max_tokens=1000,
            temperature=0.7,
            system_message=system_message
        )
        response_time = time.time() - start_time

        return {
            'response': response,
            'intent': retrieval_results['intent'],
            'cypher_results_count': len(retrieval_results['cypher_results']),
            'used_semantic': retrieval_results['used_semantic'],
            'response_time': response_time,
            'error': None
        }
    except Exception as e:
        return {
            'response': f"Error: {str(e)}",
            'intent': 'error',
            'cypher_results_count': 0,
            'used_semantic': False,
            'response_time': 0,
            'error': str(e)
        }


def compare_models():
    """Main comparison function"""
    print("=" * 80)
    print("LLM MODEL COMPARISON SCRIPT")
    print("=" * 80)
    print()

    # Initialize system
    kg, retriever = initialize_system()
    print()

    # Prepare results storage
    results = []

    # Iterate through each question
    for q_idx, question in enumerate(TEST_QUESTIONS, 1):
        print(f"\n{'='*80}")
        print(f"QUESTION {q_idx}/{len(TEST_QUESTIONS)}: {question}")
        print(f"{'='*80}\n")

        # Test each model
        for model_name, model_id in LLM_MODELS.items():
            print(f"Testing model: {model_name}")
            print(f"Model ID: {model_id}")

            # Initialize LLM for this model
            llm = OpenRouterLLM(model_name=model_id)

            # Process query
            result = process_query(question, retriever, llm)

            # Store result
            results.append({
                'question_number': q_idx,
                'question': question,
                'model_name': model_name,
                'model_id': model_id,
                'response': result['response'],
                'intent': result['intent'],
                'cypher_results_count': result['cypher_results_count'],
                'used_semantic': result['used_semantic'],
                'response_time_seconds': round(result['response_time'], 2),
                'error': result['error'] or 'None'
            })

            # Print summary
            print(f"  Intent: {result['intent']}")
            print(f"  DB Results: {result['cypher_results_count']}")
            print(f"  Semantic: {'Yes' if result['used_semantic'] else 'No'}")
            print(f"  Response Time: {result['response_time']:.2f}s")
            print(f"  Response Preview: {result['response'][:100]}...")
            print()

            # Small delay to avoid rate limiting
            time.sleep(1)

    # Close connection
    kg.close()
    print("\n✓ Neo4j connection closed")

    return results


def save_to_csv(results, filename=None):
    """Save results to CSV file"""
    if filename is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"llm_comparison_{timestamp}.csv"

    filepath = Path(__file__).parent / filename

    # Define CSV columns
    fieldnames = [
        'question_number',
        'question',
        'model_name',
        'model_id',
        'response',
        'intent',
        'cypher_results_count',
        'used_semantic',
        'response_time_seconds',
        'error'
    ]

    # Write to CSV
    with open(filepath, 'w', newline='', encoding='utf-8') as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    print(f"\n{'='*80}")
    print(f"RESULTS SAVED TO: {filepath}")
    print(f"{'='*80}")
    print(f"Total comparisons: {len(results)}")
    print(f"Questions tested: {len(TEST_QUESTIONS)}")
    print(f"Models compared: {len(LLM_MODELS)}")

    return filepath


def print_summary_statistics(results):
    """Print summary statistics of the comparison"""
    print(f"\n{'='*80}")
    print("SUMMARY STATISTICS")
    print(f"{'='*80}\n")

    # Calculate average response times per model
    model_stats = {}
    for model_name in LLM_MODELS.keys():
        model_results = [r for r in results if r['model_name'] == model_name]
        avg_time = sum(r['response_time_seconds'] for r in model_results) / len(model_results)
        error_count = sum(1 for r in model_results if r['error'] != 'None')

        model_stats[model_name] = {
            'avg_response_time': avg_time,
            'error_count': error_count,
            'total_queries': len(model_results)
        }

    # Print statistics
    for model_name, stats in model_stats.items():
        print(f"{model_name}:")
        print(f"  Average Response Time: {stats['avg_response_time']:.2f}s")
        print(f"  Errors: {stats['error_count']}/{stats['total_queries']}")
        print(f"  Success Rate: {((stats['total_queries'] - stats['error_count']) / stats['total_queries'] * 100):.1f}%")
        print()


def generate_pdf_report(results, filename=None):
    """Generate a professional PDF report of the comparison results"""
    if not PDF_AVAILABLE:
        print("\n❌ Cannot generate PDF: reportlab not installed")
        print("   Install with: pip install reportlab")
        return None

    if filename is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"llm_comparison_report_{timestamp}.pdf"

    filepath = Path(__file__).parent / filename

    # Create PDF document
    doc = SimpleDocTemplate(str(filepath), pagesize=A4,
                           rightMargin=0.75*inch, leftMargin=0.75*inch,
                           topMargin=1*inch, bottomMargin=0.75*inch)

    # Container for the 'Flowable' objects
    elements = []

    # Define styles
    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        'CustomTitle',
        parent=styles['Heading1'],
        fontSize=24,
        textColor=colors.HexColor('#1f77b4'),
        spaceAfter=30,
        alignment=TA_CENTER,
        fontName='Helvetica-Bold'
    )

    heading_style = ParagraphStyle(
        'CustomHeading',
        parent=styles['Heading2'],
        fontSize=16,
        textColor=colors.HexColor('#2c3e50'),
        spaceAfter=12,
        spaceBefore=12,
        fontName='Helvetica-Bold'
    )

    subheading_style = ParagraphStyle(
        'CustomSubHeading',
        parent=styles['Heading3'],
        fontSize=12,
        textColor=colors.HexColor('#34495e'),
        spaceAfter=8,
        spaceBefore=8,
        fontName='Helvetica-Bold'
    )

    body_style = ParagraphStyle(
        'CustomBody',
        parent=styles['BodyText'],
        fontSize=10,
        alignment=TA_JUSTIFY,
        spaceAfter=12,
        leading=14
    )

    model_name_style = ParagraphStyle(
        'ModelName',
        parent=styles['BodyText'],
        fontSize=11,
        textColor=colors.HexColor('#2980b9'),
        fontName='Helvetica-Bold',
        spaceAfter=6
    )

    # Title
    elements.append(Paragraph("LLM Model Comparison Report", title_style))
    elements.append(Paragraph(f"Airline RAG System", styles['Heading3']))
    elements.append(Paragraph(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", styles['Normal']))
    elements.append(Spacer(1, 0.3*inch))

    # Executive Summary
    elements.append(Paragraph("Executive Summary", heading_style))

    # Calculate statistics
    model_stats = {}
    for model_name in LLM_MODELS.keys():
        model_results = [r for r in results if r['model_name'] == model_name]
        avg_time = sum(r['response_time_seconds'] for r in model_results) / len(model_results)
        error_count = sum(1 for r in model_results if r['error'] != 'None')

        model_stats[model_name] = {
            'avg_response_time': avg_time,
            'error_count': error_count,
            'total_queries': len(model_results),
            'success_rate': ((len(model_results) - error_count) / len(model_results) * 100)
        }

    # Summary table
    summary_data = [['Model', 'Avg Response Time', 'Success Rate', 'Queries']]
    for model_name, stats in model_stats.items():
        summary_data.append([
            model_name,
            f"{stats['avg_response_time']:.2f}s",
            f"{stats['success_rate']:.1f}%",
            str(stats['total_queries'])
        ])

    summary_table = Table(summary_data, colWidths=[2.5*inch, 1.3*inch, 1.2*inch, 0.8*inch])
    summary_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#3498db')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, 0), 12),
        ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
        ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
        ('GRID', (0, 0), (-1, -1), 1, colors.black),
        ('FONTSIZE', (0, 1), (-1, -1), 10),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.lightgrey]),
    ]))

    elements.append(summary_table)
    elements.append(Spacer(1, 0.3*inch))

    # Detailed Results by Question
    elements.append(PageBreak())
    elements.append(Paragraph("Detailed Results by Question", heading_style))

    # Group results by question
    questions = {}
    for result in results:
        q_num = result['question_number']
        if q_num not in questions:
            questions[q_num] = {
                'question': result['question'],
                'models': []
            }
        questions[q_num]['models'].append(result)

    # Generate detailed sections for each question
    for q_num in sorted(questions.keys()):
        q_data = questions[q_num]

        # Question header
        elements.append(Paragraph(f"Question {q_num}: {q_data['question']}", subheading_style))
        elements.append(Spacer(1, 0.1*inch))

        # Each model's response
        for model_result in q_data['models']:
            elements.append(Paragraph(f"<b>{model_result['model_name']}</b> (Response Time: {model_result['response_time_seconds']}s)", model_name_style))

            # Metadata
            meta_text = f"Intent: {model_result['intent']} | DB Results: {model_result['cypher_results_count']} | Semantic: {'Yes' if model_result['used_semantic'] else 'No'}"
            elements.append(Paragraph(meta_text, styles['Italic']))
            elements.append(Spacer(1, 0.05*inch))

            # Response text (truncate if too long for readability)
            response_text = model_result['response']
            if len(response_text) > 1500:
                response_text = response_text[:1500] + "... [truncated]"

            # Clean and format response
            response_text = response_text.replace('\n\n', '<br/><br/>')
            response_text = response_text.replace('\n', ' ')

            elements.append(Paragraph(response_text, body_style))
            elements.append(Spacer(1, 0.15*inch))

        elements.append(Spacer(1, 0.1*inch))

        # Page break after each question except the last
        if q_num < len(questions):
            elements.append(PageBreak())

    # Build PDF
    doc.build(elements)

    print(f"\n{'='*80}")
    print(f"PDF REPORT GENERATED: {filepath}")
    print(f"{'='*80}")

    return filepath


if __name__ == "__main__":
    try:
        # Run comparison
        results = compare_models()

        # Save to CSV
        csv_path = save_to_csv(results)

        # Generate PDF report
        pdf_path = generate_pdf_report(results)

        # Print summary statistics
        print_summary_statistics(results)

        print("\n✅ LLM model comparison completed successfully!")
        print(f"📄 CSV saved to: {csv_path}")
        if pdf_path:
            print(f"📄 PDF saved to: {pdf_path}")

    except KeyboardInterrupt:
        print("\n\n⚠ Comparison interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n\n❌ Error during comparison: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
