"""
Convert LLM Comparison CSV to Professional PDF Report
Usage: python csv_to_pdf.py <csv_filename>
"""

import sys
import os
from pathlib import Path
import csv
from datetime import datetime

# Fix Unicode encoding on Windows
if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

from reportlab.lib.pagesizes import letter, A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak, Table, TableStyle
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY


def load_csv_results(csv_path):
    """Load results from CSV file"""
    results = []
    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            # Convert types
            row['question_number'] = int(row['question_number'])
            row['cypher_results_count'] = int(row['cypher_results_count'])
            row['used_semantic'] = row['used_semantic'].lower() == 'true'
            row['response_time_seconds'] = float(row['response_time_seconds'])
            results.append(row)
    return results


def generate_pdf_from_csv(csv_path, pdf_path=None):
    """Generate a professional PDF report from CSV file"""

    # Load data
    print(f"Loading data from: {csv_path}")
    results = load_csv_results(csv_path)
    print(f"✓ Loaded {len(results)} results")

    # Determine output path
    if pdf_path is None:
        csv_name = Path(csv_path).stem
        pdf_path = Path(csv_path).parent / f"{csv_name}_report.pdf"

    # Get unique models
    models = list(dict.fromkeys([r['model_name'] for r in results]))

    # Create PDF document
    doc = SimpleDocTemplate(str(pdf_path), pagesize=A4,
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
    elements.append(Paragraph("Airline RAG System", styles['Heading3']))
    elements.append(Paragraph(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", styles['Normal']))
    elements.append(Spacer(1, 0.3*inch))

    # Executive Summary
    elements.append(Paragraph("Executive Summary", heading_style))

    # Calculate statistics
    model_stats = {}
    for model_name in models:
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
    print(f"Generating PDF...")
    doc.build(elements)

    print(f"\n{'='*80}")
    print(f"✅ PDF REPORT GENERATED: {pdf_path}")
    print(f"{'='*80}")

    return pdf_path


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python csv_to_pdf.py <csv_filename>")
        print("\nExample:")
        print("  python csv_to_pdf.py llm_comparison_20251216_005545.csv")
        sys.exit(1)

    csv_filename = sys.argv[1]

    # Check if file exists
    if not Path(csv_filename).exists():
        print(f"❌ Error: File not found: {csv_filename}")
        sys.exit(1)

    try:
        pdf_path = generate_pdf_from_csv(csv_filename)
        print(f"\n✅ Success! Open the PDF to view your results.")
    except Exception as e:
        print(f"\n❌ Error generating PDF: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
