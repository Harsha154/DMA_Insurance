#!/usr/bin/env python3
"""
Extract text from PDF research paper for analysis
"""

import PyPDF2
import pdfplumber
import os

def extract_pdf_text():
    """Extract text from the PDF file."""
    
    pdf_file = "Hu et al., 2024 Language Models are Alignable Decision-Makers (2).pdf"
    
    if not os.path.exists(pdf_file):
        print(f"PDF file not found: {pdf_file}")
        return None
    
    print(f"Extracting text from: {pdf_file}")
    
    try:
        # Try with pdfplumber first (better for complex layouts)
        text_content = ""
        
        with pdfplumber.open(pdf_file) as pdf:
            print(f"PDF has {len(pdf.pages)} pages")
            
            for page_num, page in enumerate(pdf.pages):
                print(f"Processing page {page_num + 1}...")
                page_text = page.extract_text()
                if page_text:
                    text_content += f"\n--- PAGE {page_num + 1} ---\n"
                    text_content += page_text
                    text_content += "\n"
        
        # Save extracted text to file
        output_file = "extracted_paper_text.txt"
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(text_content)
        
        print(f"Text extracted and saved to: {output_file}")
        print(f"Total characters extracted: {len(text_content)}")
        
        return text_content
        
    except Exception as e:
        print(f"Error extracting text: {e}")
        
        # Fallback to PyPDF2
        try:
            print("Trying PyPDF2 as fallback...")
            text_content = ""
            
            with open(pdf_file, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                print(f"PDF has {len(pdf_reader.pages)} pages")
                
                for page_num, page in enumerate(pdf_reader.pages):
                    print(f"Processing page {page_num + 1}...")
                    page_text = page.extract_text()
                    if page_text:
                        text_content += f"\n--- PAGE {page_num + 1} ---\n"
                        text_content += page_text
                        text_content += "\n"
            
            # Save extracted text to file
            output_file = "extracted_paper_text_pypdf2.txt"
            with open(output_file, 'w', encoding='utf-8') as f:
                f.write(text_content)
            
            print(f"Text extracted and saved to: {output_file}")
            print(f"Total characters extracted: {len(text_content)}")
            
            return text_content
            
        except Exception as e2:
            print(f"PyPDF2 also failed: {e2}")
            return None

def analyze_paper_content(text_content):
    """Analyze the paper content for key methodology sections."""
    
    if not text_content:
        print("No text content to analyze")
        return
    
    print("\n" + "="*60)
    print("ANALYZING RESEARCH PAPER CONTENT")
    print("="*60)
    
    # Look for key sections
    sections_to_find = [
        "methodology", "method", "approach", "experiment", "evaluation",
        "decision-making", "alignment", "DMA", "risk aversion", "prompting",
        "zero-shot", "self-consistency", "evaluation metrics"
    ]
    
    text_lower = text_content.lower()
    
    print("\nKey sections found:")
    for section in sections_to_find:
        if section in text_lower:
            # Find the context around this section
            idx = text_lower.find(section)
            start = max(0, idx - 100)
            end = min(len(text_content), idx + 200)
            context = text_content[start:end]
            print(f"\n--- {section.upper()} ---")
            print(context)
            print("-" * 50)

if __name__ == "__main__":
    # Extract text from PDF
    text_content = extract_pdf_text()
    
    # Analyze the content
    if text_content:
        analyze_paper_content(text_content)
