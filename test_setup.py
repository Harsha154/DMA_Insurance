#!/usr/bin/env python3
"""
Test script to verify DMA experiment setup
"""

import sys
import os
from config import Config

def test_imports():
    """Test that all required modules can be imported."""
    try:
        import json
        import random
        from collections import defaultdict
        from typing import Dict, List, Tuple, Optional, Any
        from dataclasses import dataclass
        import numpy as np
        from statistics import harmonic_mean
        import openai
        from dotenv import load_dotenv
        print("✓ All required modules imported successfully")
        return True
    except ImportError as e:
        print(f"✗ Import error: {e}")
        return False

def test_config():
    """Test configuration setup."""
    try:
        Config.validate_config()
        print("✓ Configuration validated successfully")
        return True
    except ValueError as e:
        print(f"✗ Configuration error: {e}")
        print("  Please create a .env file with your OpenAI API key")
        return False

def test_app_import():
    """Test that the main app can be imported."""
    try:
        from app import DMAExperiment, InsuranceDMADataset, LLMInterface
        print("✓ Main application modules imported successfully")
        return True
    except ImportError as e:
        print(f"✗ App import error: {e}")
        return False

def test_dataset_creation():
    """Test dataset creation."""
    try:
        from app import InsuranceDMADataset
        dataset = InsuranceDMADataset()
        print(f"✓ Dataset created with {len(dataset.scenarios)} scenarios")
        print(f"✓ DMAs configured: {list(dataset.dma_configs.keys())}")
        return True
    except Exception as e:
        print(f"✗ Dataset creation error: {e}")
        return False

def test_llm_interface():
    """Test LLM interface creation."""
    try:
        from app import LLMInterface
        llm = LLMInterface("gpt-3.5-turbo")
        print("✓ LLM interface created successfully")
        return True
    except Exception as e:
        print(f"✗ LLM interface error: {e}")
        return False

def main():
    """Run all tests."""
    print("DMA Experiment Setup Test")
    print("=" * 40)
    
    tests = [
        ("Module Imports", test_imports),
        ("Configuration", test_config),
        ("App Import", test_app_import),
        ("Dataset Creation", test_dataset_creation),
        ("LLM Interface", test_llm_interface),
    ]
    
    passed = 0
    total = len(tests)
    
    for test_name, test_func in tests:
        print(f"\nTesting {test_name}...")
        if test_func():
            passed += 1
        else:
            print(f"  {test_name} failed")
    
    print(f"\n{'='*40}")
    print(f"Test Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("✓ All tests passed! Your setup is ready.")
        print("\nNext steps:")
        print("1. Run: python app.py")
        print("2. Check the results in dma_experiment_results.json")
    else:
        print("✗ Some tests failed. Please fix the issues above.")
        sys.exit(1)

if __name__ == "__main__":
    main()
