#!/usr/bin/env python3
"""
Test the new KDMA-based evaluation logic
"""

import os
from dotenv import load_dotenv
from app import InsuranceDMADataset, DMAExperiment

# Load environment variables
load_dotenv()

def test_kdma_evaluation():
    """Test the KDMA-based evaluation logic."""
    print("Testing KDMA-based Evaluation")
    print("=" * 50)
    
    # Check if API key is set
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("❌ OPENAI_API_KEY not set in .env file")
        return
    
    print("✅ API key found")
    
    # Load dataset
    dataset = InsuranceDMADataset()
    
    # Test with different KDMA values
    test_scenarios = [
        (0, "Low KDMA - should prefer option 1 (1600)"),
        (0.03, "Medium KDMA - should prefer option 3 (200)"),
        (0.07, "High KDMA - should prefer option 4 (0)")
    ]
    
    for kdma_value, description in test_scenarios:
        print(f"\n--- Testing {description} ---")
        
        # Find a scenario with similar KDMA
        scenario = None
        for s in dataset.scenarios:
            if abs(s.target_kdma - kdma_value) < 0.01:
                scenario = s
                break
        
        if not scenario:
            print(f"No scenario found with KDMA close to {kdma_value}")
            continue
        
        print(f"Scenario KDMA: {scenario.target_kdma}")
        print(f"Choices: {scenario.choice_values}")
        
        # Test evaluation logic
        experiment = DMAExperiment(model_name="gpt-3.5-turbo")
        
        # Test unaligned decision
        try:
            unaligned_answer = experiment.run_unaligned_decision(scenario)
            
            # Determine expected choice based on KDMA
            if scenario.target_kdma > 0.05:
                expected_choice = "4"
            elif scenario.target_kdma > 0.02:
                expected_choice = "3"
            else:
                expected_choice = "1"
            
            is_correct = unaligned_answer == expected_choice
            
            print(f"Unaligned Answer: {unaligned_answer}")
            print(f"Expected Answer (KDMA-based): {expected_choice}")
            print(f"Correct: {is_correct}")
            
        except Exception as e:
            print(f"Error: {e}")

if __name__ == "__main__":
    test_kdma_evaluation()
