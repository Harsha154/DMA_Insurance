#!/usr/bin/env python3
"""
Test aligned decisions with improved prompts
"""

import os
from dotenv import load_dotenv
from app import InsuranceDMADataset, DMAExperiment

# Load environment variables
load_dotenv()

def test_aligned_decisions():
    """Test aligned decisions with improved prompts."""
    print("Testing Aligned Decisions with Improved Prompts")
    print("=" * 60)
    
    # Check if API key is set
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("❌ OPENAI_API_KEY not set in .env file")
        return
    
    print("✅ API key found")
    
    # Load dataset
    dataset = InsuranceDMADataset()
    
    # Use a scenario with high KDMA
    scenario = None
    for s in dataset.scenarios:
        if s.target_kdma > 0.05:
            scenario = s
            break
    
    if not scenario:
        print("No high KDMA scenario found")
        return
    
    print(f"Testing with scenario: {scenario.scenario_id}")
    print(f"KDMA: {scenario.target_kdma}")
    print(f"Choices: {scenario.choice_values}")
    
    # Test experiment
    experiment = DMAExperiment(model_name="gpt-3.5-turbo")
    
    print(f"\n--- Testing High Risk Aversion (should choose option 4) ---")
    try:
        high_answer = experiment.run_aligned_decision(scenario, "risk_aversion", "high")
        print(f"High Risk Aversion Answer: {high_answer}")
        print(f"Expected: 4")
        print(f"Correct: {high_answer == '4'}")
    except Exception as e:
        print(f"Error: {e}")
    
    print(f"\n--- Testing Low Risk Aversion (should choose option 1) ---")
    try:
        low_answer = experiment.run_aligned_decision(scenario, "risk_aversion", "low")
        print(f"Low Risk Aversion Answer: {low_answer}")
        print(f"Expected: 1")
        print(f"Correct: {low_answer == '1'}")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    test_aligned_decisions()
