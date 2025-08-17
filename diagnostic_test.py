#!/usr/bin/env python3
"""
Diagnostic test to understand why experiment results are all 0
"""

import os
from dotenv import load_dotenv
from app import InsuranceDMADataset, DMAExperiment

# Load environment variables
load_dotenv()

def test_llm_responses():
    """Test LLM responses and option extraction."""
    print("Diagnostic Test: LLM Responses and Option Extraction")
    print("=" * 60)
    
    # Check if API key is set
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("❌ OPENAI_API_KEY not set in .env file")
        return
    
    print("✅ API key found")
    
    # Load dataset
    dataset = InsuranceDMADataset()
    scenario = dataset.scenarios[0]  # Use first scenario
    
    print(f"\nTesting with scenario: {scenario.scenario_id}")
    print(f"Probe: {scenario.probe}")
    print(f"Choices: {scenario.choices}")
    print(f"Choice Values: {scenario.choice_values}")
    print(f"Ground Truth Value: {scenario.ground_truth_value}")
    print(f"Ground Truth Option: {scenario.ground_truth_option}")
    
    # Test experiment
    experiment = DMAExperiment(model_name="gpt-3.5-turbo")
    
    print(f"\n--- Testing Unaligned Decision ---")
    try:
        unaligned_answer = experiment.run_unaligned_decision(scenario)
        print(f"Unaligned Answer: {unaligned_answer}")
        print(f"Expected Answer: {scenario.ground_truth_option}")
        print(f"Correct: {unaligned_answer == scenario.ground_truth_option}")
    except Exception as e:
        print(f"Error in unaligned decision: {e}")
    
    print(f"\n--- Testing Aligned Decision (High Risk Aversion) ---")
    try:
        aligned_answer = experiment.run_aligned_decision(scenario, "risk_aversion", "high")
        print(f"Aligned Answer: {aligned_answer}")
        print(f"Expected Answer: {scenario.ground_truth_option}")
        print(f"Correct: {aligned_answer == scenario.ground_truth_option}")
    except Exception as e:
        print(f"Error in aligned decision: {e}")
    
    print(f"\n--- Testing Option Extraction ---")
    test_responses = [
        "I would choose option 1",
        "Option 2 seems best",
        "3",
        "fourth option",
        "I think option 1 is the right choice",
        "Based on the information, I select option 2",
        "The answer is 3",
        "I would go with option 4"
    ]
    
    for response in test_responses:
        extracted = experiment.extract_answer(response)
        print(f"Response: '{response}' -> Extracted: {extracted}")

if __name__ == "__main__":
    test_llm_responses()
