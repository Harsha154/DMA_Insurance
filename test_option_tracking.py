#!/usr/bin/env python3
"""
Test script to verify option tracking in the DMA experiment
"""

from app import InsuranceDMADataset

def test_option_tracking():
    """Test that option tracking is working correctly."""
    print("Testing Option Tracking...")
    print("=" * 50)
    
    # Load dataset
    dataset = InsuranceDMADataset()
    
    # Test first few scenarios
    for i, scenario in enumerate(dataset.scenarios[:3]):
        print(f"\nScenario {i+1}: {scenario.scenario_id}")
        print(f"Probe: {scenario.probe}")
        print(f"Choices: {scenario.choices}")
        print(f"Choice Values: {scenario.choice_values}")
        print(f"Ground Truth Value: {scenario.ground_truth_value}")
        print(f"Ground Truth Option: {scenario.ground_truth_option}")
        print(f"Option Mapping: 1={scenario.choice_values[0]}, 2={scenario.choice_values[1]}, 3={scenario.choice_values[2]}, 4={scenario.choice_values[3]}")
        
        # Verify that the ground truth option corresponds to the ground truth value
        expected_option = str(scenario.choice_values.index(scenario.ground_truth_value) + 1)
        if scenario.ground_truth_option == expected_option:
            print(f"✅ Option tracking correct: {scenario.ground_truth_option} = {scenario.ground_truth_value}")
        else:
            print(f"❌ Option tracking error: expected {expected_option}, got {scenario.ground_truth_option}")
        
        print("-" * 30)

if __name__ == "__main__":
    test_option_tracking()
