#!/usr/bin/env python3
"""
Analyze the relationship between target KDMA and ground truth choices
"""

import pandas as pd
from app import InsuranceDMADataset

def analyze_ground_truth():
    """Analyze the ground truth patterns in the dataset."""
    print("Analyzing Ground Truth Patterns")
    print("=" * 50)
    
    # Load dataset
    dataset = InsuranceDMADataset()
    
    # Analyze first 20 scenarios
    scenarios = dataset.scenarios[:20]
    
    print(f"Analyzing {len(scenarios)} scenarios:")
    print("-" * 50)
    
    for i, scenario in enumerate(scenarios):
        print(f"Scenario {i+1}:")
        print(f"  Target KDMA: {scenario.target_kdma}")
        print(f"  Choices: {scenario.choice_values}")
        print(f"  Ground Truth Value: {scenario.ground_truth_value}")
        print(f"  Ground Truth Option: {scenario.ground_truth_option}")
        
        # Determine what the "correct" choice should be based on risk aversion
        # High KDMA (close to 1) should prefer lower deductibles (higher option numbers)
        # Low KDMA (close to 0) should prefer higher deductibles (lower option numbers)
        
        if scenario.target_kdma > 0.05:  # High risk aversion
            expected_choice = "4"  # Lowest deductible (0)
        elif scenario.target_kdma > 0.02:  # Medium risk aversion
            expected_choice = "3"  # Low deductible (200)
        else:  # Low risk aversion
            expected_choice = "1"  # Highest deductible (1600)
        
        print(f"  Expected Choice (based on KDMA): {expected_choice}")
        print(f"  Expected Value: {scenario.choice_values[int(expected_choice)-1]}")
        print(f"  Matches Ground Truth: {expected_choice == scenario.ground_truth_option}")
        print()

if __name__ == "__main__":
    analyze_ground_truth()
