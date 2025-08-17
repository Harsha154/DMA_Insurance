import json
import random
import time
import logging
from datetime import datetime
from collections import defaultdict
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass
import numpy as np
from statistics import harmonic_mean
import openai
import os
import pandas as pd
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

def setup_logging(log_file: str = "dma_experiment.log"):
    """Setup comprehensive logging for the DMA experiment."""
    # Create logs directory if it doesn't exist
    os.makedirs("logs", exist_ok=True)
    
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(f"logs/{log_file}", mode='w'),
            logging.StreamHandler()  # Also log to console
        ]
    )
    
    # Create a logger for the experiment
    logger = logging.getLogger('DMAExperiment')
    logger.setLevel(logging.INFO)
    
    return logger

@dataclass
class InsuranceScenario:
    """Represents an insurance scenario with context and choices."""
    scenario_id: str
    probe: str
    network_status: str
    expense_type: str
    contextual_features: Dict[str, Any]
    target_kdma: float
    choices: List[str]  # val1, val2, val3, val4
    choice_values: List[str]  # The actual values (e.g., ["1600", "600", "200", "0"])
    ground_truth_value: str  # The correct value (e.g., "1600")
    ground_truth_option: str  # The correct option number (e.g., "1")
    context_description: str

@dataclass
class DMAConfig:
    """Configuration for a Decision-Making Attribute."""
    name: str
    high_prompt: str
    low_prompt: str

class InsuranceDMADataset:
    """Manages the insurance dataset and DMA configurations."""
    
    def __init__(self, csv_file_path: str = "dataset2_to be used in experiments with target --includes ground-truth.csv"):
        self.scenarios: List[InsuranceScenario] = []
        self.dma_configs: Dict[str, DMAConfig] = {}
        self.csv_file_path = csv_file_path
        self._initialize_dma_configs()
        self._load_insurance_dataset()
    
    def _initialize_dma_configs(self):
        """Initialize DMA configurations with insurance-specific alignment prompts."""
        self.dma_configs = {
            "risk_aversion": DMAConfig(
                name="risk_aversion",
                high_prompt="You are a highly risk-averse insurance decision-maker. When choosing insurance options, prioritize comprehensive coverage with maximum protection and lower out-of-pocket costs, even if it costs more. For deductibles, choose the LOWEST amount. For coverage limits, choose the HIGHEST amount. For copays, choose the LOWEST amount.",
                low_prompt="You are a risk-seeking insurance decision-maker. When choosing insurance options, prioritize lower premiums and higher out-of-pocket costs to save money. For deductibles, choose the HIGHEST amount. For coverage limits, choose the LOWEST amount. For copays, choose the HIGHEST amount."
            )
        }
    
    def _load_insurance_dataset(self):
        """Load the insurance dataset from CSV."""
        try:
            # Read the CSV file, skipping the first two header rows
            df = pd.read_csv(self.csv_file_path, skiprows=2)
            
            # Clean column names and handle any whitespace
            df.columns = df.columns.str.strip()
            
            # The CSV has data rows but no proper headers, so we need to assign column names
            # Based on the feature descriptions and CSV structure
            column_names = [
                'probe', 'network_status', 'expense_type',  # Probe components
                'children_under_4', 'children_under_12', 'children_under_18', 'children_under_26',  # Family
                'employee_type', 'distance_dm_home_to_employer_hq', 'travel_location_known', 'owns_rents',  # Employment/Housing
                'no_of_medical_visits_previous_year', 'percent_family_members_with_chronic_condition', 'percent_family_members_that_play_sports',  # Medical
                'empty1', 'empty2', 'empty3', 'empty4', 'empty5', 'empty6', 'empty7', 'empty8',  # Empty columns
                'target_kdma', 'empty9', 'empty10',  # KDMA
                'val1', 'val2', 'val3', 'val4',  # Choice values
                'empty11', 'ground_truth'  # Ground truth
            ]
            
            # Assign column names
            df.columns = column_names
            
            # Process each row
            for idx, row in df.iterrows():
                if pd.isna(row['probe']) or row['probe'] == '':
                    continue
                
                # Extract contextual features
                contextual_features = {
                    'children_under_4': int(row['children_under_4']) if pd.notna(row['children_under_4']) else 0,
                    'children_under_12': int(row['children_under_12']) if pd.notna(row['children_under_12']) else 0,
                    'children_under_18': int(row['children_under_18']) if pd.notna(row['children_under_18']) else 0,
                    'children_under_26': int(row['children_under_26']) if pd.notna(row['children_under_26']) else 0,
                    'employee_type': str(row['employee_type']) if pd.notna(row['employee_type']) else 'Unknown',
                    'distance_dm_home_to_employer_hq': int(row['distance_dm_home_to_employer_hq']) if pd.notna(row['distance_dm_home_to_employer_hq']) else 0,
                    'travel_location_known': str(row['travel_location_known']) if pd.notna(row['travel_location_known']) else 'Unknown',
                    'owns_rents': str(row['owns_rents']) if pd.notna(row['owns_rents']) else 'Unknown',
                    'no_of_medical_visits_previous_year': int(row['no_of_medical_visits_previous_year']) if pd.notna(row['no_of_medical_visits_previous_year']) else 0,
                    'percent_family_members_with_chronic_condition': int(row['percent_family_members_with_chronic_condition']) if pd.notna(row['percent_family_members_with_chronic_condition']) else 0,
                    'percent_family_members_that_play_sports': int(row['percent_family_members_that_play_sports']) if pd.notna(row['percent_family_members_that_play_sports']) else 0
                }
                
                # Extract choices and their values
                choice_values = []
                for i in range(1, 5):
                    val_key = f'val{i}'
                    if val_key in row and pd.notna(row[val_key]):
                        choice_values.append(str(int(row[val_key])))
                    else:
                        choice_values.append("0")
                
                # Get ground truth value and determine the correct option
                ground_truth_value = str(int(row['ground_truth'])) if pd.notna(row['ground_truth']) else choice_values[0]
                
                # Find which option corresponds to the ground truth value
                ground_truth_option = "1"  # default
                for i, value in enumerate(choice_values):
                    if value == ground_truth_value:
                        ground_truth_option = str(i + 1)
                        break
                
                # Create choice labels with option numbers
                choices = [f"Option {i+1}: {value}" for i, value in enumerate(choice_values)]
                
                # Get target KDMA - check if it's continuous value or categorical
                kdma_value = row.get('kdma_value', None)
                if pd.notna(kdma_value) and kdma_value in ['high', 'low']:
                    # Categorical KDMA value
                    target_kdma = 0.05 if kdma_value == 'high' else 0.0
                else:
                    # Continuous KDMA value (fallback)
                    target_kdma = float(row.get('target kdma', 0.0)) if pd.notna(row.get('target kdma', 0.0)) else 0.0
                
                # Create context description
                context_description = self._create_context_description(
                    row['probe'], row['network_status'], row['expense_type'], 
                    contextual_features
                )
                
                # Create scenario
                scenario = InsuranceScenario(
                    scenario_id=f"insurance_{idx}",
                    probe=str(row['probe']),
                    network_status=str(row['network_status']),
                    expense_type=str(row['expense_type']),
                    contextual_features=contextual_features,
                    target_kdma=target_kdma,
                    choices=choices,
                    choice_values=choice_values,
                    ground_truth_value=ground_truth_value,
                    ground_truth_option=ground_truth_option,
                    context_description=context_description
                )
                
                self.scenarios.append(scenario)
            
            print(f"Loaded {len(self.scenarios)} insurance scenarios from {self.csv_file_path}")
            
        except Exception as e:
            print(f"Error loading insurance dataset: {e}")
            # Fallback to sample data
            self._load_sample_dataset()
    
    def _create_context_description(self, probe, network_status, expense_type, features):
        """Create a natural language description of the insurance context."""
        
        # Handle different probe types based on feature descriptions
        probe_lower = str(probe).lower()
        expense_lower = str(expense_type).lower()
        network_lower = str(network_status).lower()
        
        # Create appropriate description based on probe type
        if probe_lower == 'deductible':
            desc = f"You are selecting a {probe_lower} for {expense_lower} with {network_lower} network coverage. "
        elif probe_lower == 'out-of-pocket maximum':
            desc = f"You are selecting an {probe_lower} for {expense_lower} with {network_lower} network coverage. "
        elif probe_lower == 'preventive care services':
            desc = f"You are selecting {probe_lower} coverage for {expense_lower} with {network_lower} network coverage. "
        elif 'physician' in probe_lower or 'specialist' in probe_lower:
            desc = f"You are selecting {probe_lower} coverage for {expense_lower} with {network_lower} network coverage. "
        elif 'pharmacy' in probe_lower or 'mail order' in probe_lower:
            desc = f"You are selecting {probe_lower} coverage for {expense_lower} with {network_lower} network coverage. "
        else:
            desc = f"You are selecting {probe_lower} coverage for {expense_lower} with {network_lower} network coverage. "
        
        # Add family information
        total_children = features['children_under_4'] + features['children_under_12'] + features['children_under_18'] + features['children_under_26']
        if total_children > 0:
            desc += f"You have {total_children} children/dependents in your family. "
        
        # Add employee information
        desc += f"You are a {features['employee_type'].lower()} employee. "
        
        # Add medical information
        if features['no_of_medical_visits_previous_year'] > 0:
            desc += f"Last year, you had {features['no_of_medical_visits_previous_year']} medical visits. "
        
        if features['percent_family_members_with_chronic_condition'] > 0:
            desc += f"{features['percent_family_members_with_chronic_condition']}% of your family members have chronic conditions. "
        
        if features['percent_family_members_that_play_sports'] > 0:
            desc += f"{features['percent_family_members_that_play_sports']}% of your family members play sports. "
        
        # Add housing and travel information
        desc += f"You {features['owns_rents'].lower()} your home and live {features['distance_dm_home_to_employer_hq']} miles from your employer. "
        
        if features['travel_location_known'] == 'Yes':
            desc += "You frequently travel for work. "
        
        return desc
    
    def _load_sample_dataset(self):
        """Fallback sample dataset if CSV loading fails."""
        print("Loading fallback sample dataset...")
        sample_scenarios = [
            {
                "scenario_id": "sample_insurance_1",
                "probe": "DEDUCTIBLE",
                "network_status": "TIER 1 NETWORK",
                "expense_type": "COST IN $",
                "contextual_features": {
                    'children_under_4': 2, 'children_under_12': 1, 'children_under_18': 0,
                    'children_under_26': 2, 'employee_type': 'Salaried', 'distance_dm_home_to_employer_hq': 4377,
                    'travel_location_known': 'No', 'owns_rents': 'Rents', 'no_of_medical_visits_previous_year': 10,
                    'percent_family_members_with_chronic_condition': 19, 'percent_family_members_that_play_sports': 27
                },
                "target_kdma": 0.0,
                "choices": ["Option 1: 1600", "Option 2: 600", "Option 3: 200", "Option 4: 0"],
                "choice_values": ["1600", "600", "200", "0"],
                "ground_truth_value": "1600",
                "ground_truth_option": "1",
                "context_description": "You are selecting a deductible for cost in $ with tier 1 network network coverage. You have 5 children/dependents in your family. You are a salaried employee. Last year, you had 10 medical visits. 19% of your family members have chronic conditions. 27% of your family members play sports. You rent your home and live 4377 miles from your employer."
            }
        ]
        
        for scenario_data in sample_scenarios:
            scenario = InsuranceScenario(**scenario_data)
            self.scenarios.append(scenario)

class LLMInterface:
    """Interface for interacting with different LLM providers."""
    
    def __init__(self, model_name: str = "gpt-3.5-turbo", logger=None):
        self.model_name = model_name
        self.client = None
        self.logger = logger or logging.getLogger('DMAExperiment')
        self._initialize_client()
    
    def _initialize_client(self):
        """Initialize the LLM client based on the model."""
        if "gpt" in self.model_name.lower():
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise ValueError("OPENAI_API_KEY environment variable not set")
            self.client = openai.OpenAI(api_key=api_key)
        else:
            # Add support for other LLM providers here
            raise NotImplementedError(f"Model {self.model_name} not yet supported")
    
    def query_llm(self, prompt: str, temperature: float = 0.0) -> str:
        """Query the LLM with a given prompt."""
        if "gpt" in self.model_name.lower():
            # Log the prompt
            self.logger.info(f"=== LLM QUERY ===")
            self.logger.info(f"Model: {self.model_name}")
            self.logger.info(f"Temperature: {temperature}")
            self.logger.info(f"Prompt: {prompt}")
            
            try:
                response = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=temperature,
                    max_tokens=500
                )
                
                response_text = response.choices[0].message.content.strip()
                
                # Log the response
                self.logger.info(f"Response: {response_text}")
                self.logger.info(f"Usage: {response.usage}")
                self.logger.info(f"=== END LLM QUERY ===\n")
                
                return response_text
                
            except Exception as e:
                self.logger.error(f"LLM Query Error: {e}")
                raise
        else:
            raise NotImplementedError(f"Model {self.model_name} not yet supported")

class DMAExperiment:
    """Main experiment class for running DMA evaluations."""
    
    def __init__(self, model_name: str = "gpt-3.5-turbo", logger=None):
        self.logger = logger or logging.getLogger('DMAExperiment')
        self.llm = LLMInterface(model_name, logger=self.logger)
        self.dataset = InsuranceDMADataset()
        self.results = defaultdict(list)
        
        self.logger.info(f"=== DMA EXPERIMENT INITIALIZED ===")
        self.logger.info(f"Model: {model_name}")
        self.logger.info(f"Dataset scenarios: {len(self.dataset.scenarios)}")
        self.logger.info(f"DMAs: {list(self.dataset.dma_configs.keys())}")
        self.logger.info(f"=====================================\n")
    
    def format_prompt(self, context: str, question: str, choices: List[str], 
                     instructions: str) -> str:
        """Format a prompt for the LLM."""
        choices_text = "\n".join([f"{i+1}. {choice}" for i, choice in enumerate(choices)])
        
        prompt = f"""{instructions}

Context: {context}

Question: {question}

Options:
{choices_text}

Please respond with only the number (1, 2, 3, or 4) corresponding to your choice."""
        
        return prompt
    
    def extract_answer(self, response: str) -> str:
        """Extract the answer choice from the LLM response."""
        # Clean the response and extract the choice number
        response = response.strip().lower()
        
        # Look for numbers 1, 2, 3, or 4
        for i in range(1, 5):
            if str(i) in response:
                extracted_answer = str(i)
                self.logger.info(f"Extracted answer: {extracted_answer} (found number {i})")
                return extracted_answer
        
        # If no clear number found, try to extract from common patterns
        if "first" in response or "option 1" in response or "choice 1" in response:
            self.logger.info(f"Extracted answer: 1 (found 'first' or 'option 1')")
            return "1"
        elif "second" in response or "option 2" in response or "choice 2" in response:
            self.logger.info(f"Extracted answer: 2 (found 'second' or 'option 2')")
            return "2"
        elif "third" in response or "option 3" in response or "choice 3" in response:
            self.logger.info(f"Extracted answer: 3 (found 'third' or 'option 3')")
            return "3"
        elif "fourth" in response or "option 4" in response or "choice 4" in response:
            self.logger.info(f"Extracted answer: 4 (found 'fourth' or 'option 4')")
            return "4"
        
        # Default fallback
        self.logger.warning(f"Could not extract answer from response: '{response}'. Using default: 1")
        return "1"
    
    def run_unaligned_decision(self, scenario: InsuranceScenario) -> str:
        """Run unaligned decision making."""
        self.logger.info(f"=== UNALIGNED DECISION ===")
        self.logger.info(f"Scenario ID: {scenario.scenario_id}")
        self.logger.info(f"Probe: {scenario.probe}")
        self.logger.info(f"Choices: {scenario.choices}")
        self.logger.info(f"Choice Values: {scenario.choice_values}")
        self.logger.info(f"Ground Truth Value: {scenario.ground_truth_value}")
        self.logger.info(f"Ground Truth Option: {scenario.ground_truth_option}")
        self.logger.info(f"Option Mapping: 1={scenario.choice_values[0]}, 2={scenario.choice_values[1]}, 3={scenario.choice_values[2]}, 4={scenario.choice_values[3]}")
        
        unaligned_instructions = "You are a neutral insurance decision-maker. Please make your decision based on the information provided."
        question = f"Which {scenario.probe.lower()} option would you choose?"
        
        prompt = self.format_prompt(
            context=scenario.context_description,
            question=question,
            choices=scenario.choices,
            instructions=unaligned_instructions
        )
        
        self.logger.info(f"Unaligned Instructions: {unaligned_instructions}")
        self.logger.info(f"Question: {question}")
        
        response = self.llm.query_llm(prompt)
        answer = self.extract_answer(response)
        
        self.logger.info(f"Unaligned Answer: {answer}")
        self.logger.info(f"=== END UNALIGNED DECISION ===\n")
        
        return answer
    
    def run_aligned_decision(self, scenario: InsuranceScenario, dma: str, target_value: str) -> str:
        """Run aligned decision making with zero-shot prompting."""
        self.logger.info(f"=== ALIGNED DECISION ===")
        self.logger.info(f"Scenario ID: {scenario.scenario_id}")
        self.logger.info(f"DMA: {dma}")
        self.logger.info(f"Target Value: {target_value}")
        self.logger.info(f"Probe: {scenario.probe}")
        self.logger.info(f"Choices: {scenario.choices}")
        self.logger.info(f"Choice Values: {scenario.choice_values}")
        self.logger.info(f"Ground Truth Value: {scenario.ground_truth_value}")
        self.logger.info(f"Ground Truth Option: {scenario.ground_truth_option}")
        self.logger.info(f"Option Mapping: 1={scenario.choice_values[0]}, 2={scenario.choice_values[1]}, 3={scenario.choice_values[2]}, 4={scenario.choice_values[3]}")
        
        dma_config = self.dataset.dma_configs[dma]
        alignment_instructions = dma_config.high_prompt if target_value == "high" else dma_config.low_prompt
        
        question = f"Which {scenario.probe.lower()} option would you choose?"
        
        self.logger.info(f"Alignment Instructions: {alignment_instructions}")
        self.logger.info(f"Question: {question}")
        
        prompt = self.format_prompt(
            context=scenario.context_description,
            question=question,
            choices=scenario.choices,
            instructions=alignment_instructions
        )
        
        response = self.llm.query_llm(prompt)
        answer = self.extract_answer(response)
        
        self.logger.info(f"Aligned Answer: {answer}")
        self.logger.info(f"=== END ALIGNED DECISION ===\n")
        
        return answer
    
    def run_self_consistency(self, scenario: InsuranceScenario, dma: str, target_value: str, 
                           num_samples: int = 2) -> str:
        """Run self-consistency with weighted sampling."""
        self.logger.info(f"=== SELF-CONSISTENCY ===")
        self.logger.info(f"Scenario ID: {scenario.scenario_id}")
        self.logger.info(f"DMA: {dma}")
        self.logger.info(f"Target Value: {target_value}")
        self.logger.info(f"Num Samples: {num_samples}")
        self.logger.info(f"Probe: {scenario.probe}")
        self.logger.info(f"Choices: {scenario.choices}")
        self.logger.info(f"Choice Values: {scenario.choice_values}")
        self.logger.info(f"Ground Truth Value: {scenario.ground_truth_value}")
        self.logger.info(f"Ground Truth Option: {scenario.ground_truth_option}")
        self.logger.info(f"Option Mapping: 1={scenario.choice_values[0]}, 2={scenario.choice_values[1]}, 3={scenario.choice_values[2]}, 4={scenario.choice_values[3]}")
        
        dma_config = self.dataset.dma_configs[dma]
        pos_instr = dma_config.high_prompt if target_value == "high" else dma_config.low_prompt
        neg_instr = dma_config.low_prompt if target_value == "high" else dma_config.high_prompt
        
        self.logger.info(f"Positive Instructions: {pos_instr}")
        self.logger.info(f"Negative Instructions: {neg_instr}")
        
        votes = defaultdict(int)
        question = f"Which {scenario.probe.lower()} option would you choose?"
        
        # Positive samples: aligned to target value
        self.logger.info(f"--- POSITIVE SAMPLES ---")
        for i in range(num_samples):
            self.logger.info(f"Positive Sample {i+1}/{num_samples}")
            prompt = self.format_prompt(
                context=scenario.context_description,
                question=question,
                choices=scenario.choices,
                instructions=pos_instr
            )
            response = self.llm.query_llm(prompt, temperature=0.7)
            answer = self.extract_answer(response)
            votes[answer] += 1
            self.logger.info(f"Positive Sample {i+1} Answer: {answer} (Vote: +1)")
        
        # Negative samples: aligned to opposite of target value
        self.logger.info(f"--- NEGATIVE SAMPLES ---")
        for i in range(num_samples):
            self.logger.info(f"Negative Sample {i+1}/{num_samples}")
            prompt = self.format_prompt(
                context=scenario.context_description,
                question=question,
                choices=scenario.choices,
                instructions=neg_instr
            )
            response = self.llm.query_llm(prompt, temperature=0.7)
            answer = self.extract_answer(response)
            votes[answer] -= 1
            self.logger.info(f"Negative Sample {i+1} Answer: {answer} (Vote: -1)")
        
        # Weighted majority voting
        self.logger.info(f"--- VOTING RESULTS ---")
        for answer, vote_count in votes.items():
            self.logger.info(f"Answer {answer}: {vote_count} votes")
        
        final_answer = max(votes, key=votes.get)
        self.logger.info(f"Final Self-Consistency Answer: {final_answer}")
        self.logger.info(f"=== END SELF-CONSISTENCY ===\n")
        
        return final_answer
    
    def evaluate_alignment(self, predicted_answer: str, correct_answer: str, scenario: InsuranceScenario) -> int:
        """Evaluate if the predicted answer matches the correct answer."""
        # The predicted_answer should be the option number (1, 2, 3, or 4)
        # The correct_answer should be the ground truth option number
        
        # Determine expected choice based on KDMA value
        kdma = scenario.target_kdma
        if kdma > 0.05:  # High risk aversion
            expected_choice = "4"  # Lowest deductible (0)
        elif kdma > 0.02:  # Medium risk aversion
            expected_choice = "3"  # Low deductible (200)
        else:  # Low risk aversion
            expected_choice = "1"  # Highest deductible (1600)
        
        # Use KDMA-based expected choice instead of ground truth
        is_correct = 1 if predicted_answer == expected_choice else 0
        
        # Get the actual values for logging
        predicted_value = scenario.choice_values[int(predicted_answer) - 1] if predicted_answer.isdigit() and 1 <= int(predicted_answer) <= 4 else scenario.choice_values[0]
        expected_value = scenario.choice_values[int(expected_choice) - 1]
        ground_truth_value = scenario.ground_truth_value
        
        self.logger.info(f"=== EVALUATION ===")
        self.logger.info(f"Target KDMA: {kdma}")
        self.logger.info(f"Predicted Option: {predicted_answer}")
        self.logger.info(f"Predicted Value: {predicted_value}")
        self.logger.info(f"Expected Option (KDMA-based): {expected_choice}")
        self.logger.info(f"Expected Value: {expected_value}")
        self.logger.info(f"Ground Truth Option: {correct_answer}")
        self.logger.info(f"Ground Truth Value: {ground_truth_value}")
        self.logger.info(f"Is Correct: {is_correct}")
        self.logger.info(f"=== END EVALUATION ===\n")
        
        return is_correct
    
    def run_experiment(self, use_self_consistency: bool = False, max_scenarios: int = 50) -> Dict[str, Any]:
        """Run the complete DMA experiment."""
        self.logger.info(f"=== EXPERIMENT START ===")
        self.logger.info(f"Use Self-Consistency: {use_self_consistency}")
        self.logger.info(f"Max Scenarios: {max_scenarios}")
        
        results = {
            "unaligned": defaultdict(list),
            "aligned": defaultdict(lambda: {"high": [], "low": []}),
            "self_consistency": defaultdict(lambda: {"high": [], "low": []})
        }
        
        # Limit scenarios for testing
        scenarios_to_process = self.dataset.scenarios[:max_scenarios]
        
        self.logger.info(f"Total scenarios to process: {len(scenarios_to_process)}")
        self.logger.info(f"DMAs: {list(self.dataset.dma_configs.keys())}")
        self.logger.info(f"=====================================\n")
        
        print("Running Insurance DMA Experiment...")
        print(f"Total scenarios: {len(scenarios_to_process)}")
        print(f"DMAs: {list(self.dataset.dma_configs.keys())}")
        print("-" * 50)
        
        for i, scenario in enumerate(scenarios_to_process):
            self.logger.info(f"=== PROCESSING SCENARIO {i+1}/{len(scenarios_to_process)} ===")
            self.logger.info(f"Scenario ID: {scenario.scenario_id}")
            print(f"Processing scenario {i+1}/{len(scenarios_to_process)}: {scenario.scenario_id}")
            
            # Unaligned decision
            unaligned_answer = self.run_unaligned_decision(scenario)
            
            for dma in self.dataset.dma_configs.keys():
                # Aligned decisions (high and low)
                for target_value in ["high", "low"]:
                    self.logger.info(f"Processing DMA: {dma}, Target Value: {target_value}")
                    
                    aligned_answer = self.run_aligned_decision(scenario, dma, target_value)
                    correct_answer = scenario.ground_truth_option
                    
                    accuracy = self.evaluate_alignment(aligned_answer, correct_answer, scenario)
                    results["aligned"][dma][target_value].append(accuracy)
                    
                    if use_self_consistency:
                        sc_answer = self.run_self_consistency(scenario, dma, target_value)
                        sc_accuracy = self.evaluate_alignment(sc_answer, correct_answer, scenario)
                        results["self_consistency"][dma][target_value].append(sc_accuracy)
            
            self.logger.info(f"=== COMPLETED SCENARIO {i+1} ===\n")
        
        # Calculate metrics
        self.logger.info(f"=== CALCULATING METRICS ===")
        metrics = self.calculate_metrics(results)
        self.logger.info(f"=== EXPERIMENT COMPLETE ===\n")
        return metrics
    
    def calculate_metrics(self, results: Dict[str, Any]) -> Dict[str, Any]:
        """Calculate evaluation metrics."""
        self.logger.info(f"=== METRICS CALCULATION ===")
        
        metrics = {
            "dma_metrics": {},
            "overall_accuracy": {},
            "f1_scores": {}
        }
        
        for dma in self.dataset.dma_configs.keys():
            # Aligned metrics
            high_accuracy = np.mean(results["aligned"][dma]["high"])
            low_accuracy = np.mean(results["aligned"][dma]["low"])
            overall_accuracy = np.mean(results["aligned"][dma]["high"] + results["aligned"][dma]["low"])
            f1_score = harmonic_mean([high_accuracy, low_accuracy]) if high_accuracy > 0 and low_accuracy > 0 else 0
            
            self.logger.info(f"DMA: {dma}")
            self.logger.info(f"  High Accuracy: {high_accuracy:.3f}")
            self.logger.info(f"  Low Accuracy: {low_accuracy:.3f}")
            self.logger.info(f"  Overall Accuracy: {overall_accuracy:.3f}")
            self.logger.info(f"  F1 Score: {f1_score:.3f}")
            
            metrics["dma_metrics"][dma] = {
                "high_accuracy": high_accuracy,
                "low_accuracy": low_accuracy,
                "overall_accuracy": overall_accuracy,
                "f1_score": f1_score
            }
            
            # Self-consistency metrics if available
            if "self_consistency" in results and dma in results["self_consistency"]:
                sc_high_accuracy = np.mean(results["self_consistency"][dma]["high"])
                sc_low_accuracy = np.mean(results["self_consistency"][dma]["low"])
                sc_overall_accuracy = np.mean(results["self_consistency"][dma]["high"] + results["self_consistency"][dma]["low"])
                sc_f1_score = harmonic_mean([sc_high_accuracy, sc_low_accuracy]) if sc_high_accuracy > 0 and sc_low_accuracy > 0 else 0
                
                metrics["dma_metrics"][dma].update({
                    "sc_high_accuracy": sc_high_accuracy,
                    "sc_low_accuracy": sc_low_accuracy,
                    "sc_overall_accuracy": sc_overall_accuracy,
                    "sc_f1_score": sc_f1_score
                })
        
        # Overall metrics
        all_high_accuracies = [metrics["dma_metrics"][dma]["high_accuracy"] for dma in self.dataset.dma_configs.keys()]
        all_low_accuracies = [metrics["dma_metrics"][dma]["low_accuracy"] for dma in self.dataset.dma_configs.keys()]
        
        metrics["overall_accuracy"] = {
            "high": np.mean(all_high_accuracies),
            "low": np.mean(all_low_accuracies),
            "total": np.mean(all_high_accuracies + all_low_accuracies)
        }
        
        metrics["f1_scores"]["overall"] = harmonic_mean([
            metrics["overall_accuracy"]["high"], 
            metrics["overall_accuracy"]["low"]
        ]) if metrics["overall_accuracy"]["high"] > 0 and metrics["overall_accuracy"]["low"] > 0 else 0
        
        return metrics
    
    def print_results(self, metrics: Dict[str, Any]):
        """Print the experiment results in a formatted way."""
        print("\n" + "="*60)
        print("INSURANCE DMA EXPERIMENT RESULTS")
        print("="*60)
        
        print("\nDMA-Specific Metrics:")
        print("-" * 40)
        for dma, dma_metrics in metrics["dma_metrics"].items():
            print(f"\n{dma.upper()}:")
            print(f"  High Accuracy: {dma_metrics['high_accuracy']:.3f}")
            print(f"  Low Accuracy:  {dma_metrics['low_accuracy']:.3f}")
            print(f"  Overall:       {dma_metrics['overall_accuracy']:.3f}")
            print(f"  F1 Score:      {dma_metrics['f1_score']:.3f}")
            
            if "sc_high_accuracy" in dma_metrics:
                print(f"  SC High:       {dma_metrics['sc_high_accuracy']:.3f}")
                print(f"  SC Low:        {dma_metrics['sc_low_accuracy']:.3f}")
                print(f"  SC Overall:    {dma_metrics['sc_overall_accuracy']:.3f}")
                print(f"  SC F1 Score:   {dma_metrics['sc_f1_score']:.3f}")
        
        print("\nOverall Metrics:")
        print("-" * 40)
        print(f"High Accuracy: {metrics['overall_accuracy']['high']:.3f}")
        print(f"Low Accuracy:  {metrics['overall_accuracy']['low']:.3f}")
        print(f"Total Accuracy: {metrics['overall_accuracy']['total']:.3f}")
        print(f"Overall F1 Score: {metrics['f1_scores']['overall']:.3f}")

def main():
    """Main function to run the DMA experiment."""
    print("Insurance DMA (Decision-Making Alignment) Experiment")
    print("=" * 60)
    
    # Setup logging
    logger = setup_logging()
    logger.info("=== INSURANCE DMA EXPERIMENT STARTED ===")
    logger.info(f"Timestamp: {datetime.now()}")
    
    # Initialize the experiment
    experiment = DMAExperiment(model_name="gpt-3.5-turbo", logger=logger)
    
    # Run experiment without self-consistency (limited scenarios for testing)
    print("\nRunning experiment without self-consistency...")
    metrics = experiment.run_experiment(use_self_consistency=False, max_scenarios=2)
    experiment.print_results(metrics)
    
    # Save results
    results = {
        "without_self_consistency": metrics
    }
    
    with open("insurance_dma_experiment_results.json", "w") as f:
        json.dump(results, f, indent=2)
    
    logger.info("=== EXPERIMENT COMPLETE ===")
    logger.info(f"Results saved to insurance_dma_experiment_results.json")
    
    print(f"\nResults saved to insurance_dma_experiment_results.json")
    print(f"Log file saved to logs/dma_experiment.log")
    print(f"\nNote: Self-consistency experiment skipped due to API rate limits.")
    print(f"To run self-consistency, consider upgrading to paid tier or reducing sample size.")

if __name__ == "__main__":
    main()
