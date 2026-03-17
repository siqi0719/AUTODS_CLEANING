import pandas as pd
import numpy as np
from data_cleaning_agent import DataCleaningAgent
from io import StringIO


def create_sample_data():
    """Create sample dirty data for demonstration"""
    return pd.read_csv('demo1.csv')




def main():
    print("=" * 60)
    print("Data Cleaning Project - Demo")
    print("=" * 60)

    # Create sample dirty data
    print("\n1. Creating sample dirty data...")
    dirty_data = create_sample_data()
    print(f"Sample data shape: {dirty_data.shape}")
    print("\nSample data:")
    print(dirty_data)

    # Initialize agent
    print("\n2. Initializing DataCleaning Agent...")
    agent = DataCleaningAgent(name="DataCleaner")

    # Execute cleaning
    print("\n3. Executing data cleaning...")
    cleaned_data = agent.execute(dirty_data)

    # Display results
    print("\n" + "=" * 60)
    print("Results")
    print("=" * 60)
    print(f"\nCleaned data shape: {cleaned_data.shape}")
    print("\nCleaned data:")
    print(cleaned_data)

    # Save to output
    print("\n4. Saving cleaned data...")
    output_path = "cleaned_outputs/cleaned_data.csv"
    cleaned_data.to_csv(output_path, index=False)
    print(f"Saved to {output_path}")

    # Show log
    print("\n5. Execution Log:")
    for log_entry in agent.get_log():
        print(f"  {log_entry}")


if __name__ == "__main__":
    main()