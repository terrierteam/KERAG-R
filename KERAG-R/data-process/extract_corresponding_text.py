"""
Extract corresponding text triplets from processed_kg_text.tsv that match pretrain-output_kg_id.tsv
"""

import pandas as pd
import os
from tqdm import tqdm

def extract_corresponding_text():
    """
    Extract text triplets corresponding to pretrain-output_kg_id.tsv
    """
    print("🚀 Starting to extract corresponding text triplets...")
    
    # File paths
    processed_kg_id_file = 'processed_kg_id.tsv'
    processed_kg_text_file = 'processed_kg_text.tsv'
    pretrain_output_file = 'pretrain-output_kg_id.tsv'
    output_file = 'pretrain-output_kg_text.tsv'
    
    # Check if files exist
    for file in [processed_kg_id_file, processed_kg_text_file, pretrain_output_file]:
        if not os.path.exists(file):
            print(f"❌ File does not exist: {file}")
            return
    
    print("📖 Reading files...")
    
    # Read original ID file
    print("  - Reading processed_kg_id.tsv...")
    processed_kg_id_df = pd.read_csv(processed_kg_id_file, sep='\t', header=None, 
                                    names=['head_id', 'relation_id', 'tail_id'])
    print(f"    Rows: {len(processed_kg_id_df)}")
    
    # Read original text file
    print("  - Reading processed_kg_text.tsv...")
    processed_kg_text_df = pd.read_csv(processed_kg_text_file, sep='\t', header=None, 
                                      names=['head', 'relation', 'tail'])
    print(f"    Rows: {len(processed_kg_text_df)}")
    
    # Read filtered ID file
    print("  - Reading pretrain-output_kg_id.tsv...")
    pretrain_output_df = pd.read_csv(pretrain_output_file, sep='\t', header=None, 
                                    names=['head_id', 'relation_id', 'tail_id'])
    print(f"    Rows: {len(pretrain_output_df)}")
    
    # Verify file correspondence
    if len(processed_kg_id_df) != len(processed_kg_text_df):
        print("❌ Error: processed_kg_id.tsv and processed_kg_text.tsv have different row counts!")
        return
    
    print("✅ File correspondence verification passed")
    
    # Create ID to row index mapping
    print("🔍 Creating ID to row index mapping...")
    id_to_index = {}
    
    for idx, row in tqdm(processed_kg_id_df.iterrows(), total=len(processed_kg_id_df), desc="Building mapping"):
        # Use triplet as key
        triple_key = (row['head_id'], row['relation_id'], row['tail_id'])
        id_to_index[triple_key] = idx
    
    print(f"✅ Mapping creation completed, total {len(id_to_index)} triplets")
    
    # Extract corresponding text triplets
    print("📝 Extracting corresponding text triplets...")
    corresponding_text_triples = []
    
    for idx, row in tqdm(pretrain_output_df.iterrows(), total=len(pretrain_output_df), desc="Extracting text"):
        triple_key = (row['head_id'], row['relation_id'], row['tail_id'])
        
        if triple_key in id_to_index:
            # Get corresponding text row index
            text_index = id_to_index[triple_key]
            text_triple = processed_kg_text_df.iloc[text_index]
            corresponding_text_triples.append(text_triple)
        else:
            print(f"⚠️  Warning: No corresponding text triplet found: {triple_key}")
    
    print(f"✅ Successfully extracted {len(corresponding_text_triples)} text triplets")
    
    # Save results
    print("💾 Saving results...")
    if corresponding_text_triples:
        output_df = pd.DataFrame(corresponding_text_triples)
        output_df.to_csv(output_file, sep='\t', header=False, index=False)
        print(f"✅ Results saved to: {output_file}")
        print(f"   Output rows: {len(output_df)}")
        
        # Display first few rows as verification
        print("\n📋 Output file first 5 rows preview:")
        for i in range(min(5, len(output_df))):
            row = output_df.iloc[i]
            print(f"  {i+1}: {row['head']} | {row['relation']} | {row['tail']}")
    else:
        print("❌ No corresponding text triplets found")
    
    print("\n🎉 Processing completed!")

def verify_output():
    """
    Verify output file
    """
    print("\n🔍 Verifying output file...")
    
    # Read output file
    output_file = 'pretrain-output_kg_text.tsv'
    if not os.path.exists(output_file):
        print(f"❌ Output file does not exist: {output_file}")
        return
    
    output_df = pd.read_csv(output_file, sep='\t', header=None, 
                           names=['head', 'relation', 'tail'])
    
    print(f"✅ Output file verification passed")
    print(f"   Rows: {len(output_df)}")
    print(f"   Columns: {len(output_df.columns)}")
    
    # Check for null values
    null_counts = output_df.isnull().sum()
    if null_counts.sum() > 0:
        print(f"⚠️  Found null values: {null_counts.to_dict()}")
    else:
        print("✅ No null values")

if __name__ == "__main__":
    try:
        extract_corresponding_text()
        verify_output()
    except Exception as e:
        print(f"❌ Error occurred during processing: {e}")
        import traceback
        traceback.print_exc()
