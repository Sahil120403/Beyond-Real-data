import os
import pandas as pd

from sdv.metadata import Metadata
from sdv.single_table import CTGANSynthesizer

ROWS_TO_ADD_EACH_RUN = 100

def main():
    input_path = "data/processed/binary_dataset_small.csv"
    output_path = "data/synthetic/ctgan_synthetic_dataset_small.csv"
    model_path = "outputs/models/ctgan_synthesizer.pkl"
    metadata_path = "outputs/models/ctgan_metadata.json"
    report_path = "outputs/reports/ctgan_loss_values.csv"

    os.makedirs("data/synthetic", exist_ok=True)
    os.makedirs("outputs/models", exist_ok=True)
    os.makedirs("outputs/reports", exist_ok=True)

    for p in [metadata_path, model_path]:
        if os.path.exists(p):
            os.remove(p)

    df = pd.read_csv(input_path)
    print("Loaded reduced dataset:", df.shape)

    metadata = Metadata.detect_from_dataframe(
        data=df,
        table_name="medical_tabular_data"
    )
    metadata.save_to_json(metadata_path)
    print("Metadata detected and saved.")

    synthesizer = CTGANSynthesizer(
        metadata,
        epochs=5,
        batch_size=50,
        verbose=True
    )

    synthesizer.fit(df)
    print("CTGAN training complete.")

    new_synthetic_df = synthesizer.sample(num_rows=ROWS_TO_ADD_EACH_RUN)

    if os.path.exists(output_path):
        old_df = pd.read_csv(output_path)
        final_df = pd.concat([old_df, new_synthetic_df], ignore_index=True)
    else:
        final_df = new_synthetic_df.copy()

    final_df.to_csv(output_path, index=False)
    synthesizer.save(model_path)

    print("New CTGAN rows added this run:", len(new_synthetic_df))
    print("Total CTGAN synthetic rows now:", len(final_df))
    print("Saved:", output_path)

    try:
        loss_df = synthesizer.get_loss_values()
        loss_df.to_csv(report_path, index=False)
        print("CTGAN loss values saved to:", report_path)
    except Exception as e:
        print("Could not save loss values:", e)

if __name__ == "__main__":
    main()