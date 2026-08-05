import csv
import numpy as np
import os

GEN = 2

def chunk_csv_to_npy(input_csv="cascade_dataset.csv", output_dir="dataset_chunks", chunk_size=1_000_000):
    """
    Reads a massive CSV file line-by-line and saves it into highly compressed,
    RAM-friendly binary .npy chunks.
    """
    # Create the output directory if it doesn't already exist
    os.makedirs(output_dir, exist_ok=True)

    # 64 squares for the board state + 1 for the Win/Loss/Draw label
    num_columns = 65

    # Pre-allocate the NumPy array.
    # np.int8 uses exactly 1 byte per number. A 1,000,000 x 65 array takes exactly 65 MB of RAM!
    current_chunk = np.zeros((chunk_size, num_columns), dtype=np.int8)

    chunk_index = 0
    row_index = 0
    total_rows_processed = 0

    print(f"Starting binary conversion of '{input_csv}'...")

    try:
        with open(input_csv, mode='r') as file:
            reader = csv.reader(file)

            for row in reader:
                if not row:
                    continue  # Skip empty lines just in case

                # Assign the parsed row straight into our pre-allocated memory block
                current_chunk[row_index] = row
                row_index += 1
                total_rows_processed += 1

                # Once the chunk hits 1 million rows, save it and reset
                if row_index == chunk_size:
                    save_path = os.path.join(output_dir, f"chunk_{chunk_index:04d}.npy")
                    np.save(save_path, current_chunk)
                    print(f"Saved {save_path} ({chunk_size:,} rows)")

                    chunk_index += 1
                    row_index = 0  # Reset our pointer back to the top of the array

            # After the loop finishes, save any leftover rows as the final chunk
            if row_index > 0:
                final_chunk = current_chunk[:row_index]  # Slice off the empty, unused rows
                save_path = os.path.join(output_dir, f"chunk_{chunk_index:04d}.npy")
                np.save(save_path, final_chunk)
                print(f"Saved final {save_path} ({row_index:,} rows)")

        print("\n--- Conversion Complete! ---")
        print(f"Total rows processed: {total_rows_processed:,}")
        print(f"Total chunks created: {chunk_index + (1 if row_index > 0 else 0)}")

    except FileNotFoundError:
        print(f"Error: Could not find '{input_csv}'.")


if __name__ == "__main__":
    chunk_csv_to_npy(chunk_size=1_000_000)