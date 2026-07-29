import csv

def analyze_dataset_outcomes(file_path="cascade_dataset.csv"):
    total_rows = 0
    draws = 0
    red_wins = 0
    blue_wins = 0

    try:
        with open(file_path, mode='r') as file:
            reader = csv.reader(file)
            for row in reader:
                # progress
                if total_rows and total_rows % 1_000_000 == 0:
                    print(f'done {total_rows}')

                # Skip empty lines if any exist
                if not row:
                    continue

                total_rows += 1

                # The label is the very last element in the row
                outcome = int(row[-1])

                if outcome == 0:
                    draws += 1
                elif outcome == -1:
                    red_wins += 1
                elif outcome == 1:
                    blue_wins += 1

        if total_rows == 0:
            print("The CSV is empty.")
            return

        draw_pct = (draws / total_rows) * 100
        red_pct = (red_wins / total_rows) * 100
        blue_pct = (blue_wins / total_rows) * 100

        print(f"--- Dataset Analysis: {file_path} ---")
        print(f"Total Rows (Positions): {total_rows}")
        print(f"Draws:      {draws} ({draw_pct:.2f}%)")
        print(f"Red Wins:   {red_wins} ({red_pct:.2f}%)")
        print(f"Blue Wins:  {blue_wins} ({blue_pct:.2f}%)")

    except FileNotFoundError:
        print(f"Error: Could not find '{file_path}'. Make sure the script is in the same folder.")

analyze_dataset_outcomes()