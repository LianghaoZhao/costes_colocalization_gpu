# main.py
import numpy as np
import nd2
from costes_coloc import analyze_video_colocalization_numpy


if __name__ == "__main__":
    # Example with ND2 file
    data = nd2.imread('/localdata/sujh/data/20250910/20250910 HeLa JW16 LT50 1s in 3min 10uM Rapamycin -7.nd2')
    data = np.transpose(data, [1, 0, 2, 3])

    results_df, detailed_results = analyze_video_colocalization_numpy(
        data[0, :, :, :],
        data[1, :, :, :],
        max_frames=data.shape[1],  # Process all frames
        num_threads=1  # Use 1 thread
    )

    # Save results
    results_df.to_csv('colocalization_results.csv', index=False)
    print("Results saved to colocalization_results.csv")
