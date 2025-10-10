# main.py
import numpy as np
import nd2
import argparse
import os
from analyzer import analyze_video_colocalization_numpy


if __name__ == "__main__":
    # Example with ND2 file
    parser = argparse.ArgumentParser()
    parser.add_argument('--input',type=str)
    parser.add_argument('--gpu',type=str,default = "0")
    parser.add_argument('--batch',type=int,default = 150)
    parser.add_argument('--plot',type=str,default=None)
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    data = nd2.imread(args.input)
    data = np.transpose(data, [1, 0, 2, 3])

    results_df, detailed_results = analyze_video_colocalization_numpy(
        data[0, :, :, :],
        data[1, :, :, :],
        max_frames=data.shape[1],  # Process all frames
        num_threads=1,  # Use 1 thread
        batch_size=  args.batch,
        correlation_frames = args.plot
    )

    # Save results
    results_df.to_csv('colocalization_results.csv', index=False)
    print("Results saved to colocalization_results.csv")
