from spelke_bench.utils.segment import evaluate_directory, visualize_results
import argparse

def main(args):
	evaluate_directory(args.input_dir, args.dataset_path, args.output_dir)
	if args.vis:
		print("\nCreating visualizations...")
		visualize_results(args.input_dir, args.dataset_path, args.output_dir)


if __name__ == "__main__":
	parser = argparse.ArgumentParser()
	parser.add_argument("--input_dir", type=str,default="./results")
	parser.add_argument("--dataset_path", type=str, default="./datasets/spelke_bench.h5")
	parser.add_argument("--output_dir", type=str, required=True)
	parser.add_argument("--vis", type=bool, default=True)
	args = parser.parse_args()

main(args)
