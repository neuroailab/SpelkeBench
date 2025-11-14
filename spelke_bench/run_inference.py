# spelke_bench/run_inference.py
import argparse
import os
import h5py
import torch
import numpy as np
import importlib


def load_model(model_name):
    *module_parts, class_name = model_name.split('.')
    module_path = '.'.join(module_parts)
    module = importlib.import_module(module_path)
    model_class = getattr(module, class_name)
    return model_class()


def main(args):
    os.environ["CUDA_VISIBLE_DEVICES"] = args.device.split(':')[-1] if 'cuda' in args.device  else ''

    #import model using args.model_name
    model = load_model(args.model_name)
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    with h5py.File(args.dataset_path, 'r') as inp_data:
        print(f"Processing {len(args.img_names)} images...")
        
        for img_path in args.img_names:
            if img_path not in inp_data:
                print(f"Warning: {img_path} not found in dataset, skipping...")
                continue
            
            im = inp_data[img_path]['rgb'][:]
            segments = inp_data[img_path]['segment'][:]
            centroids = torch.tensor(inp_data[img_path]['centroid'][:])
            
            base_name = os.path.splitext(os.path.basename(img_path))[0]
            out_path = os.path.join(args.output_dir, f"{base_name}.h5")
            
            #check if file already exists and contains predictions
            if os.path.exists(out_path):
                with h5py.File(out_path, 'r') as f:
                    if "segment_pred" in f.keys():
                        print(f"File {out_path} already exists with predictions. Skipping...")
                        continue
                    else:
                        print(f"File {out_path} exists but incomplete. Overwriting...")
            
            #save in a tmp file first
            tmp_out_path = os.path.join("/tmp", f"{base_name}.h5")
            
            print(f"Processing {img_path}...")
            
            with h5py.File(tmp_out_path, "w") as f:
                f.create_dataset("segments", data=segments, compression="gzip")
                
                all_pred_segs = model.get_all_segments(im, centroids.tolist())
                
                f.create_dataset("probe_points", data=centroids, compression="gzip")
                all_pred_segs = np.stack(all_pred_segs)
                f.create_dataset("segment_pred", data=all_pred_segs, compression="gzip")
                f.create_dataset("segment_gt", data=segments, compression="gzip")
                f.create_dataset("image", data=im, compression="gzip")
            
            #move file to final location
            os.system(f"mv {tmp_out_path} {out_path}")
    
    print(f"Inference complete! Results saved to {args.output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", default='SpelkeNetModel1B', type=str)
    parser.add_argument("--dataset_path", type=str,default="./datasets/spelke_bench.h5")
    parser.add_argument("--img_names", type=str, nargs='+', default=['entityseg_1_image2926'])
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--device", type=str, default='cuda:0')
    args = parser.parse_args()

    main(args)