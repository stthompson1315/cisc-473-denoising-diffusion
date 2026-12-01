# cisc-473-denoising-diffusion

All model training and image generation is recommended to be run on Google Colab: upload a given notebook and press "run all" to train and generate images.

Due to the stochastic nature of the FID calculation system, FID scores may vary by 1-2 points over each run even though the generated pictures are exactly the same.

For each seed, upload the respective all_results_seed_xxx.ipynb notebook to Google Colab, as well as the 4 .pth files within the "checkpoints" folder. 

For the sake of time, a .zip folder of the CIFAR-10 dataset can also be uploaded and unzipped in the Colab interface so that the dataset doesn't have to download for each notebook. 

If downloading the dataset, uplaod the notebook, the checkpoints and press "run all" to see results. Please note that this process can take up to 4 hours on the Colab T4 GPU, and the runtime can terminate if on the free plan.

If uploading the dataset, set "download=False" on the dataset configuration for CIFAR-10, then press "run all".





