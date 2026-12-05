# ECE 661 Homework 11

`hw11_AdityaAbhang.py` contains Task 1 (rectification and reconstruction), Task 2 (SGM), Task 3 (PCA and LDA) and the bonus (autoencoder and VAE).

## Versions used

| Package    | Version     |
|------------|-------------|
| Python     | 3.11.16     |
| NumPy      | 2.4.6       |
| SciPy      | 1.17.1      |
| Pillow     | 11.1.0      |
| Matplotlib | 3.10.0      |
| PyTorch    | 2.14.0+cpu (bonus only) |

`environment.yml` is the full environment, exported with `conda env export`.

## How to run

1. Build and run Loop and Zhang for Task 1(b) (needs OpenCV 4 for C++ and CMake):

       cd LoopAndZhang && mkdir -p build && cd build && cmake .. && make
       ./main ../../hw11_data/oblique_A.png ../../hw11_data/oblique_B.png ../../hw11_data/matches_AB.txt out
       cd ../..

   `task1()` reads `LoopAndZhang/build/out/H.txt`, `Hp.txt` and `report.txt`.

2. Run everything (about one minute on a laptop CPU):

       conda env create -f environment.yml      # or any env with the packages above
       python hw11_AdityaAbhang.py [data_dir]

   `data_dir` replaces `DATA_DIR` at the top of the file. The figures are written to `figures/`.

All numbers are deterministic except the running times and the bonus.
