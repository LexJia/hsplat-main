Based on the file structure and content analysis, here is the recommended learning path for the `hsplat` project:

### **Learning Path Recommendation**

1.  **Overview & Environment Setup**:
    *   Start with `README.md` to understand the project goal (CGH with Gaussian Splatting), installation steps, and how to run the demo scripts.
    *   **Action**: Read `README.md`.

2.  **Entry Point & Configuration**:
    *   `hsplat/main.py`: This is the main execution script. Focus on the `Config` class to understand the parameters (resolution, wavelength, method, etc.) and the `main()` function to see the high-level pipeline: `load_primitives` -> `get_cgh_method` -> `save_results`.
    *   **Action**: Read `hsplat/main.py`.

3.  **Data Loading & Preprocessing**:
    *   `hsplat/load_data.py`: Understand how 3D data (Gaussians, Meshes, Point Clouds) is loaded and preprocessed (culling, depth remapping). Specifically, look at `load_gaussians` and `load_primitives`.
    *   **Action**: Read `hsplat/load_data.py`.

4.  **Core Algorithms (The "Magic")**:
    *   `hsplat/algorithms.py`: This contains the implementation of the holographic algorithms.
        *   `alpha_wave_blending`: The core method proposed in the paper (GWS).
        *   `fully_analytic_cgh_gaussian`: The mathematical formula for converting a 3D Gaussian to a 2D hologram.
    *   **Action**: Read `hsplat/algorithms.py`.

5.  **Primitives & Math**:
    *   `hsplat/primitives.py`: Defines the data structures (`Gaussian`, `Point`, `Polygon`).
    *   `hsplat/utils.py`: Helper functions for math (FFT, rotations) and visualization.

### **Suggested "Hello World" Task**
After reading, try running `scripts/main_gws_light.sh` (as mentioned in README) and trace its execution in `main.py` to see how the parameters flow through the system.

I will now exit plan mode to present this guide to the user.